//! 文字贴片后处理与形态学柔边遮罩融合：
//! - 黑白页判定 (`is_mono`)
//! - 反色与 UnsharpMask 锐化
//! - 检测多边形 + 尺度自适应高斯羽化 + 13×13 椭圆核形态学闭运算 (`MORPH_CLOSE`) 白底/黑底内域保护
//! - Alpha 贴回融合

use crate::config::{self, EnhanceConfig};
use crate::enhance::det::TextCandidate;
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef as FirImageRef},
};
use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::drawing::draw_polygon_mut;
use imageproc::point::Point;

/// 判断 RGB 图像是否为无彩色灰阶页（三通道平均差 < 2）
pub fn is_mono(rgb: &RgbImage) -> bool {
    let raw = rgb.as_raw();
    let total = (rgb.width() as u64) * (rgb.height() as u64);
    if total == 0 {
        return true;
    }
    let mut sum_rg = 0u64;
    let mut sum_gb = 0u64;
    for px in raw.chunks_exact(3) {
        sum_rg += px[0].abs_diff(px[1]) as u64;
        sum_gb += px[1].abs_diff(px[2]) as u64;
    }
    let mean_rg = sum_rg as f64 / total as f64;
    let mean_gb = sum_gb as f64 / total as f64;
    mean_rg < 2.0 && mean_gb < 2.0
}

pub fn invert_rgb(img: &RgbImage) -> RgbImage {
    let mut out = img.clone();
    for b in out.as_mut() {
        *b = 255 - *b;
    }
    out
}

/// 与 Pillow `ImageFilter.UnsharpMask(radius, percent, threshold)` 同口径的局部反差锐化
pub fn unsharp_mask(img: &RgbImage, radius: f32, percent: u32, threshold: i32) -> RgbImage {
    if percent == 0 || radius <= 0.05 {
        return img.clone();
    }
    let blurred = imageops::blur(img, radius);
    let mut out = img.clone();
    let src = img.as_raw();
    let blur = blurred.as_raw();
    let dst = out.as_mut();
    let pct = percent as i32;
    for i in 0..src.len() {
        let s = src[i] as i32;
        let b = blur[i] as i32;
        let diff = s - b;
        if diff.abs() >= threshold {
            let val = s + (diff * pct) / 100;
            dst[i] = val.clamp(0, 255) as u8;
        }
    }
    out
}

/// 构建文字贴回遮罩：检测多边形扩张 + 尺度自适应羽化 + 形态学闭运算白底内域保护
pub fn compose_mask(
    crop_rgb: &RgbImage,
    cand: &TextCandidate,
    patch_w: u32,
    patch_h: u32,
    scale_x: f32,
    scale_y: f32,
    cfg: &EnhanceConfig,
) -> GrayImage {
    let scale = scale_x.min(scale_y);
    let blur_r = (cfg.feather_px * scale).max(1.0);
    let pad = ((blur_r * 3.0).round() as u32 + 4).max(4);
    let full_w = patch_w + pad * 2;
    let full_h = patch_h + pad * 2;

    let x0 = cand.bbox[0] as f32;
    let y0 = cand.bbox[1] as f32;

    // 1. 多边形内域 + 膨胀 (约 3 * scale / 2 半径) 与盒边界取交集
    let mut poly_im = GrayImage::new(full_w, full_h);
    let pts: Vec<Point<i32>> = cand
        .polygon
        .iter()
        .map(|p| {
            Point::new(
                ((p[0] - x0) * scale_x + pad as f32).round() as i32,
                ((p[1] - y0) * scale_y + pad as f32).round() as i32,
            )
        })
        .collect();
    if pts.len() >= 3 {
        draw_polygon_mut(&mut poly_im, &pts, Luma([255u8]));
    }
    let dil_r = ((3.0 * scale).round() as usize / 2).max(1);
    let dilated = max_filter_box(&poly_im, dil_r);

    let mut padded = GrayImage::new(full_w, full_h);
    for y in pad..(pad + patch_h) {
        let row = y as usize * full_w as usize;
        let dst_row = &mut padded.as_mut()[row + pad as usize..row + (pad + patch_w) as usize];
        let src_row = &dilated.as_raw()[row + pad as usize..row + (pad + patch_w) as usize];
        dst_row.copy_from_slice(src_row);
    }

    let blurred = imageops::blur(&padded, blur_r);
    let geom_mask = imageops::crop_imm(&blurred, pad, pad, patch_w, patch_h).to_image();

    if !cfg.morph_close_halo {
        return geom_mask;
    }

    // 2. 检查 1x 原图白底占比：纯白气泡（>= 78%）直接用几何柔边
    let cw = crop_rgb.width() as usize;
    let ch = crop_rgb.height() as usize;
    let mut gray_1x = vec![0u8; cw * ch];
    let mut white_cnt = 0usize;
    for (i, px) in crop_rgb.as_raw().chunks_exact(3).enumerate() {
        let g = ((px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114 + 500) / 1000) as u8;
        gray_1x[i] = g;
        if g > cfg.det_white_level {
            white_cnt += 1;
        }
    }
    if (white_cnt as f32 / (cw * ch).max(1) as f32) >= 0.78 {
        return geom_mask;
    }

    // 3. 13x13 椭圆核形态学闭运算（膨胀再腐蚀）保护白底/白描边（或反色后的黑底）内域
    let mut white_bin = vec![0u8; cw * ch];
    for i in 0..gray_1x.len() {
        if gray_1x[i] >= config::MORPH_CLOSE_WHITE_LEVEL {
            white_bin[i] = 255;
        }
    }
    let closed = morph_close_ellipse(&white_bin, cw, ch, config::MORPH_CLOSE_KERNEL);

    // 缩放到 patch_w x patch_h 并高斯柔边
    let resized_halo = resize_gray_bilinear(&closed, cw as u32, ch as u32, patch_w, patch_h);
    let halo_im = GrayImage::from_raw(patch_w, patch_h, resized_halo).unwrap();
    let halo_blur = imageops::blur(&halo_im, (0.85 * scale).max(1.0));

    // geom_mask * halo_blur / 255
    let mut final_mask = GrayImage::new(patch_w, patch_h);
    let g_raw = geom_mask.as_raw();
    let h_raw = halo_blur.as_raw();
    let f_raw = final_mask.as_mut();
    for i in 0..f_raw.len() {
        f_raw[i] = ((g_raw[i] as u32 * h_raw[i] as u32 + 127) / 255) as u8;
    }
    final_mask
}

/// 将贴片按遮罩 alpha 贴回 4x 底图
pub fn paste_with_mask(base: &mut RgbImage, patch: &RgbImage, mask: &GrayImage, dst_x: i32, dst_y: i32) {
    let bw = base.width() as i32;
    let bh = base.height() as i32;
    let pw = patch.width() as i32;
    let ph = patch.height() as i32;

    let x_start = 0.max(-dst_x);
    let y_start = 0.max(-dst_y);
    let x_end = pw.min(bw - dst_x);
    let y_end = ph.min(bh - dst_y);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let base_stride = base.width() as usize * 3;
    let patch_stride = patch.width() as usize * 3;
    let mask_stride = mask.width() as usize;
    let b_raw = base.as_mut();
    let p_raw = patch.as_raw();
    let m_raw = mask.as_raw();

    for py in y_start..y_end {
        let by = (dst_y + py) as usize;
        let b_row = by * base_stride;
        let p_row = py as usize * patch_stride;
        let m_row = py as usize * mask_stride;
        for px in x_start..x_end {
            let a = m_raw[m_row + px as usize] as u32;
            if a == 0 {
                continue;
            }
            let bo = b_row + (dst_x + px) as usize * 3;
            let po = p_row + px as usize * 3;
            if a == 255 {
                b_raw[bo] = p_raw[po];
                b_raw[bo + 1] = p_raw[po + 1];
                b_raw[bo + 2] = p_raw[po + 2];
            } else {
                let inv = 255 - a;
                b_raw[bo] = ((p_raw[po] as u32 * a + b_raw[bo] as u32 * inv + 127) / 255) as u8;
                b_raw[bo + 1] =
                    ((p_raw[po + 1] as u32 * a + b_raw[bo + 1] as u32 * inv + 127) / 255) as u8;
                b_raw[bo + 2] =
                    ((p_raw[po + 2] as u32 * a + b_raw[bo + 2] as u32 * inv + 127) / 255) as u8;
            }
        }
    }
}

/// 分离式 1D 滑动最大滤波器（近似 MaxFilter(2*r+1)，O(W*H) 快速实现）
fn max_filter_box(src: &GrayImage, r: usize) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let raw = src.as_raw();
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &raw[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 0u8;
            for &v in &row[x0..=x1] {
                if v > m {
                    m = v;
                }
            }
            out[x] = m;
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0u8;
            for yy in y0..=y1 {
                let v = tmp[yy * w + x];
                if v > m {
                    m = v;
                }
            }
            dst[y * w + x] = m;
        }
    }
    GrayImage::from_raw(w as u32, h as u32, dst).unwrap()
}

/// 椭圆结构元闭运算（先膨胀再腐蚀，与 OpenCV `MORPH_ELLIPSE` + `MORPH_CLOSE` 一致）
fn morph_close_ellipse(src: &[u8], w: usize, h: usize, ksize: usize) -> Vec<u8> {
    let k = (ksize | 1).max(3);
    let r = (k / 2) as isize;
    let rf = r as f32;
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let nx = dx as f32 / rf;
            let ny = dy as f32 / rf;
            if nx * nx + ny * ny <= 1.0 + 1e-4 {
                offsets.push((dx, dy));
            }
        }
    }

    // Dilate
    let mut dil = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut hit = false;
            for &(dx, dy) in &offsets {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    if src[ny as usize * w + nx as usize] != 0 {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                dil[y * w + x] = 255;
            }
        }
    }

    // Erode (edge pixels clamp to nearest border like OpenCV BORDER_REPLICATE)
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            for &(dx, dy) in &offsets {
                let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                if dil[ny * w + nx] == 0 {
                    all = false;
                    break;
                }
            }
            if all {
                out[y * w + x] = 255;
            }
        }
    }
    out
}

fn resize_gray_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let src_im = FirImageRef::new(sw, sh, src, PixelType::U8).unwrap();
    let mut dst_im = FirImage::new(dw, dh, PixelType::U8);
    let mut resizer = Resizer::new();
    resizer
        .resize(
            &src_im,
            &mut dst_im,
            &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
        )
        .unwrap();
    dst_im.into_vec()
}
