//! PP-OCRv4 文字检测预处理、漫画专用 DBPostProcess（空心连体框递归谷底切分 + 轮廓实心度自适应外扩 + 80% 包含去重）
//! 以及白底黑字 / 黑底白字双路灰度统计筛选。

use crate::config::{self, EnhanceConfig};
use anyhow::Result;
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef as FirImageRef},
};
use image::{RgbImage, imageops};
use ndarray::Array4;
use ort::{session::Session, value::TensorRef};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct TextCandidate {
    /// 含 pad 后的最终裁切框 [x0, y0, x1, y1]（原图坐标系）
    pub bbox: [u32; 4],
    /// 检测原始四点多边形（顺时针，原图坐标系）
    pub polygon: [[f32; 2]; 4],
    pub score: f32,
    pub white: f32,
    pub dark: f32,
    pub accepted: bool,
    pub inverted: bool,
    pub reason: String,
}

/// 预处理：短边对齐 >= 1280、宽高 32 对齐、BGR 归一化到 [-1, 1]
pub fn preprocess_det(rgb: &RgbImage) -> Result<(Array4<f32>, u32, u32)> {
    let (w, h) = rgb.dimensions();
    let min_side = w.min(h) as f32;
    let ratio = if min_side < config::DET_MIN_SIDE as f32 {
        config::DET_MIN_SIDE as f32 / min_side
    } else {
        1.0
    };
    let rw = (((w as f32 * ratio) / 32.0).round() as u32 * 32).max(32);
    let rh = (((h as f32 * ratio) / 32.0).round() as u32 * 32).max(32);

    let resized_raw: Vec<u8> = if rw == w && rh == h {
        rgb.as_raw().clone()
    } else {
        let src = FirImageRef::new(w, h, rgb.as_raw(), PixelType::U8x3)
            .map_err(|e| anyhow::anyhow!("det resize src err: {e}"))?;
        let mut dst = FirImage::new(rw, rh, PixelType::U8x3);
        let mut resizer = Resizer::new();
        resizer
            .resize(
                &src,
                &mut dst,
                &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
            )
            .map_err(|e| anyhow::anyhow!("det resize err: {e}"))?;
        dst.into_vec()
    };

    let hw = (rw as usize) * (rh as usize);
    let mut tensor = vec![0f32; 3 * hw];
    let (b_plane, rest) = tensor.split_at_mut(hw);
    let (g_plane, r_plane) = rest.split_at_mut(hw);

    // RapidOCR 使用 BGR 通道顺序，mean=0.5, std=0.5 => val / 127.5 - 1.0
    let scale = 1.0f32 / 127.5f32;
    for (idx, px) in resized_raw.chunks_exact(3).enumerate() {
        r_plane[idx] = px[0] as f32 * scale - 1.0;
        g_plane[idx] = px[1] as f32 * scale - 1.0;
        b_plane[idx] = px[2] as f32 * scale - 1.0;
    }

    let arr = Array4::from_shape_vec((1, 3, rh as usize, rw as usize), tensor)?;
    Ok((arr, rw, rh))
}

/// 运行 PP-OCRv4 检测并完成全部筛选，返回候选框列表
pub fn detect_candidates(
    det_sess: &mut Session,
    rgb: &RgbImage,
    cfg: &EnhanceConfig,
) -> Result<Vec<TextCandidate>> {
    let (orig_w, orig_h) = rgb.dimensions();
    let (input, _rw, _rh) = preprocess_det(rgb)?;
    let inp_ref = TensorRef::from_array_view(&input)?;
    let outputs = det_sess.run(ort::inputs![inp_ref])?;
    let (out_shape, prob_slice) = outputs[0].try_extract_tensor::<f32>()?;
    let ph = out_shape[2] as usize;
    let pw = out_shape[3] as usize;

    let raw_polys = db_postprocess(
        prob_slice,
        pw,
        ph,
        orig_w,
        orig_h,
        0.3,
        0.5,
        1.6,
        true,
        cfg.det_split_hollow,
    );

    let mut rows = Vec::with_capacity(raw_polys.len());
    for (poly, score) in raw_polys {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &poly {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        }
        let det_x0 = (min_x.floor().max(0.0) as u32).min(orig_w);
        let det_y0 = (min_y.floor().max(0.0) as u32).min(orig_h);
        let det_x1 = (max_x.ceil().max(0.0) as u32).min(orig_w);
        let det_y1 = (max_y.ceil().max(0.0) as u32).min(orig_h);

        let bw = det_x1.saturating_sub(det_x0);
        let bh = det_y1.saturating_sub(det_y0);
        let short = bw.min(bh);
        let long = bw.max(bh);
        let aspect = if short > 0 {
            long as f32 / short as f32
        } else {
            f32::INFINITY
        };

        let x0 = det_x0.saturating_sub(cfg.pad_left);
        let y0 = det_y0.saturating_sub(cfg.pad_top);
        let x1 = (det_x1 + cfg.pad_right).min(orig_w);
        let y1 = (det_y1 + cfg.pad_bottom).min(orig_h);

        let mut reason = String::new();
        let mut white = 0.0f32;
        let mut dark = 0.0f32;
        let mut inverted = false;

        if short == 0 {
            reason = "退化框".into();
        } else if short < cfg.det_min_short {
            reason = format!("短边 {short} < {}", cfg.det_min_short);
        } else if long < cfg.det_min_long {
            reason = format!("长边 {long} < {}", cfg.det_min_long);
        } else if aspect > cfg.det_max_aspect {
            reason = format!("长宽比 {aspect:.1} > {}", cfg.det_max_aspect);
        } else if score < cfg.det_score_min {
            reason = format!("置信度 {score:.3} < {}", cfg.det_score_min);
        } else if x1 > x0 && y1 > y0 {
            let mut hist = [0u32; 256];
            let mut total = 0u32;
            let mut white_cnt = 0u32;
            let mut dark_cnt = 0u32;
            let mut inv_dark_cnt = 0u32;
            let mut inv_bright_cnt = 0u32;

            let raw = rgb.as_raw();
            let stride = orig_w as usize * 3;
            for yy in y0..y1 {
                let row_off = yy as usize * stride;
                for xx in x0..x1 {
                    let o = row_off + xx as usize * 3;
                    // PIL convert("L") ITU-R 601-2: 0.299 R + 0.587 G + 0.114 B
                    let g = ((raw[o] as u32 * 299 + raw[o + 1] as u32 * 587 + raw[o + 2] as u32 * 114 + 500)
                        / 1000) as u8;
                    hist[g as usize] += 1;
                    total += 1;
                    if g > cfg.det_white_level {
                        white_cnt += 1;
                    }
                    if g < cfg.det_dark_level {
                        dark_cnt += 1;
                    }
                    if g < config::INV_TEXT_DARK_LEVEL {
                        inv_dark_cnt += 1;
                    }
                    if g > config::INV_TEXT_BRIGHT_LEVEL {
                        inv_bright_cnt += 1;
                    }
                }
            }
            let denom = total.max(1) as f32;
            white = white_cnt as f32 / denom;
            dark = dark_cnt as f32 / denom;
            let p90 = hist_percentile(&hist, total, 0.90);

            if white < cfg.det_white_min {
                reason = format!("白底占比 {white:.3} < {}", cfg.det_white_min);
            } else if cfg.det_white_p90_min > 0 && p90 < cfg.det_white_p90_min {
                reason = format!("白底高亮分位 {p90} < {}", cfg.det_white_p90_min);
            } else if !(dark > cfg.det_dark_min && dark < cfg.det_dark_max) {
                reason = format!("笔画占比 {dark:.3} 越界");
            }

            if !reason.is_empty()
                && cfg.inverted_text_enable
                && score >= config::INV_TEXT_SCORE_MIN
            {
                let dark_bg = inv_dark_cnt as f32 / denom;
                let bright_fg = inv_bright_cnt as f32 / denom;
                let p10 = hist_percentile(&hist, total, 0.10);
                let p95 = hist_percentile(&hist, total, 0.95);
                if dark_bg >= config::INV_TEXT_DARK_MIN
                    && bright_fg >= config::INV_TEXT_BRIGHT_MIN
                    && bright_fg <= config::INV_TEXT_BRIGHT_MAX
                    && p10 <= config::INV_TEXT_P10_MAX
                    && p95 >= config::INV_TEXT_P95_MIN
                {
                    reason.clear();
                    inverted = true;
                }
            }
        }

        rows.push(TextCandidate {
            bbox: [x0, y0, x1, y1],
            polygon: poly,
            score,
            white,
            dark,
            accepted: reason.is_empty(),
            inverted,
            reason,
        });
    }

    Ok(rows)
}

fn hist_percentile(hist: &[u32; 256], total: u32, q: f32) -> u8 {
    if total == 0 {
        return 0;
    }
    let target = ((total - 1) as f32 * q).round() as u32;
    let mut acc = 0u32;
    for (val, &c) in hist.iter().enumerate() {
        acc += c;
        if acc > target {
            return val as u8;
        }
    }
    255
}

// ---------------------------------------------------------------- DBPostProcess

struct Component {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mask: Vec<u8>, // w * h, 0 or 255
    area: usize,
}

fn db_postprocess(
    prob: &[f32],
    pw: usize,
    ph: usize,
    orig_w: u32,
    orig_h: u32,
    thresh: f32,
    box_thresh: f32,
    base_unclip: f32,
    use_dilation: bool,
    split_hollow: bool,
) -> Vec<([[f32; 2]; 4], f32)> {
    let mut seg = vec![0u8; pw * ph];
    for (i, &v) in prob.iter().enumerate().take(pw * ph) {
        if v > thresh {
            seg[i] = 255;
        }
    }
    let mask = if use_dilation {
        dilate_2x2(&seg, pw, ph)
    } else {
        seg
    };

    let comps = connected_components(&mask, pw, ph, 1000);
    let mut raw_candidates: Vec<([[f32; 2]; 4], f32)> = Vec::new();

    for comp in comps {
        if split_hollow {
            let fill = comp.area as f32 / (comp.w * comp.h).max(1) as f32;
            if (comp.w >= 48 || comp.h >= 60) && fill < 0.50 {
                let pieces = split_hollow_mask(&comp.mask, comp.w, comp.h, 0);
                if pieces.len() > 1 {
                    for (px, py, pw_p, ph_p, pm, parea) in pieces {
                        let sub = Component {
                            x0: comp.x0 + px,
                            y0: comp.y0 + py,
                            w: pw_p,
                            h: ph_p,
                            mask: pm,
                            area: parea,
                        };
                        if let Some(item) = emit_component(
                            &sub,
                            prob,
                            pw,
                            ph,
                            orig_w,
                            orig_h,
                            box_thresh,
                            base_unclip,
                            split_hollow,
                        ) {
                            raw_candidates.push(item);
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(item) = emit_component(
            &comp,
            prob,
            pw,
            ph,
            orig_w,
            orig_h,
            box_thresh,
            base_unclip,
            split_hollow,
        ) {
            raw_candidates.push(item);
        }
    }

    if !split_hollow {
        return raw_candidates;
    }

    // 按面积从大到小排序，剔除被更大框包含 >80% 的冗余子框
    raw_candidates.sort_by(|a, b| {
        let area_a = poly_aabb_area(&a.0);
        let area_b = poly_aabb_area(&b.0);
        area_b.partial_cmp(&area_a).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<([[f32; 2]; 4], f32)> = Vec::with_capacity(raw_candidates.len());
    for (poly, sc) in raw_candidates {
        let (ax0, ay0, ax1, ay1) = poly_aabb(&poly);
        let a_area = ((ax1 - ax0) * (ay1 - ay0)).max(1.0);
        let mut inside = false;
        for (kpoly, _) in &kept {
            let (kx0, ky0, kx1, ky1) = poly_aabb(kpoly);
            let ix = (ax1.min(kx1) - ax0.max(kx0)).max(0.0);
            let iy = (ay1.min(ky1) - ay0.max(ky0)).max(0.0);
            if (ix * iy) / a_area > 0.80 {
                inside = true;
                break;
            }
        }
        if !inside {
            kept.push((poly, sc));
        }
    }
    kept
}

fn dilate_2x2(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    // OpenCV dilate with 2x2 anchor (0,0) covers (x,y), (x+1,y), (x,y+1), (x+1,y+1)
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x1 = (x + 1).min(w - 1);
            if src[y * w + x] != 0
                || src[y * w + x1] != 0
                || src[y1 * w + x] != 0
                || src[y1 * w + x1] != 0
            {
                dst[y * w + x] = 255;
            }
        }
    }
    dst
}

fn connected_components(mask: &[u8], w: usize, h: usize, max_count: usize) -> Vec<Component> {
    let mut visited = vec![0u8; w * h];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();
    let mut pixels = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let idx = sy * w + sx;
            if mask[idx] == 0 || visited[idx] != 0 {
                continue;
            }
            visited[idx] = 1;
            queue.clear();
            pixels.clear();
            queue.push_back((sx, sy));
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some((x, y)) = queue.pop_front() {
                pixels.push((x, y));
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(h - 1);
                for ny in y_lo..=y_hi {
                    for nx in x_lo..=x_hi {
                        let nidx = ny * w + nx;
                        if mask[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let cw = max_x - min_x + 1;
            let ch = max_y - min_y + 1;
            if cw < 3 || ch < 3 || pixels.len() < 9 {
                continue;
            }
            let mut cmask = vec![0u8; cw * ch];
            for &(px, py) in &pixels {
                cmask[(py - min_y) * cw + (px - min_x)] = 255;
            }
            comps.push(Component {
                x0: min_x,
                y0: min_y,
                w: cw,
                h: ch,
                mask: cmask,
                area: pixels.len(),
            });
            if comps.len() >= max_count {
                return comps;
            }
        }
    }
    comps
}

/// 递归沿低占空比谷底切分 L/U 形连体多列文字连通域
fn split_hollow_mask(
    sub: &[u8],
    w: usize,
    h: usize,
    depth: usize,
) -> Vec<(usize, usize, usize, usize, Vec<u8>, usize)> {
    let area = sub.iter().filter(|&&v| v != 0).count();
    if area < 16 {
        return Vec::new();
    }
    let fill = area as f32 / (w * h).max(1) as f32;
    if depth >= 4 || fill >= 0.50 || (w < 42 && h < 42) {
        return vec![(0, 0, w, h, sub.to_vec(), area)];
    }

    let mut best_axis: i32 = -1;
    let mut best_pos: usize = 0;
    let mut best_ratio: f32 = 1.0;

    if h >= 60 {
        let margin_y = (h / 6).max(12);
        if h > margin_y * 2 {
            for y in margin_y..(h - margin_y) {
                let row = &sub[y * w..(y + 1) * w];
                let occ = row.iter().filter(|&&v| v != 0).count() as f32 / w as f32;
                if occ < 0.28 && occ < best_ratio {
                    best_ratio = occ;
                    best_axis = 0;
                    best_pos = y;
                }
            }
        }
    }
    if w >= 48 {
        let margin_x = (w / 6).max(10);
        if w > margin_x * 2 {
            for x in margin_x..(w - margin_x) {
                let mut cnt = 0usize;
                for y in 0..h {
                    if sub[y * w + x] != 0 {
                        cnt += 1;
                    }
                }
                let occ = cnt as f32 / h as f32;
                if occ < 0.28 && occ < best_ratio {
                    best_ratio = occ;
                    best_axis = 1;
                    best_pos = x;
                }
            }
        }
    }

    if best_axis == -1 {
        return vec![(0, 0, w, h, sub.to_vec(), area)];
    }

    let parts: Vec<(usize, usize, usize, usize, Vec<u8>)> = if best_axis == 0 {
        let p1 = sub[..best_pos * w].to_vec();
        let p2 = sub[best_pos * w..].to_vec();
        vec![(0, 0, w, best_pos, p1), (0, best_pos, w, h - best_pos, p2)]
    } else {
        let w1 = best_pos;
        let w2 = w - best_pos;
        let mut p1 = vec![0u8; w1 * h];
        let mut p2 = vec![0u8; w2 * h];
        for y in 0..h {
            p1[y * w1..(y + 1) * w1].copy_from_slice(&sub[y * w..y * w + w1]);
            p2[y * w2..(y + 1) * w2].copy_from_slice(&sub[y * w + w1..(y + 1) * w]);
        }
        vec![(0, 0, w1, h, p1), (best_pos, 0, w2, h, p2)]
    };

    let mut out = Vec::new();
    for (ox, oy, pw_p, ph_p, pmask) in parts {
        if pw_p < 4 || ph_p < 4 {
            continue;
        }
        for c in connected_components(&pmask, pw_p, ph_p, 64) {
            if c.w < 4 || c.h < 4 {
                continue;
            }
            for (sx, sy, sw, sh, sm, sarea) in split_hollow_mask(&c.mask, c.w, c.h, depth + 1) {
                out.push((ox + c.x0 + sx, oy + c.y0 + sy, sw, sh, sm, sarea));
            }
        }
    }
    out
}

fn emit_component(
    comp: &Component,
    prob: &[f32],
    pw: usize,
    ph: usize,
    orig_w: u32,
    orig_h: u32,
    box_thresh: f32,
    base_unclip: f32,
    split_hollow: bool,
) -> Option<([[f32; 2]; 4], f32)> {
    // 1. 慢速打分：直接在连通域实际掩膜像素上计算 prob 均值
    let mut sum_p = 0.0f64;
    let mut cnt = 0usize;
    let mut boundary_pts: Vec<[f32; 2]> = Vec::new();

    for ly in 0..comp.h {
        let gy = comp.y0 + ly;
        for lx in 0..comp.w {
            if comp.mask[ly * comp.w + lx] == 0 {
                continue;
            }
            let gx = comp.x0 + lx;
            sum_p += prob[gy * pw + gx] as f64;
            cnt += 1;
            // 仅收集边界像素加速凸包计算
            let is_edge = lx == 0
                || ly == 0
                || lx + 1 == comp.w
                || ly + 1 == comp.h
                || comp.mask[ly * comp.w + lx - 1] == 0
                || comp.mask[ly * comp.w + lx + 1] == 0
                || comp.mask[(ly - 1) * comp.w + lx] == 0
                || comp.mask[(ly + 1) * comp.w + lx] == 0;
            if is_edge {
                boundary_pts.push([gx as f32, gy as f32]);
            }
        }
    }
    if cnt == 0 || boundary_pts.len() < 3 {
        return None;
    }
    let score = (sum_p / cnt as f64) as f32;
    if score < box_thresh {
        return None;
    }

    // 2. 凸包 + 最小面积旋转外接矩形
    let hull = convex_hull(&boundary_pts);
    let (rect_pts, rect_w, rect_h) = min_area_rect(&hull)?;
    let sside = rect_w.min(rect_h);
    if sside < 3.0 {
        return None;
    }

    // 3. 轮廓实心度自适应 unclip 扩张（与 Python 版公式完全一致）
    let rect_area = (rect_w * rect_h).max(1.0);
    let unclip_ratio = if split_hollow {
        (base_unclip * ((cnt as f32 / rect_area) * 1.25).min(1.0)).max(0.6)
    } else {
        base_unclip
    };
    let perimeter = 2.0 * (rect_w + rect_h);
    let expand = rect_area * unclip_ratio / perimeter.max(1.0);

    // 矩形向四条边外法向扩展 expand（等同于 pyclipper offset_polygon 对矩形的扩张）
    let expanded = expand_rect(rect_pts, expand);
    let new_sside = (rect_w + 2.0 * expand).min(rect_h + 2.0 * expand);
    if new_sside < 5.0 {
        return None;
    }

    // 4. 映射回原图坐标并裁剪到边界
    let sx = orig_w as f32 / pw as f32;
    let sy = orig_h as f32 / ph as f32;
    let mut mapped = [[0.0f32; 2]; 4];
    for (i, p) in expanded.iter().enumerate() {
        mapped[i][0] = (p[0] * sx).round().clamp(0.0, orig_w as f32);
        mapped[i][1] = (p[1] * sy).round().clamp(0.0, orig_h as f32);
    }
    let ordered = order_points_clockwise(mapped);
    let rw = dist(ordered[0], ordered[1]);
    let rh = dist(ordered[0], ordered[3]);
    if rw <= 3.0 || rh <= 3.0 {
        return None;
    }
    Some((ordered, score))
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

fn order_points_clockwise(pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let mut sorted = pts;
    sorted.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut left = [sorted[0], sorted[1]];
    let mut right = [sorted[2], sorted[3]];
    left.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
    let tl = left[0];
    let bl = left[1];
    right.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
    let tr = right[0];
    let br = right[1];
    [tl, tr, br, bl]
}

fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// 在凸包边方向上搜索最小面积外接矩形，返回 (4角点, width, height)
fn min_area_rect(hull: &[[f32; 2]]) -> Option<([[f32; 2]; 4], f32, f32)> {
    if hull.is_empty() {
        return None;
    }
    if hull.len() == 1 {
        return None;
    }
    let mut best_area = f32::INFINITY;
    let mut best_rect = [[0.0f32; 2]; 4];
    let mut best_w = 0.0f32;
    let mut best_h = 0.0f32;

    let n = hull.len();
    for i in 0..n {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % n];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &p in hull {
            let pu = p[0] * ux + p[1] * uy;
            let pv = p[0] * vx + p[1] * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if area < best_area {
            best_area = area;
            best_w = w;
            best_h = h;
            let to_xy = |u: f32, v: f32| [u * ux + v * vx, u * uy + v * vy];
            best_rect = [
                to_xy(min_u, min_v),
                to_xy(max_u, min_v),
                to_xy(max_u, max_v),
                to_xy(min_u, max_v),
            ];
        }
    }
    if best_area.is_finite() {
        Some((best_rect, best_w, best_h))
    } else {
        None
    }
}

/// 将有序矩形（p0,p1,p2,p3 绕中心排列）沿两组正交边方向各外扩 `d`
fn expand_rect(rect: [[f32; 2]; 4], d: f32) -> [[f32; 2]; 4] {
    let e0 = [rect[1][0] - rect[0][0], rect[1][1] - rect[0][1]];
    let e1 = [rect[3][0] - rect[0][0], rect[3][1] - rect[0][1]];
    let l0 = (e0[0] * e0[0] + e0[1] * e0[1]).sqrt().max(1e-6);
    let l1 = (e1[0] * e1[0] + e1[1] * e1[1]).sqrt().max(1e-6);
    let u = [e0[0] / l0 * d, e0[1] / l0 * d];
    let v = [e1[0] / l1 * d, e1[1] / l1 * d];
    [
        [rect[0][0] - u[0] - v[0], rect[0][1] - u[1] - v[1]],
        [rect[1][0] + u[0] - v[0], rect[1][1] + u[1] - v[1]],
        [rect[2][0] + u[0] + v[0], rect[2][1] + u[1] + v[1]],
        [rect[3][0] - u[0] + v[0], rect[3][1] - u[1] + v[1]],
    ]
}

fn poly_aabb(poly: &[[f32; 2]; 4]) -> (f32, f32, f32, f32) {
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in poly {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    (x0, y0, x1, y1)
}

fn poly_aabb_area(poly: &[[f32; 2]; 4]) -> f32 {
    let (x0, y0, x1, y1) = poly_aabb(poly);
    ((x1 - x0) * (y1 - y0)).max(0.0)
}

#[allow(dead_code)]
pub fn crop_rgb(rgb: &RgbImage, bbox: [u32; 4]) -> RgbImage {
    let [x0, y0, x1, y1] = bbox;
    imageops::crop_imm(rgb, x0, y0, x1 - x0, y1 - y0).to_image()
}
