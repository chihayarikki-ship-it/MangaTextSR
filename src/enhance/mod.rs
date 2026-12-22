pub mod blend;
pub mod det;

use crate::config::{self, DeviceKind, EnhanceConfig};
use crate::enhance::det::TextCandidate;
use crate::paths;
use anyhow::{Context, Result, bail};
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef as FirImageRef},
};
use image::{DynamicImage, GrayImage, RgbImage, imageops};
use ndarray::Array4;
use ort::{
    ep,
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const ART_SCALE: usize = 4;
const TEXT_SCALE: usize = 4;

#[derive(Debug, Clone)]
pub struct EnhanceTimings {
    pub art_s: f64,
    pub detect_s: f64,
    pub text_s: f64,
}

#[derive(Debug, Clone)]
pub struct RegionOverlay {
    pub bbox: [u32; 4],
    pub inverted: bool,
}

#[derive(Debug, Clone)]
pub struct EnhanceResult {
    pub image: DynamicImage,
    pub regions: Vec<[u32; 4]>,
    pub region_overlays: Vec<RegionOverlay>,
    pub inverted_regions: usize,
    pub candidates_total: usize,
    pub mono: bool,
    pub timings: EnhanceTimings,
    pub device_label: String,
    pub text_batches: usize,
}

pub struct Enhancer {
    pub cfg: EnhanceConfig,
    pub device_label: String,
    _env: ort::environment::Environment,
    art_sess: Session,
    text_sess: Option<Session>,
    /// 单独放入 Arc<Mutex<Session>> 以便流水线在 CPU 后台线程跨页预取第 N+1 页检测
    det_sess: Option<Arc<Mutex<Session>>>,
}

impl Enhancer {
    pub fn new(cfg: EnhanceConfig) -> Result<Self> {
        let models = paths::models_dir();
        let art_path = models.join(config::ART_MODEL_FILE);
        let text_path = models.join(config::TEXT_MODEL_FILE);
        let det_path = models.join(config::DET_MODEL_FILE);
        if !art_path.is_file() {
            bail!("找不到画面模型：{}", art_path.display());
        }
        if cfg.text_enable && (!text_path.is_file() || !det_path.is_file()) {
            bail!("找不到文字模型或检测模型（{}）", models.display());
        }

        let env = ort::init().with_name("MangaTextSR").build()?;
        let (art_sess, resolved_device) = build_gpu_session(&env, &art_path, cfg.device)
            .with_context(|| format!("加载画面模型失败：{}", art_path.display()))?;

        let text_sess = if cfg.text_enable {
            let (s, _) = build_gpu_session(&env, &text_path, match resolved_device.as_str() {
                "directml" => DeviceKind::DirectMl,
                "cuda" => DeviceKind::Cuda,
                _ => DeviceKind::Cpu,
            })
            .with_context(|| format!("加载文字模型失败：{}", text_path.display()))?;
            Some(s)
        } else {
            None
        };

        let det_sess = if cfg.text_enable {
            let s = (|| -> ort::Result<Session> {
                let mut b = Session::builder(&env)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?
                    .with_intra_threads(4)?
                    .with_inter_threads(1)?;
                b = b.with_execution_providers([ep::CPU::default().build()])?;
                b.commit_from_file(&det_path)
            })()
            .map_err(|e| anyhow::anyhow!("加载文字检测模型失败（{}）：{e}", det_path.display()))?;
            Some(Arc::new(Mutex::new(s)))
        } else {
            None
        };

        Ok(Self {
            cfg,
            device_label: resolved_device,
            _env: env,
            art_sess,
            text_sess,
            det_sess,
        })
    }

    pub fn detector_handle(&self) -> Option<Arc<Mutex<Session>>> {
        self.det_sess.as_ref().map(Arc::clone)
    }

    /// 可在后台 CPU 线程独立调用，不占用 GPU
    pub fn detect_candidates_with_handle(
        handle: &Mutex<Session>,
        page: &DynamicImage,
        cfg: &EnhanceConfig,
    ) -> Result<(Vec<TextCandidate>, f64)> {
        let rgb = page.to_rgb8();
        let t0 = Instant::now();
        let mut guard = handle
            .lock()
            .map_err(|_| anyhow::anyhow!("检测器锁已损坏"))?;
        let cands = det::detect_candidates(&mut guard, &rgb, cfg)?;
        Ok((cands, t0.elapsed().as_secs_f64()))
    }

    pub fn enhance(
        &mut self,
        page: &DynamicImage,
        precomputed: Option<(Vec<TextCandidate>, f64)>,
    ) -> Result<EnhanceResult> {
        let plain_gray = matches!(page, DynamicImage::ImageLuma8(_));
        let rgb = page.to_rgb8();
        let mono = plain_gray || blend::is_mono(&rgb);

        // 1. 画面 4x 超分 + 同步/预取文字检测
        let t_art = Instant::now();
        let (base_res, det_res) = if self.cfg.text_enable && precomputed.is_none() {
            // 画面在 GPU，检测在 CPU：用 scoped thread 真正并行重叠
            if let Some(det_arc) = self.det_sess.as_ref().map(Arc::clone) {
                let cfg_clone = self.cfg.clone();
                let rgb_ref = &rgb;
                let mut art_out: Result<RgbImage> = Err(anyhow::anyhow!("uninit"));
                let mut det_out: Result<(Vec<TextCandidate>, f64)> = Ok((Vec::new(), 0.0));
                std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        let t0 = Instant::now();
                        let mut guard = det_arc
                            .lock()
                            .map_err(|_| anyhow::anyhow!("检测器锁损坏"))?;
                        let c = det::detect_candidates(&mut guard, rgb_ref, &cfg_clone)?;
                        Ok::<_, anyhow::Error>((c, t0.elapsed().as_secs_f64()))
                    });
                    art_out = self.run_art_4x(rgb_ref);
                    det_out = h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("检测线程崩溃")));
                });
                (art_out?, det_out?)
            } else {
                (self.run_art_4x(&rgb)?, (Vec::new(), 0.0))
            }
        } else {
            let base = self.run_art_4x(&rgb)?;
            let det = precomputed.unwrap_or((Vec::new(), 0.0));
            (base, det)
        };
        let art_s = t_art.elapsed().as_secs_f64();
        let (candidates, detect_s) = det_res;
        let mut base = base_res;

        // 2. 文字双路（白底黑字 + 黑底白字反色）分桶合批 TextBSR + 形态学柔边融合
        let t_text = Instant::now();
        let scale_x = base.width() as f32 / rgb.width() as f32;
        let scale_y = base.height() as f32 / rgb.height() as f32;

        let accepted: Vec<&TextCandidate> = candidates.iter().filter(|c| c.accepted).collect();
        let mut regions = Vec::with_capacity(accepted.len());
        let mut region_overlays = Vec::with_capacity(accepted.len());
        let mut inverted_regions = 0usize;
        let mut text_batches = 0usize;

        if self.cfg.text_enable && !accepted.is_empty() && self.text_sess.is_some() {
            let mut crops: Vec<RgbImage> = Vec::with_capacity(accepted.len());
            let mut strip_sizes: Vec<(u32, u32)> = Vec::with_capacity(accepted.len());

            for cand in &accepted {
                let raw_crop = det::crop_rgb(&rgb, cand.bbox);
                let crop = if cand.inverted {
                    inverted_regions += 1;
                    blend::invert_rgb(&raw_crop)
                } else {
                    raw_crop
                };
                let sz = self.strip_size(crop.width(), crop.height());
                crops.push(crop);
                strip_sizes.push(sz);
            }

            // 按分桶尺寸分组（BTreeMap 保证确定性顺序）
            let mut groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
            for (idx, &ssz) in strip_sizes.iter().enumerate() {
                let bk = self.bucket_size(ssz);
                groups.entry(bk).or_default().push(idx);
            }

            let mut patches: Vec<Option<RgbImage>> = vec![None; crops.len()];
            for (bucket_sz, indices) in groups {
                let limit = self.bucket_batch_limit(bucket_sz);
                for chunk in indices.chunks(limit) {
                    text_batches += 1;
                    let batch_crops: Vec<&RgbImage> = chunk.iter().map(|&i| &crops[i]).collect();
                    let batch_sizes: Vec<(u32, u32)> =
                        chunk.iter().map(|&i| strip_sizes[i]).collect();
                    let strips = self.run_text_bucket(&batch_crops, &batch_sizes, bucket_sz)?;

                    for (stripe, &idx) in strips.into_iter().zip(chunk.iter()) {
                        let crop = &crops[idx];
                        let tw = (crop.width() as f32 * scale_x).round().max(1.0) as u32;
                        let th = (crop.height() as f32 * scale_y).round().max(1.0) as u32;
                        let mut patch = resize_rgb(&stripe, tw, th, FilterType::Lanczos3)?;
                        if accepted[idx].inverted {
                            patch = blend::invert_rgb(&patch);
                        }
                        if mono && self.cfg.text_edge_percent > 0 {
                            patch = blend::unsharp_mask(
                                &patch,
                                0.35 * scale_x.min(scale_y),
                                self.cfg.text_edge_percent,
                                4,
                            );
                        }
                        patches[idx] = Some(patch);
                    }
                }
            }

            for (idx, cand) in accepted.iter().enumerate() {
                if let Some(patch) = patches[idx].as_ref() {
                    let mask = blend::compose_mask(
                        &crops[idx],
                        cand,
                        patch.width(),
                        patch.height(),
                        scale_x,
                        scale_y,
                        &self.cfg,
                    );
                    let dx = (cand.bbox[0] as f32 * scale_x).round() as i32;
                    let dy = (cand.bbox[1] as f32 * scale_y).round() as i32;
                    blend::paste_with_mask(&mut base, patch, &mask, dx, dy);
                    regions.push(cand.bbox);
                    region_overlays.push(RegionOverlay {
                        bbox: cand.bbox,
                        inverted: cand.inverted,
                    });
                }
            }
        }
        let text_s = t_text.elapsed().as_secs_f64();

        let final_image = if mono {
            DynamicImage::ImageLuma8(rgb_to_luma(&base))
        } else {
            DynamicImage::ImageRgb8(base)
        };

        Ok(EnhanceResult {
            image: final_image,
            regions,
            region_overlays,
            inverted_regions,
            candidates_total: candidates.len(),
            mono,
            timings: EnhanceTimings {
                art_s,
                detect_s,
                text_s,
            },
            device_label: self.device_label.clone(),
            text_batches,
        })
    }

    // ------------------------------------------------------------ 画面 4x 推理

    fn run_art_4x(&mut self, rgb: &RgbImage) -> Result<RgbImage> {
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;
        let tile = self.cfg.art_tile;
        let pad = self.cfg.art_pad;

        // 整页单块直出快速路径
        if w <= tile && h <= tile {
            let input = rgb_to_nchw_01(rgb);
            let inp_ref = TensorRef::from_array_view(&input)?;
            let outputs = self.art_sess.run(ort::inputs![inp_ref])?;
            let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()?;
            return Ok(nchw_01_to_rgb(out_slice, w * ART_SCALE, h * ART_SCALE));
        }

        // 超大页分块推理（每块带 pad 上下文防拼缝）
        let out_w = w * ART_SCALE;
        let out_h = h * ART_SCALE;
        let mut out_buf = vec![0u8; out_w * out_h * 3];

        let mut top = 0usize;
        while top < h {
            let bottom = (top + tile).min(h);
            let mut left = 0usize;
            while left < w {
                let right = (left + tile).min(w);
                let y0 = top.saturating_sub(pad);
                let x0 = left.saturating_sub(pad);
                let y1 = (bottom + pad).min(h);
                let x1 = (right + pad).min(w);

                let sub = imageops::crop_imm(rgb, x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32).to_image();
                let input = rgb_to_nchw_01(&sub);
                let inp_ref = TensorRef::from_array_view(&input)?;
                let outputs = self.art_sess.run(ort::inputs![inp_ref])?;
                let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()?;
                let tile_rgb = nchw_01_to_rgb(out_slice, (x1 - x0) * ART_SCALE, (y1 - y0) * ART_SCALE);

                let crop_y0 = (top - y0) * ART_SCALE;
                let crop_x0 = (left - x0) * ART_SCALE;
                let copy_h = (bottom - top) * ART_SCALE;
                let copy_w = (right - left) * ART_SCALE;
                let src_stride = (x1 - x0) * ART_SCALE * 3;
                let dst_stride = out_w * 3;

                for dy in 0..copy_h {
                    let s_off = (crop_y0 + dy) * src_stride + crop_x0 * 3;
                    let d_off = (top * ART_SCALE + dy) * dst_stride + left * ART_SCALE * 3;
                    out_buf[d_off..d_off + copy_w * 3]
                        .copy_from_slice(&tile_rgb.as_raw()[s_off..s_off + copy_w * 3]);
                }
                left += tile;
            }
            top += tile;
        }
        Ok(RgbImage::from_raw(out_w as u32, out_h as u32, out_buf).unwrap())
    }

    // ------------------------------------------------------------ 文字分桶合批 4x 推理

    fn strip_size(&self, w: u32, h: u32) -> (u32, u32) {
        let mut short = self.cfg.text_short_side;
        if self.cfg.preserve_large_text {
            short = config::TEXT_MAX_SHORT_SIDE.min(short.max(w.min(h)));
        }
        if h > w {
            (short, ((h as f32 * short as f32 / w as f32).round() as u32).max(1))
        } else {
            (((w as f32 * short as f32 / h as f32).round() as u32).max(1), short)
        }
    }

    fn bucket_size(&self, strip_sz: (u32, u32)) -> (u32, u32) {
        let step_base = self.cfg.text_bucket_step;
        if step_base == 0 {
            return strip_sz;
        }
        let (sw, sh) = strip_sz;
        let vert = sh > sw;
        let (short_s, long_s) = if vert { (sw, sh) } else { (sh, sw) };
        // 紧凑步长避免过度 reflect pad 膨胀计算面积（实测比粗步长快 1.5x+）
        let long_step = if long_s <= 256 {
            step_base
        } else {
            step_base * 2
        };
        let b_long = long_s.div_ceil(long_step) * long_step;
        if vert { (short_s, b_long) } else { (b_long, short_s) }
    }

    fn bucket_batch_limit(&self, bucket_sz: (u32, u32)) -> usize {
        let out_bytes =
            (bucket_sz.0 as usize) * (bucket_sz.1 as usize) * TEXT_SCALE * TEXT_SCALE * 3;
        let mem_limit = (96 * 1024 * 1024 / out_bytes.max(1)).max(1);
        config::TEXT_MAX_BATCH.min(mem_limit).max(1)
    }

    fn run_text_bucket(
        &mut self,
        crops: &[&RgbImage],
        strip_sizes: &[(u32, u32)],
        bucket_sz: (u32, u32),
    ) -> Result<Vec<RgbImage>> {
        let bw = bucket_sz.0 as usize;
        let bh = bucket_sz.1 as usize;
        let n = crops.len();
        let plane = bw * bh;
        let mut batch_buf = vec![0f32; n * 3 * plane];

        for (bi, (&crop, &(sw, sh))) in crops.iter().zip(strip_sizes.iter()).enumerate() {
            let strip = resize_rgb(crop, sw, sh, FilterType::Bilinear)?;
            let sw_u = sw as usize;
            let sh_u = sh as usize;
            let s_raw = strip.as_raw();
            let base_off = bi * 3 * plane;

            // 填充到 (bw, bh)：优先 reflect，超界回退 edge 复制
            let use_reflect = (bw - sw_u) < sw_u && (bh - sh_u) < sh_u;
            for y in 0..bh {
                let sy = if y < sh_u {
                    y
                } else if use_reflect {
                    sh_u - 2 - (y - sh_u)
                } else {
                    sh_u - 1
                };
                for x in 0..bw {
                    let sx = if x < sw_u {
                        x
                    } else if use_reflect {
                        sw_u - 2 - (x - sw_u)
                    } else {
                        sw_u - 1
                    };
                    let so = (sy * sw_u + sx) * 3;
                    let idx = y * bw + x;
                    batch_buf[base_off + idx] = s_raw[so] as f32 / 127.5 - 1.0;
                    batch_buf[base_off + plane + idx] = s_raw[so + 1] as f32 / 127.5 - 1.0;
                    batch_buf[base_off + 2 * plane + idx] = s_raw[so + 2] as f32 / 127.5 - 1.0;
                }
            }
        }

        let tile = self.cfg.text_tile;
        let pad = self.cfg.text_pad;
        let out_w = bw * TEXT_SCALE;
        let out_h = bh * TEXT_SCALE;
        let mut out_imgs: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; out_w * out_h * 3]).collect();

        let text_sess = self.text_sess.as_mut().expect("text_sess missing");
        if bw <= tile && bh <= tile {
            let input = Array4::from_shape_vec((n, 3, bh, bw), batch_buf)?;
            let inp_ref = TensorRef::from_array_view(&input)?;
            let outputs = text_sess.run(ort::inputs![inp_ref])?;
            let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()?;
            fill_text_batch_output(out_slice, n, out_w, out_h, &mut out_imgs);
        } else {
            // 超长条带分块推理
            let mut top = 0usize;
            while top < bh {
                let bottom = (top + tile).min(bh);
                let mut left = 0usize;
                while left < bw {
                    let right = (left + tile).min(bw);
                    let y0 = top.saturating_sub(pad);
                    let x0 = left.saturating_sub(pad);
                    let y1 = (bottom + pad).min(bh);
                    let x1 = (right + pad).min(bw);
                    let tw = x1 - x0;
                    let th = y1 - y0;

                    let mut sub_buf = vec![0f32; n * 3 * tw * th];
                    for bi in 0..n {
                        for c in 0..3 {
                            let s_base = (bi * 3 + c) * plane;
                            let d_base = (bi * 3 + c) * (tw * th);
                            for dy in 0..th {
                                let src_start = s_base + (y0 + dy) * bw + x0;
                                let dst_start = d_base + dy * tw;
                                sub_buf[dst_start..dst_start + tw]
                                    .copy_from_slice(&batch_buf[src_start..src_start + tw]);
                            }
                        }
                    }

                    let input = Array4::from_shape_vec((n, 3, th, tw), sub_buf)?;
                    let inp_ref = TensorRef::from_array_view(&input)?;
                    let outputs = text_sess.run(ort::inputs![inp_ref])?;
                    let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()?;
                    let tile_ow = tw * TEXT_SCALE;
                    let tile_oh = th * TEXT_SCALE;
                    let mut tile_imgs: Vec<Vec<u8>> =
                        (0..n).map(|_| vec![0u8; tile_ow * tile_oh * 3]).collect();
                    fill_text_batch_output(out_slice, n, tile_ow, tile_oh, &mut tile_imgs);

                    let cy0 = (top - y0) * TEXT_SCALE;
                    let cx0 = (left - x0) * TEXT_SCALE;
                    let copy_h = (bottom - top) * TEXT_SCALE;
                    let copy_w = (right - left) * TEXT_SCALE;
                    for bi in 0..n {
                        for dy in 0..copy_h {
                            let s_off = (cy0 + dy) * tile_ow * 3 + cx0 * 3;
                            let d_off = (top * TEXT_SCALE + dy) * out_w * 3 + left * TEXT_SCALE * 3;
                            out_imgs[bi][d_off..d_off + copy_w * 3]
                                .copy_from_slice(&tile_imgs[bi][s_off..s_off + copy_w * 3]);
                        }
                    }
                    left += tile;
                }
                top += tile;
            }
        }

        // 裁回每条原本的 (sw*4, sh*4)
        let mut results = Vec::with_capacity(n);
        for (bi, &(sw, sh)) in strip_sizes.iter().enumerate() {
            let full = RgbImage::from_raw(out_w as u32, out_h as u32, std::mem::take(&mut out_imgs[bi]))
                .unwrap();
            let cw = sw * TEXT_SCALE as u32;
            let ch = sh * TEXT_SCALE as u32;
            if cw == full.width() && ch == full.height() {
                results.push(full);
            } else {
                results.push(imageops::crop_imm(&full, 0, 0, cw, ch).to_image());
            }
        }
        Ok(results)
    }
}

fn build_gpu_session(
    env: &ort::environment::Environment,
    model_path: &Path,
    requested: DeviceKind,
) -> Result<(Session, String)> {
    let try_order: Vec<DeviceKind> = match requested {
        DeviceKind::Auto => vec![DeviceKind::DirectMl, DeviceKind::Cuda, DeviceKind::Cpu],
        DeviceKind::DirectMl => vec![DeviceKind::DirectMl],
        DeviceKind::Cuda => vec![DeviceKind::Cuda],
        DeviceKind::Cpu => vec![DeviceKind::Cpu],
    };
    let mut last_err = String::new();
    for kind in try_order {
        let res = (|| -> ort::Result<Session> {
            let mut b = Session::builder(env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?;
            b = match kind {
                DeviceKind::DirectMl => b
                    .with_memory_pattern(false)?
                    .with_parallel_execution(false)?
                    .with_execution_providers([ep::DirectML::default().build().error_on_failure()])?,
                DeviceKind::Cuda => {
                    b.with_execution_providers([ep::CUDA::default().build().error_on_failure()])?
                }
                DeviceKind::Cpu | DeviceKind::Auto => {
                    b.with_execution_providers([ep::CPU::default().build()])?
                }
            };
            b.commit_from_file(model_path)
        })();
        match res {
            Ok(sess) => return Ok((sess, kind.as_str().to_string())),
            Err(e) => last_err = e.to_string(),
        }
    }
    bail!("无法创建 ONNX Runtime 推理会话（{last_err}）")
}

fn rgb_to_nchw_01(rgb: &RgbImage) -> Array4<f32> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let plane = w * h;
    let mut buf = vec![0f32; 3 * plane];
    let (r_p, rest) = buf.split_at_mut(plane);
    let (g_p, b_p) = rest.split_at_mut(plane);
    let scale = 1.0f32 / 255.0f32;
    for (i, px) in rgb.as_raw().chunks_exact(3).enumerate() {
        r_p[i] = px[0] as f32 * scale;
        g_p[i] = px[1] as f32 * scale;
        b_p[i] = px[2] as f32 * scale;
    }
    Array4::from_shape_vec((1, 3, h, w), buf).unwrap()
}

fn nchw_01_to_rgb(out: &[f32], w: usize, h: usize) -> RgbImage {
    let plane = w * h;
    let r_p = &out[0..plane];
    let g_p = &out[plane..2 * plane];
    let b_p = &out[2 * plane..3 * plane];
    let mut buf = vec![0u8; plane * 3];
    for i in 0..plane {
        let o = i * 3;
        buf[o] = (r_p[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        buf[o + 1] = (g_p[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        buf[o + 2] = (b_p[i].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    RgbImage::from_raw(w as u32, h as u32, buf).unwrap()
}

fn fill_text_batch_output(out: &[f32], n: usize, w: usize, h: usize, dst: &mut [Vec<u8>]) {
    let plane = w * h;
    for bi in 0..n {
        let base = bi * 3 * plane;
        let r_p = &out[base..base + plane];
        let g_p = &out[base + plane..base + 2 * plane];
        let b_p = &out[base + 2 * plane..base + 3 * plane];
        let buf = &mut dst[bi];
        for i in 0..plane {
            let o = i * 3;
            buf[o] = ((r_p[i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            buf[o + 1] = ((g_p[i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            buf[o + 2] = ((b_p[i] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
}

fn resize_rgb(src: &RgbImage, dw: u32, dh: u32, filter: FilterType) -> Result<RgbImage> {
    if src.width() == dw && src.height() == dh {
        return Ok(src.clone());
    }
    let src_im = FirImageRef::new(src.width(), src.height(), src.as_raw(), PixelType::U8x3)
        .map_err(|e| anyhow::anyhow!("resize_rgb src err: {e}"))?;
    let mut dst_im = FirImage::new(dw, dh, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(
            &src_im,
            &mut dst_im,
            &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter)),
        )
        .map_err(|e| anyhow::anyhow!("resize_rgb err: {e}"))?;
    Ok(RgbImage::from_raw(dw, dh, dst_im.into_vec()).unwrap())
}

fn rgb_to_luma(rgb: &RgbImage) -> GrayImage {
    let w = rgb.width();
    let h = rgb.height();
    let mut out = vec![0u8; (w as usize) * (h as usize)];
    for (i, px) in rgb.as_raw().chunks_exact(3).enumerate() {
        out[i] = ((px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114 + 500) / 1000) as u8;
    }
    GrayImage::from_raw(w, h, out).unwrap()
}
