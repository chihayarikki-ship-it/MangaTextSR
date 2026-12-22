//! 单页即时试跑与 1:1 滑块对比预览视图（支持原图 vs 增强 / 无损 PNG vs WebP Q90 / 文字框叠加）。

use crate::book;
use crate::cbz;
use crate::config::OutputProfile;
use crate::enhance::{Enhancer, RegionOverlay};
use anyhow::Result;
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureFilter,
    TextureHandle, TextureOptions, Vec2,
};
use image::{DynamicImage, imageops};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_GPU_TEX_SIDE: u32 = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewCompareMode {
    SourceVsLossless,
    LosslessVsQ90,
}

pub struct PreviewPayload {
    pub source: PathBuf,
    pub title: String,
    pub page_1based: usize,
    pub total_pages: usize,
    pub orig_w: u32,
    pub orig_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub tex_w: u32,
    pub tex_h: u32,
    pub orig_rgba: Vec<u8>,
    pub lossless_rgba: Vec<u8>,
    pub q90_rgba: Vec<u8>,
    pub png_bytes: usize,
    pub q90_bytes: usize,
    pub overlays: Vec<RegionOverlay>,
    pub inverted_count: usize,
    pub elapsed_s: f64,
    pub device_label: String,
}

/// 在后台引擎线程上试跑单页增强，同时计算原图 4× 最近邻、增强无损与 WebP Q90 对比数据（不写磁盘）
pub fn compute_page_preview(
    source: &Path,
    page_1based: usize,
    enhancer: &mut Enhancer,
) -> Result<PreviewPayload> {
    let t0 = Instant::now();
    let b = book::open_book(source, true, enhancer.cfg.text_enable)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let total_pages = b.pages().len();
    if total_pages == 0 {
        anyhow::bail!("源书没有任何页面");
    }
    let idx = page_1based.clamp(1, total_pages) - 1;
    let raw = b
        .page_bytes(&b.pages()[idx])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let src_img = book::decode_image_safe(&raw, true, enhancer.cfg.text_enable)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (orig_w, orig_h) = (src_img.width(), src_img.height());

    let res = enhancer.enhance(&src_img, None)?;
    let (out_w, out_h) = (res.image.width(), res.image.height());

    // 真实编码一页无损 PNG 与 WebP Q90，用于精确展示体积差与 Q90 真实画质
    let png_enc = cbz::encode_page(&res.image, OutputProfile::TabletBalanced, None, None)?;
    let q90_enc = cbz::encode_page(&res.image, OutputProfile::TabletQ90, None, None)?;
    let q90_img = image::load_from_memory(&q90_enc.bytes).unwrap_or_else(|_| res.image.clone());

    // 保护超大跨页不超过 OpenGL 纹理边长上限（常规 4044×5792 保持 1:1 零缩放）
    let max_side = out_w.max(out_h);
    let (tex_w, tex_h) = if max_side <= MAX_GPU_TEX_SIDE {
        (out_w, out_h)
    } else {
        let ratio = MAX_GPU_TEX_SIDE as f32 / max_side as f32;
        (
            ((out_w as f32 * ratio).round() as u32).max(1),
            ((out_h as f32 * ratio).round() as u32).max(1),
        )
    };

    let orig_rgba = to_rgba_resized(&src_img, tex_w, tex_h, imageops::FilterType::Nearest);
    let lossless_rgba = to_rgba_resized(&res.image, tex_w, tex_h, imageops::FilterType::Triangle);
    let q90_rgba = to_rgba_resized(&q90_img, tex_w, tex_h, imageops::FilterType::Triangle);

    Ok(PreviewPayload {
        source: source.to_path_buf(),
        title: b.info().title.clone(),
        page_1based: idx + 1,
        total_pages,
        orig_w,
        orig_h,
        out_w,
        out_h,
        tex_w,
        tex_h,
        orig_rgba,
        lossless_rgba,
        q90_rgba,
        png_bytes: png_enc.bytes.len(),
        q90_bytes: q90_enc.bytes.len(),
        overlays: res.region_overlays,
        inverted_count: res.inverted_regions,
        elapsed_s: t0.elapsed().as_secs_f64(),
        device_label: res.device_label,
    })
}

fn to_rgba_resized(
    img: &DynamicImage,
    tw: u32,
    th: u32,
    filter: imageops::FilterType,
) -> Vec<u8> {
    let rgba = img.to_rgba8();
    if rgba.width() == tw && rgba.height() == th {
        rgba.into_raw()
    } else {
        imageops::resize(&rgba, tw, th, filter).into_raw()
    }
}

pub struct PreviewState {
    pub open: bool,
    pub source: PathBuf,
    pub title: String,
    pub total_pages: usize,
    pub page_input: usize,
    pub loading: bool,
    pub error: Option<String>,

    pub compare_mode: PreviewCompareMode,
    pub show_boxes: bool,
    pub split: f32,
    /// `None` = 适配窗口；`Some(scale)` = 按实际输出像素倍率（1.0 = 1:1）
    pub zoom: Option<f32>,
    pub pan: Vec2,
    dragging_split: bool,

    // 已加载到 GPU 纹理的数据与元信息
    pub loaded_page: Option<usize>,
    pub orig_dims: (u32, u32),
    pub out_dims: (u32, u32),
    pub tex_dims: (u32, u32),
    pub png_bytes: usize,
    pub q90_bytes: usize,
    pub overlays: Vec<RegionOverlay>,
    pub inverted_count: usize,
    pub elapsed_s: f64,
    pub device_label: String,

    tex_orig: Option<TextureHandle>,
    tex_lossless: Option<TextureHandle>,
    tex_q90: Option<TextureHandle>,
}

impl Default for PreviewState {
    fn default() -> Self {
        Self {
            open: false,
            source: PathBuf::new(),
            title: String::new(),
            total_pages: 0,
            page_input: 1,
            loading: false,
            error: None,
            compare_mode: PreviewCompareMode::SourceVsLossless,
            show_boxes: false,
            split: 0.5,
            zoom: None,
            pan: Vec2::ZERO,
            dragging_split: false,
            loaded_page: None,
            orig_dims: (0, 0),
            out_dims: (0, 0),
            tex_dims: (0, 0),
            png_bytes: 0,
            q90_bytes: 0,
            overlays: Vec::new(),
            inverted_count: 0,
            elapsed_s: 0.0,
            device_label: String::new(),
            tex_orig: None,
            tex_lossless: None,
            tex_q90: None,
        }
    }
}

impl PreviewState {
    pub fn open_for(&mut self, source: PathBuf, title: String, total_pages: usize) -> usize {
        let same_book = self.source == source;
        self.open = true;
        self.source = source;
        self.title = title;
        self.total_pages = total_pages.max(1);
        if !same_book {
            // 默认跳到第 2 页（避开纯封面，更快看到典型漫画对白与网点）
            self.page_input = 2.min(self.total_pages);
            self.clear_textures();
            self.zoom = None;
            self.pan = Vec2::ZERO;
            self.split = 0.5;
        }
        self.error = None;
        self.page_input
    }

    pub fn clear_textures(&mut self) {
        self.loaded_page = None;
        self.tex_orig = None;
        self.tex_lossless = None;
        self.tex_q90 = None;
        self.overlays.clear();
    }

    pub fn apply_payload(&mut self, ctx: &egui::Context, p: PreviewPayload) {
        let opts = TextureOptions {
            magnification: TextureFilter::Nearest,
            minification: TextureFilter::Linear,
            ..Default::default()
        };
        let sz = [p.tex_w as usize, p.tex_h as usize];
        self.tex_orig = Some(ctx.load_texture(
            "preview_orig",
            ColorImage::from_rgba_unmultiplied(sz, &p.orig_rgba),
            opts,
        ));
        self.tex_lossless = Some(ctx.load_texture(
            "preview_lossless",
            ColorImage::from_rgba_unmultiplied(sz, &p.lossless_rgba),
            opts,
        ));
        self.tex_q90 = Some(ctx.load_texture(
            "preview_q90",
            ColorImage::from_rgba_unmultiplied(sz, &p.q90_rgba),
            opts,
        ));
        self.loaded_page = Some(p.page_1based);
        self.page_input = p.page_1based;
        self.total_pages = p.total_pages;
        self.orig_dims = (p.orig_w, p.orig_h);
        self.out_dims = (p.out_w, p.out_h);
        self.tex_dims = (p.tex_w, p.tex_h);
        self.png_bytes = p.png_bytes;
        self.q90_bytes = p.q90_bytes;
        self.overlays = p.overlays;
        self.inverted_count = p.inverted_count;
        self.elapsed_s = p.elapsed_s;
        self.device_label = p.device_label;
        self.loading = false;
        self.error = None;
    }

    /// 渲染预览浮窗，如果用户请求切换/重新计算某页，返回 `Some((source, page_1based))`
    pub fn show(&mut self, ctx: &egui::Context, batch_running: bool) -> Option<(PathBuf, usize)> {
        if !self.open {
            return None;
        }
        let mut request: Option<(PathBuf, usize)> = None;
        let mut is_open = self.open;

        egui::Window::new(format!("单页 1:1 对比预览 — {}", self.title))
            .open(&mut is_open)
            .resizable(true)
            .collapsible(false)
            .default_size([1060.0, 740.0])
            .min_size([720.0, 480.0])
            .show(ctx, |ui| {
                // 顶部控制条第 1 行：切页与对比模式
                ui.horizontal_wrapped(|ui| {
                    let can_req = !self.loading && !batch_running;
                    if ui
                        .add_enabled(can_req && self.page_input > 1, egui::Button::new("◀ 上一页"))
                        .clicked()
                    {
                        self.page_input -= 1;
                        request = Some((self.source.clone(), self.page_input));
                    }
                    ui.add(
                        egui::DragValue::new(&mut self.page_input)
                            .range(1..=self.total_pages.max(1))
                            .prefix("第 ")
                            .suffix(format!(" / {} 页", self.total_pages)),
                    );
                    if ui
                        .add_enabled(
                            can_req && self.page_input < self.total_pages,
                            egui::Button::new("下一页 ▶"),
                        )
                        .clicked()
                    {
                        self.page_input += 1;
                        request = Some((self.source.clone(), self.page_input));
                    }
                    if ui
                        .add_enabled(can_req, egui::Button::new("生成本页预览"))
                        .clicked()
                    {
                        request = Some((self.source.clone(), self.page_input));
                    }

                    ui.separator();
                    ui.selectable_value(
                        &mut self.compare_mode,
                        PreviewCompareMode::SourceVsLossless,
                        "原图 vs 4× 增强",
                    );
                    ui.selectable_value(
                        &mut self.compare_mode,
                        PreviewCompareMode::LosslessVsQ90,
                        "无损 PNG vs WebP Q90",
                    );

                    ui.separator();
                    let box_label = if self.loaded_page.is_some() {
                        format!(
                            "叠加文字检测框 ({} 处{})",
                            self.overlays.len(),
                            if self.inverted_count > 0 {
                                format!(" / 反色 {}", self.inverted_count)
                            } else {
                                String::new()
                            }
                        )
                    } else {
                        "叠加文字检测框".into()
                    };
                    ui.checkbox(&mut self.show_boxes, box_label);
                });

                ui.add_space(4.0);
                // 顶部控制条第 2 行：缩放快捷按钮与本页实测指标
                ui.horizontal_wrapped(|ui| {
                    if ui.selectable_label(self.zoom.is_none(), "适配窗口").clicked() {
                        self.zoom = None;
                        self.pan = Vec2::ZERO;
                    }
                    for (label, z) in [("1:1 (100%)", 1.0f32), ("200%", 2.0), ("400%", 4.0)] {
                        let active = self.zoom.map(|v| (v - z).abs() < 0.05).unwrap_or(false);
                        if ui.selectable_label(active, label).clicked() {
                            self.zoom = Some(z);
                        }
                    }
                    ui.label(
                        RichText::new("（滚轮缩放 · 拖拽画面平移 · 拖动中间滑块对比）")
                            .size(11.5)
                            .color(Color32::from_rgb(100, 116, 139)),
                    );

                    if self.loaded_page.is_some() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let png_mb = self.png_bytes as f64 / (1024.0 * 1024.0);
                            let q90_mb = self.q90_bytes as f64 / (1024.0 * 1024.0);
                            let save_pct = if self.png_bytes > 0 {
                                (1.0 - self.q90_bytes as f64 / self.png_bytes as f64) * 100.0
                            } else {
                                0.0
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{}×{} → {}×{} | PNG {:.2} MB vs Q90 {:.2} MB (省 {:.0}%) | {:.2}s ({})",
                                    self.orig_dims.0,
                                    self.orig_dims.1,
                                    self.out_dims.0,
                                    self.out_dims.1,
                                    png_mb,
                                    q90_mb,
                                    save_pct,
                                    self.elapsed_s,
                                    self.device_label
                                ))
                                .size(11.5)
                                .color(Color32::from_rgb(30, 64, 175)),
                            );
                        });
                    }
                });

                ui.separator();

                // 画布主体
                let avail = ui.available_size();
                let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(20, 24, 31));

                if self.loading {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("正在使用 GPU 即时增强第 {} 页，请稍候…", self.page_input),
                        egui::FontId::proportional(16.0),
                        Color32::from_rgb(226, 232, 240),
                    );
                    return;
                }
                if let Some(err) = &self.error {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("预览失败：{err}"),
                        egui::FontId::proportional(14.0),
                        Color32::from_rgb(248, 113, 113),
                    );
                    return;
                }

                let (left_tex, right_tex, left_label, right_label) = match self.compare_mode {
                    PreviewCompareMode::SourceVsLossless => (
                        self.tex_orig.as_ref(),
                        self.tex_lossless.as_ref(),
                        "原图 4×（最近邻）".to_string(),
                        format!(
                            "4× 增强无损 PNG（{:.2} MB）",
                            self.png_bytes as f64 / (1024.0 * 1024.0)
                        ),
                    ),
                    PreviewCompareMode::LosslessVsQ90 => (
                        self.tex_lossless.as_ref(),
                        self.tex_q90.as_ref(),
                        format!(
                            "4× 增强无损 PNG（{:.2} MB）",
                            self.png_bytes as f64 / (1024.0 * 1024.0)
                        ),
                        format!(
                            "4× WebP Q90（{:.2} MB）",
                            self.q90_bytes as f64 / (1024.0 * 1024.0)
                        ),
                    ),
                };

                let (Some(lt), Some(rt)) = (left_tex, right_tex) else {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "点击上方「生成本页预览」即可即时对比增强前后画质",
                        egui::FontId::proportional(15.0),
                        Color32::from_rgb(148, 163, 184),
                    );
                    return;
                };

                let img_w = self.tex_dims.0.max(1) as f32;
                let img_h = self.tex_dims.1.max(1) as f32;
                let fit_scale = (rect.width() / img_w).min(rect.height() / img_h);
                let mut cur_scale = self.zoom.unwrap_or(fit_scale);

                // 双击恢复适配窗口
                if resp.double_clicked() {
                    self.zoom = None;
                    self.pan = Vec2::ZERO;
                    cur_scale = fit_scale;
                }

                // 鼠标滚轮以光标位置为中心缩放
                if resp.hovered() {
                    let scroll = ctx.input(|i| i.raw_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let factor = (1.0 + scroll * 0.0018).clamp(0.75, 1.35);
                        let new_scale = (cur_scale * factor).clamp(fit_scale * 0.5, 6.0);
                        if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                            let rel = pointer - rect.center() - self.pan;
                            let ratio = new_scale / cur_scale;
                            self.pan += rel * (1.0 - ratio);
                        }
                        self.zoom = Some(new_scale);
                        cur_scale = new_scale;
                    }
                }

                // 分割线位置与拖拽判定
                let split_x = rect.left() + rect.width() * self.split;
                if resp.drag_started() {
                    if let Some(p) = resp.interact_pointer_pos() {
                        self.dragging_split = (p.x - split_x).abs() <= 16.0;
                    }
                }
                if resp.dragged() {
                    if self.dragging_split {
                        if let Some(p) = resp.interact_pointer_pos() {
                            self.split = ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.02, 0.98);
                        }
                    } else {
                        self.pan += resp.drag_delta();
                    }
                }
                if resp.drag_stopped() {
                    self.dragging_split = false;
                }
                if resp.hovered() {
                    if let Some(p) = ctx.input(|i| i.pointer.hover_pos()) {
                        if (p.x - split_x).abs() <= 16.0 || self.dragging_split {
                            ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        } else {
                            ctx.set_cursor_icon(egui::CursorIcon::Grab);
                        }
                    }
                }

                let draw_size = Vec2::new(img_w * cur_scale, img_h * cur_scale);
                let img_rect = Rect::from_center_size(rect.center() + self.pan, draw_size);
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

                let split_x = rect.left() + rect.width() * self.split;
                let left_clip = Rect::from_min_max(rect.min, Pos2::new(split_x, rect.max.y));
                let right_clip = Rect::from_min_max(Pos2::new(split_x, rect.min.y), rect.max);

                painter.with_clip_rect(left_clip).image(lt.id(), img_rect, uv, Color32::WHITE);
                painter.with_clip_rect(right_clip).image(rt.id(), img_rect, uv, Color32::WHITE);

                // 可选叠加文字检测框（绿框=白底黑字，橙红框=黑底白字）
                if self.show_boxes && self.orig_dims.0 > 0 && self.orig_dims.1 > 0 {
                    let sx = draw_size.x / self.orig_dims.0 as f32;
                    let sy = draw_size.y / self.orig_dims.1 as f32;
                    for ov in &self.overlays {
                        let b = ov.bbox;
                        let r = Rect::from_min_max(
                            Pos2::new(img_rect.left() + b[0] as f32 * sx, img_rect.top() + b[1] as f32 * sy),
                            Pos2::new(img_rect.left() + b[2] as f32 * sx, img_rect.top() + b[3] as f32 * sy),
                        );
                        let color = if ov.inverted {
                            Color32::from_rgb(249, 115, 22)
                        } else {
                            Color32::from_rgb(34, 197, 94)
                        };
                        painter.rect_stroke(r, CornerRadius::ZERO, Stroke::new(1.5_f32, color), egui::StrokeKind::Outside);
                    }
                }

                // 中间分割线与圆形滑块手柄
                painter.line_segment(
                    [Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())],
                    Stroke::new(2.0_f32, Color32::WHITE),
                );
                let handle_center = Pos2::new(split_x, rect.center().y);
                painter.circle_filled(handle_center, 15.0, Color32::from_rgb(37, 99, 235));
                painter.circle_stroke(handle_center, 15.0, Stroke::new(2.0_f32, Color32::WHITE));
                painter.text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "◀▶",
                    egui::FontId::proportional(11.0),
                    Color32::WHITE,
                );

                // 左右角半透明模式徽章
                draw_badge(&painter, Pos2::new(rect.left() + 10.0, rect.top() + 10.0), &left_label, false);
                draw_badge(&painter, Pos2::new(rect.right() - 10.0, rect.top() + 10.0), &right_label, true);
            });

        self.open = is_open;
        if !self.open {
            // 关闭窗口时立即释放大纹理节省内存
            self.clear_textures();
        }
        request
    }
}

fn draw_badge(painter: &egui::Painter, anchor: Pos2, text: &str, align_right: bool) {
    let font = egui::FontId::proportional(12.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, Color32::WHITE);
    let pad = Vec2::new(8.0, 4.0);
    let size = galley.size() + pad * 2.0;
    let min = if align_right {
        Pos2::new(anchor.x - size.x, anchor.y)
    } else {
        anchor
    };
    let bg = Rect::from_min_size(min, size);
    painter.rect_filled(bg, CornerRadius::same(5), Color32::from_rgba_unmultiplied(15, 23, 42, 200));
    painter.galley(min + pad, galley, Color32::WHITE);
}
