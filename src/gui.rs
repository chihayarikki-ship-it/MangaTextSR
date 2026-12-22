//! 纯 Rust `egui` / `eframe` 原生桌面图形界面（含常驻 GPU 引擎与单页 1:1 滑块对比预览）。

use crate::book;
use crate::cache::{self, CacheMode, PruneReport};
use crate::config::{self, DeviceKind, EnhanceConfig, OutputProfile};
use crate::enhance::Enhancer;
use crate::pipeline::{self, JobEvent, JobOptions};
use crate::preview::{self, PreviewPayload, PreviewState};
use crate::queue::{self, BookQueue, QueueItemStatus};
use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, RichText, Stroke, Vec2,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

enum ScanMsg {
    Scanned {
        source: PathBuf,
        title: String,
        format: String,
        pages: usize,
    },
    Skipped {
        source: PathBuf,
        reason: String,
    },
    Done {
        total_scanned: usize,
    },
}

enum EngineCmd {
    RunBatch {
        pending: Vec<(u64, PathBuf)>,
        device: DeviceKind,
        opts: JobOptions,
        cancel: Arc<AtomicBool>,
    },
    PreviewPage {
        source: PathBuf,
        page_1based: usize,
        device: DeviceKind,
    },
}

enum WorkerMsg {
    Event(JobEvent),
    BatchFinished {
        done: usize,
        failed: usize,
        cancelled: bool,
    },
    PreviewReady(Box<PreviewPayload>),
    PreviewError(String),
    InitError(String),
}

pub struct MangaGuiApp {
    queue: BookQueue,
    profile: OutputProfile,
    device: DeviceKind,
    output_dir: Option<PathBuf>,
    force_overwrite: bool,
    rebuild_cache: bool,

    running: bool,
    scanning: bool,
    cancel_flag: Arc<AtomicBool>,
    engine_tx: Sender<EngineCmd>,
    worker_rx: Receiver<WorkerMsg>,
    scan_rx: Option<Receiver<ScanMsg>>,

    current_title: String,
    current_page: usize,
    current_total: usize,
    current_eta_s: f64,
    current_regions: usize,
    current_inverted: usize,
    verifying: bool,
    status_line: String,
    last_output_dir: Option<PathBuf>,

    show_logs: bool,
    logs: Vec<String>,

    // 单页 1:1 滑块对比预览状态
    preview: PreviewState,

    // 二次确认弹窗状态
    pending_overwrite_confirm: Option<Vec<PathBuf>>,
    pending_prune_confirm: Option<PruneReport>,
}

fn spawn_resident_engine(ctx: egui::Context) -> (Sender<EngineCmd>, Receiver<WorkerMsg>) {
    let (cmd_tx, cmd_rx): (Sender<EngineCmd>, Receiver<EngineCmd>) = unbounded();
    let (msg_tx, msg_rx): (Sender<WorkerMsg>, Receiver<WorkerMsg>) = unbounded();

    thread::spawn(move || {
        // 懒加载常驻 Enhancer：预览与批量任务共享，设备切换时自动重建
        let mut cached: Option<(DeviceKind, Enhancer)> = None;

        let ensure_engine = |cached: &mut Option<(DeviceKind, Enhancer)>,
                             want: DeviceKind,
                             tx: &Sender<WorkerMsg>,
                             ctx: &egui::Context|
         -> Result<(), String> {
            let need_new = match cached {
                Some((dev, _)) if *dev == want => false,
                _ => true,
            };
            if need_new {
                *cached = None;
                let mut cfg = EnhanceConfig::default();
                cfg.device = want;
                match Enhancer::new(cfg) {
                    Ok(e) => {
                        let _ = tx.send(WorkerMsg::Event(JobEvent::Log(format!(
                            "ONNX Runtime 推理引擎已就绪（后端={}，FP16 加速）",
                            e.device_label
                        ))));
                        ctx.request_repaint();
                        *cached = Some((want, e));
                        Ok(())
                    }
                    Err(e) => Err(e.to_string()),
                }
            } else {
                Ok(())
            }
        };

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                EngineCmd::PreviewPage {
                    source,
                    page_1based,
                    device,
                } => {
                    if let Err(err) = ensure_engine(&mut cached, device, &msg_tx, &ctx) {
                        let _ = msg_tx.send(WorkerMsg::PreviewError(err));
                        ctx.request_repaint();
                        continue;
                    }
                    let (_, enh) = cached.as_mut().unwrap();
                    match preview::compute_page_preview(&source, page_1based, enh) {
                        Ok(payload) => {
                            let _ = msg_tx.send(WorkerMsg::PreviewReady(Box::new(payload)));
                        }
                        Err(e) => {
                            let _ = msg_tx.send(WorkerMsg::PreviewError(e.to_string()));
                        }
                    }
                    ctx.request_repaint();
                }
                EngineCmd::RunBatch {
                    pending,
                    device,
                    opts,
                    cancel,
                } => {
                    if let Err(err) = ensure_engine(&mut cached, device, &msg_tx, &ctx) {
                        let _ = msg_tx.send(WorkerMsg::InitError(err));
                        ctx.request_repaint();
                        continue;
                    }
                    let (_, enh) = cached.as_mut().unwrap();
                    let mut done = 0usize;
                    let mut failed = 0usize;
                    let mut cancelled = false;

                    for (item_id, source) in pending {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        let tx_ev = msg_tx.clone();
                        let ctx_ev = ctx.clone();
                        let mut emit = move |ev: JobEvent| {
                            let _ = tx_ev.send(WorkerMsg::Event(ev));
                            ctx_ev.request_repaint();
                        };
                        match pipeline::run_book(&source, enh, &opts, &cancel, item_id, &mut emit) {
                            Ok(_) => done += 1,
                            Err(e) => {
                                if cancel.load(Ordering::Relaxed) {
                                    cancelled = true;
                                    break;
                                }
                                failed += 1;
                                let _ = msg_tx.send(WorkerMsg::Event(JobEvent::BookFailed {
                                    item_id,
                                    source,
                                    error: e.to_string(),
                                }));
                                ctx.request_repaint();
                            }
                        }
                    }
                    let _ = msg_tx.send(WorkerMsg::BatchFinished {
                        done,
                        failed,
                        cancelled,
                    });
                    ctx.request_repaint();
                }
            }
        }
    });

    (cmd_tx, msg_rx)
}

impl MangaGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_paths: Vec<PathBuf>) -> Self {
        install_chinese_fonts(&cc.egui_ctx);
        apply_clean_style(&cc.egui_ctx);
        let (engine_tx, worker_rx) = spawn_resident_engine(cc.egui_ctx.clone());

        let mut app = Self {
            queue: BookQueue::new(),
            profile: OutputProfile::TabletBalanced,
            device: DeviceKind::Auto,
            output_dir: None,
            force_overwrite: false,
            rebuild_cache: false,
            running: false,
            scanning: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            engine_tx,
            worker_rx,
            scan_rx: None,
            current_title: String::new(),
            current_page: 0,
            current_total: 0,
            current_eta_s: 0.0,
            current_regions: 0,
            current_inverted: 0,
            verifying: false,
            status_line:
                "拖入漫画文件（KFX / EPUB / MOBI / AZW3 / CBZ / ZIP）或散图文件夹即可开始".into(),
            last_output_dir: None,
            show_logs: false,
            logs: Vec::new(),
            preview: PreviewState::default(),
            pending_overwrite_confirm: None,
            pending_prune_confirm: None,
        };
        app.push_log(format!(
            "{} v{} 就绪（零 Python · FP16 轻量化 · 支持单页 1:1 滑块对比预览）",
            config::APP_NAME,
            config::APP_VERSION
        ));
        if !initial_paths.is_empty() {
            app.enqueue_paths(&cc.egui_ctx, initial_paths);
        }
        app
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        if self.logs.len() >= 1000 {
            self.logs.drain(0..200);
        }
        self.logs.push(s);
    }

    fn request_preview(&mut self, source: PathBuf, page_1based: usize) {
        if self.running || self.preview.loading {
            return;
        }
        self.preview.loading = true;
        self.preview.error = None;
        self.preview.page_input = page_1based;
        let _ = self.engine_tx.send(EngineCmd::PreviewPage {
            source,
            page_1based,
            device: self.device,
        });
    }

    fn enqueue_paths(&mut self, ctx: &egui::Context, raw_paths: Vec<PathBuf>) {
        let (expanded, skipped_out, skipped_unsup) = queue::expand_input_paths(&raw_paths);
        if skipped_out > 0 {
            self.push_log(format!("已自动跳过 {skipped_out} 个本工具已生成的输出文件"));
        }
        if skipped_unsup > 0 {
            self.push_log(format!("已跳过 {skipped_unsup} 个不支持的文件格式"));
        }
        let mut to_scan = Vec::new();
        let mut dup = 0usize;
        for p in expanded {
            if self.queue.contains(&p) {
                dup += 1;
            } else {
                to_scan.push(p);
            }
        }
        if dup > 0 {
            self.push_log(format!("已跳过 {dup} 个已在队列中的重复项"));
        }
        if to_scan.is_empty() {
            return;
        }

        let total_scanned = to_scan.len();
        self.scanning = true;
        self.status_line = format!("正在检查 {total_scanned} 项源书是否为可增强漫画…");
        let (tx, rx): (Sender<ScanMsg>, Receiver<ScanMsg>) = unbounded();
        self.scan_rx = Some(rx);
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            for path in to_scan {
                match book::open_book(&path, true, true) {
                    Ok(b) => {
                        let info = b.info();
                        let fmt_badge = if info.format == "dir" {
                            "散图".to_string()
                        } else {
                            info.format.to_ascii_uppercase()
                        };
                        let _ = tx.send(ScanMsg::Scanned {
                            source: path,
                            title: info.title.clone(),
                            format: fmt_badge,
                            pages: info.pages,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(ScanMsg::Skipped {
                            source: path,
                            reason: e.to_string(),
                        });
                    }
                }
                ctx_clone.request_repaint();
            }
            let _ = tx.send(ScanMsg::Done { total_scanned });
            ctx_clone.request_repaint();
        });
    }

    fn try_start_batch(&mut self, confirmed_overwrite: bool) {
        if self.running || self.preview.loading {
            return;
        }
        let pending = self.queue.pending_sources();
        if pending.is_empty() {
            self.status_line = "没有待处理的漫画，请先拖入或选择文件/文件夹".into();
            return;
        }

        if !self.force_overwrite && !confirmed_overwrite {
            let opts_probe = JobOptions {
                output_dir: self.output_dir.clone(),
                profile: self.profile,
                ..Default::default()
            };
            let existing: Vec<PathBuf> = pending
                .iter()
                .map(|(_, src)| pipeline::resolve_output_path(src, &opts_probe))
                .filter(|p| p.exists())
                .collect();
            if !existing.is_empty() {
                self.pending_overwrite_confirm = Some(existing);
                return;
            }
        }

        self.running = true;
        self.verifying = false;
        self.current_page = 0;
        self.current_total = 0;
        self.current_eta_s = 0.0;
        self.current_regions = 0;
        self.current_inverted = 0;
        self.cancel_flag = Arc::new(AtomicBool::new(false));

        let opts = JobOptions {
            output_dir: self.output_dir.clone(),
            output_path: None,
            profile: self.profile,
            cache_mode: if self.rebuild_cache {
                CacheMode::Rebuild
            } else {
                CacheMode::Normal
            },
            force_overwrite: self.force_overwrite || confirmed_overwrite,
            cache_root: None,
        };

        self.status_line = "正在准备显卡推理引擎…".into();
        self.push_log(format!(
            "启动批量任务：{} 本书 | 档位={} | 设备={}",
            pending.len(),
            self.profile.as_str(),
            self.device.as_str()
        ));

        let _ = self.engine_tx.send(EngineCmd::RunBatch {
            pending,
            device: self.device,
            opts,
            cancel: Arc::clone(&self.cancel_flag),
        });
    }

    fn poll_background(&mut self, ctx: &egui::Context) {
        let mut scan_done = false;
        let scan_msgs: Vec<ScanMsg> = self
            .scan_rx
            .as_ref()
            .map(|rx| rx.try_iter().collect())
            .unwrap_or_default();
        for msg in scan_msgs {
            match msg {
                ScanMsg::Scanned {
                    source,
                    title,
                    format,
                    pages,
                } => {
                    if self
                        .queue
                        .add_verified(source.clone(), title.clone(), format.clone(), pages)
                        .is_some()
                    {
                        self.push_log(format!("已加入：《{title}》[{format}, {pages} 页]"));
                    }
                }
                ScanMsg::Skipped { source, reason } => {
                    let name = source.file_name().and_then(|s| s.to_str()).unwrap_or("?");
                    self.push_log(format!("已跳过 {name}：{reason}"));
                }
                ScanMsg::Done { total_scanned } => {
                    scan_done = true;
                    let (p, _, _, _) = self.queue.counts();
                    self.status_line =
                        format!("检查完成（共检查 {total_scanned} 项，当前待处理 {p} 本）");
                }
            }
        }
        if scan_done {
            self.scanning = false;
            self.scan_rx = None;
        }

        let worker_msgs: Vec<WorkerMsg> = self.worker_rx.try_iter().collect();
        for msg in worker_msgs {
            match msg {
                WorkerMsg::InitError(err) => {
                    self.running = false;
                    self.status_line = format!("引擎初始化失败：{err}");
                    self.push_log(format!("❌ 引擎初始化失败：{err}"));
                }
                WorkerMsg::PreviewReady(payload) => {
                    self.push_log(format!(
                        "单页预览就绪：《{}》第 {}/{} 页（{:.2}s，文字 {} 处含反色 {}）",
                        payload.title,
                        payload.page_1based,
                        payload.total_pages,
                        payload.elapsed_s,
                        payload.overlays.len(),
                        payload.inverted_count
                    ));
                    self.preview.apply_payload(ctx, *payload);
                }
                WorkerMsg::PreviewError(err) => {
                    self.preview.loading = false;
                    self.preview.error = Some(err.clone());
                    self.push_log(format!("❌ 预览失败：{err}"));
                }
                WorkerMsg::Event(ev) => match ev {
                    JobEvent::BookStarted {
                        item_id,
                        title,
                        pages,
                        output,
                        ..
                    } => {
                        if let Some(it) = self.queue.items.iter_mut().find(|i| i.id == item_id) {
                            it.status = QueueItemStatus::Running;
                            it.error = None;
                        }
                        self.current_title = title.clone();
                        self.current_page = 0;
                        self.current_total = pages;
                        self.verifying = false;
                        self.last_output_dir = output.parent().map(Path::to_path_buf);
                        self.status_line = format!("正在增强《{title}》（共 {pages} 页）…");
                    }
                    JobEvent::PageProgress {
                        page,
                        total,
                        cached,
                        regions,
                        inverted,
                        eta_s,
                        ..
                    } => {
                        self.current_page = page;
                        self.current_total = total;
                        self.current_eta_s = eta_s;
                        self.current_regions = regions;
                        self.current_inverted = inverted;
                        let tag = if cached { "缓存复用" } else { "GPU 增强" };
                        self.status_line = format!(
                            "《{}》第 {}/{} 页（{} · 文字 {} 处{}）· 预计剩余 {}",
                            self.current_title,
                            page,
                            total,
                            tag,
                            regions,
                            if inverted > 0 {
                                format!("含黑底白字 {inverted}")
                            } else {
                                String::new()
                            },
                            format_eta(eta_s)
                        );
                    }
                    JobEvent::Verifying { total, .. } => {
                        self.verifying = true;
                        self.status_line = format!(
                            "《{}》正在回读校验全部 {total} 页与原书完整性…",
                            self.current_title
                        );
                    }
                    JobEvent::BookFinished { item_id, report } => {
                        self.verifying = false;
                        let out_p = PathBuf::from(&report.output);
                        self.last_output_dir = out_p.parent().map(Path::to_path_buf);
                        if let Some(it) = self.queue.items.iter_mut().find(|i| i.id == item_id) {
                            it.status = QueueItemStatus::Done;
                            it.output = Some(out_p);
                            it.elapsed_s = report.elapsed_seconds;
                            it.regions_total = report.text_regions;
                            it.inverted_total = report.inverted_text_regions;
                            it.cached_pages = report.cached_pages;
                        }
                    }
                    JobEvent::BookCancelled { item_id, .. } => {
                        if let Some(it) = self.queue.items.iter_mut().find(|i| i.id == item_id) {
                            it.status = QueueItemStatus::Cancelled;
                        }
                        self.push_log("任务已安全停止（已完成的单页缓存已保留，下次可断点续跑）");
                    }
                    JobEvent::BookFailed { item_id, error, .. } => {
                        if let Some(it) = self.queue.items.iter_mut().find(|i| i.id == item_id) {
                            it.status = QueueItemStatus::Failed;
                            it.error = Some(error.clone());
                        }
                        self.push_log(format!("❌ 处理失败：{error}"));
                    }
                    JobEvent::Log(line) => self.push_log(line),
                },
                WorkerMsg::BatchFinished {
                    done,
                    failed,
                    cancelled,
                } => {
                    self.running = false;
                    self.verifying = false;
                    self.status_line = if cancelled {
                        format!("已停止：完成 {done} 本，失败 {failed} 本（断点缓存已保留）")
                    } else if failed > 0 {
                        format!("批量结束：成功 {done} 本，失败 {failed} 本（可点击「重试失败项」）")
                    } else {
                        format!("全部完成！共成功增强 {done} 本漫画")
                    };
                }
            }
        }
    }
}

impl eframe::App for MangaGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background(ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() && !self.running {
            self.enqueue_paths(ctx, dropped);
        }
        let hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());

        // 顶部栏
        egui::TopBottomPanel::top("top_header")
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(248, 250, 252))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(format!("{}  v{}", config::APP_NAME, config::APP_VERSION))
                                .size(20.0)
                                .strong()
                                .color(Color32::from_rgb(15, 23, 42)),
                        );
                        ui.label(
                            RichText::new(
                                "漫画画面×文字双通道 4× 超分 · KFX / EPUB / MOBI / AZW3 / CBZ / ZIP / 散图文件夹 → 高清 CBZ",
                            )
                            .size(12.0)
                            .color(Color32::from_rgb(100, 116, 139)),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(!self.running, egui::Button::new("清理旧缓存…"))
                            .clicked()
                        {
                            let recipe = cache::recipe_hash(&EnhanceConfig::default());
                            match cache::prune_obsolete_cache(None, &recipe, true) {
                                Ok(rep) => {
                                    if rep.obsolete_dirs.is_empty() {
                                        self.status_line = "没有可清理的旧版本缓存".into();
                                        self.push_log("旧缓存检查：当前无冗余旧缓存目录");
                                    } else {
                                        self.pending_prune_confirm = Some(rep);
                                    }
                                }
                                Err(e) => self.push_log(format!("扫描旧缓存失败：{e}")),
                            }
                        }
                        if let Some(dir) = &self.last_output_dir {
                            if ui.button("打开输出文件夹").clicked() {
                                open_in_explorer(dir);
                            }
                        }
                    });
                });
            });

        // 底部进度与操作区
        egui::TopBottomPanel::bottom("bottom_controls")
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(248, 250, 252))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(226, 232, 240)))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("画质档位：").strong());
                    egui::ComboBox::from_id_salt("profile_combo")
                        .width(340.0)
                        .selected_text(self.profile.display_label())
                        .show_ui(ui, |ui| {
                            for p in [
                                OutputProfile::TabletBalanced,
                                OutputProfile::TabletQ90,
                                OutputProfile::TabletLossless,
                            ] {
                                ui.selectable_value(&mut self.profile, p, p.display_label());
                            }
                        });

                    ui.add_space(10.0);
                    ui.label(RichText::new("加速设备：").strong());
                    egui::ComboBox::from_id_salt("device_combo")
                        .width(150.0)
                        .selected_text(device_label(self.device))
                        .show_ui(ui, |ui| {
                            for d in [
                                DeviceKind::Auto,
                                DeviceKind::DirectMl,
                                DeviceKind::Cuda,
                                DeviceKind::Cpu,
                            ] {
                                ui.selectable_value(&mut self.device, d, device_label(d));
                            }
                        });
                });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("输出位置：").strong());
                    let out_text = self
                        .output_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "默认（原书同级 CBZ 文件夹）".into());
                    ui.label(RichText::new(out_text).color(Color32::from_rgb(71, 85, 105)));
                    if ui
                        .add_enabled(!self.running, egui::Button::new("更改目录…"))
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.output_dir = Some(dir);
                        }
                    }
                    if self.output_dir.is_some()
                        && ui
                            .add_enabled(!self.running, egui::Button::new("恢复默认"))
                            .clicked()
                    {
                        self.output_dir = None;
                    }
                    ui.add_space(10.0);
                    ui.add_enabled(
                        !self.running,
                        egui::Checkbox::new(&mut self.force_overwrite, "直接覆盖已有输出"),
                    );
                    ui.add_enabled(
                        !self.running,
                        egui::Checkbox::new(&mut self.rebuild_cache, "重算忽略断点缓存"),
                    );
                });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let frac = if self.current_total > 0 {
                        (self.current_page as f32 / self.current_total as f32).clamp(0.0, 1.0)
                    } else if self.running {
                        0.02
                    } else {
                        0.0
                    };
                    let pb = egui::ProgressBar::new(frac)
                        .desired_width((ui.available_width() - 160.0).max(200.0))
                        .show_percentage()
                        .animate(self.running);
                    ui.add(pb);

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.running {
                            let btn = egui::Button::new(
                                RichText::new("停止增强").color(Color32::WHITE).strong(),
                            )
                            .fill(Color32::from_rgb(220, 38, 38))
                            .min_size(Vec2::new(130.0, 32.0));
                            if ui.add(btn).clicked() {
                                self.cancel_flag.store(true, Ordering::Relaxed);
                                self.status_line = "正在安全停止，等待当前页写完…".into();
                            }
                        } else {
                            let (pending, _, _, _) = self.queue.counts();
                            let btn = egui::Button::new(
                                RichText::new(if pending > 0 {
                                    format!("开始增强 ({pending})")
                                } else {
                                    "开始增强".into()
                                })
                                .color(Color32::WHITE)
                                .strong(),
                            )
                            .fill(Color32::from_rgb(37, 99, 235))
                            .min_size(Vec2::new(130.0, 32.0));
                            if ui
                                .add_enabled(
                                    pending > 0 && !self.scanning && !self.preview.loading,
                                    btn,
                                )
                                .clicked()
                            {
                                self.try_start_batch(false);
                            }
                        }
                    });
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&self.status_line)
                            .size(12.5)
                            .color(Color32::from_rgb(51, 65, 85)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let log_label = if self.show_logs {
                            "收起日志 ▾"
                        } else {
                            "查看日志 ▸"
                        };
                        if ui.link(log_label).clicked() {
                            self.show_logs = !self.show_logs;
                        }
                    });
                });

                if self.show_logs {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(15, 23, 42))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .max_height(130.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    for line in &self.logs {
                                        ui.label(
                                            RichText::new(line)
                                                .monospace()
                                                .size(11.5)
                                                .color(Color32::from_rgb(226, 232, 240)),
                                        );
                                    }
                                });
                        });
                }
            });

        // 中央主区域：拖拽区 + 书目队列
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(Color32::WHITE)
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                let border_color = if hovering_files {
                    Color32::from_rgb(37, 99, 235)
                } else {
                    Color32::from_rgb(203, 213, 225)
                };
                let bg_color = if hovering_files {
                    Color32::from_rgb(239, 246, 255)
                } else {
                    Color32::from_rgb(248, 250, 252)
                };
                egui::Frame::NONE
                    .fill(bg_color)
                    .stroke(Stroke::new(
                        if hovering_files { 2.0_f32 } else { 1.0_f32 },
                        border_color,
                    ))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(16, 12))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(if hovering_files {
                                    "松开鼠标即可加入增强队列"
                                } else {
                                    "拖入漫画文件（KFX / EPUB / MOBI / AZW3 / CBZ / ZIP）或散图文件夹 / 书库目录"
                                })
                                .color(if hovering_files {
                                    Color32::from_rgb(29, 78, 216)
                                } else {
                                    Color32::from_rgb(71, 85, 105)
                                }),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add_enabled(!self.running, egui::Button::new("选择文件夹…"))
                                    .clicked()
                                {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        self.enqueue_paths(ctx, vec![dir]);
                                    }
                                }
                                if ui
                                    .add_enabled(!self.running, egui::Button::new("选择文件…"))
                                    .clicked()
                                {
                                    if let Some(files) = rfd::FileDialog::new()
                                        .add_filter(
                                            "漫画电子书 / 归档",
                                            &["kfx", "epub", "mobi", "azw3", "cbz", "zip"],
                                        )
                                        .pick_files()
                                    {
                                        self.enqueue_paths(ctx, files);
                                    }
                                }
                            });
                        });
                    });

                ui.add_space(10.0);

                let (pending, done, failed, cancelled) = self.queue.counts();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "书目列表（共 {} 本 · 待处理 {} · 完成 {} · 失败/取消 {}）",
                            self.queue.items.len(),
                            pending,
                            done,
                            failed + cancelled
                        ))
                        .strong()
                        .color(Color32::from_rgb(30, 41, 59)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.running && !self.queue.items.is_empty(),
                                egui::Button::new("清空列表"),
                            )
                            .clicked()
                        {
                            self.queue.clear_non_running();
                        }
                        if (failed + cancelled) > 0
                            && ui
                                .add_enabled(!self.running, egui::Button::new("重试失败/取消项"))
                                .clicked()
                        {
                            let n = self.queue.reset_failed_and_cancelled();
                            self.push_log(format!("已重置 {n} 本失败/取消书目为待处理"));
                        }
                    });
                });

                ui.add_space(6.0);

                let mut remove_id: Option<u64> = None;
                let mut open_path: Option<PathBuf> = None;
                let mut preview_target: Option<(PathBuf, String, usize)> = None;

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.queue.items.is_empty() {
                            ui.add_space(40.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("还没有加入任何漫画")
                                        .size(16.0)
                                        .color(Color32::from_rgb(148, 163, 184)),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(
                                        "加入后可点「预览对比」即时试跑单页 1:1 滑块看画质与体积，满意再批量开始",
                                    )
                                    .size(12.5)
                                    .color(Color32::from_rgb(148, 163, 184)),
                                );
                            });
                        } else {
                            for item in &self.queue.items {
                                egui::Frame::NONE
                                    .fill(Color32::from_rgb(249, 250, 251))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(226, 232, 240)))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            egui::Frame::NONE
                                                .fill(Color32::from_rgb(224, 231, 255))
                                                .corner_radius(CornerRadius::same(4))
                                                .inner_margin(egui::Margin::symmetric(6, 2))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new(&item.format)
                                                            .size(11.0)
                                                            .strong()
                                                            .color(Color32::from_rgb(55, 48, 163)),
                                                    );
                                                });

                                            ui.vertical(|ui| {
                                                ui.label(
                                                    RichText::new(&item.title)
                                                        .strong()
                                                        .color(Color32::from_rgb(15, 23, 42)),
                                                );
                                                let sub = match item.status {
                                                    QueueItemStatus::Done => format!(
                                                        "{} 页 · 耗时 {:.1}s · 文字 {} 处（黑底白字 {}）· 缓存复用 {} 页",
                                                        item.pages,
                                                        item.elapsed_s,
                                                        item.regions_total,
                                                        item.inverted_total,
                                                        item.cached_pages
                                                    ),
                                                    QueueItemStatus::Failed => item
                                                        .error
                                                        .clone()
                                                        .unwrap_or_else(|| "处理失败".into()),
                                                    _ => format!(
                                                        "{} 页 · {}",
                                                        item.pages,
                                                        item.source.display()
                                                    ),
                                                };
                                                ui.label(
                                                    RichText::new(sub)
                                                        .size(11.5)
                                                        .color(
                                                            if item.status == QueueItemStatus::Failed {
                                                                Color32::from_rgb(185, 28, 28)
                                                            } else {
                                                                Color32::from_rgb(100, 116, 139)
                                                            },
                                                        ),
                                                );
                                            });

                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if item.status != QueueItemStatus::Running
                                                        && ui.button("移除").clicked()
                                                    {
                                                        remove_id = Some(item.id);
                                                    }
                                                    if ui
                                                        .add_enabled(
                                                            !self.running && !self.preview.loading,
                                                            egui::Button::new("预览对比"),
                                                        )
                                                        .clicked()
                                                    {
                                                        preview_target = Some((
                                                            item.source.clone(),
                                                            item.title.clone(),
                                                            item.pages,
                                                        ));
                                                    }
                                                    if let Some(ref out) = item.output {
                                                        if ui.button("定位文件").clicked() {
                                                            open_path = Some(out.clone());
                                                        }
                                                    }
                                                    let (bg, fg) = status_colors(item.status);
                                                    egui::Frame::NONE
                                                        .fill(bg)
                                                        .corner_radius(CornerRadius::same(4))
                                                        .inner_margin(egui::Margin::symmetric(8, 2))
                                                        .show(ui, |ui| {
                                                            ui.label(
                                                                RichText::new(item.status.label())
                                                                    .size(11.5)
                                                                    .strong()
                                                                    .color(fg),
                                                            );
                                                        });
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(6.0);
                            }
                        }
                    });

                if let Some(id) = remove_id {
                    self.queue.remove_by_id(id);
                }
                if let Some(p) = open_path {
                    reveal_file_in_explorer(&p);
                }
                if let Some((src, title, pages)) = preview_target {
                    let target_page = self.preview.open_for(src.clone(), title, pages);
                    if self.preview.loaded_page != Some(target_page) {
                        self.request_preview(src, target_page);
                    }
                }
            });

        // 单页 1:1 滑块对比预览浮窗
        if let Some((src, page_no)) = self.preview.show(ctx, self.running) {
            self.request_preview(src, page_no);
        }

        // 弹窗 1：覆盖确认
        if let Some(existing) = self.pending_overwrite_confirm.clone() {
            egui::Window::new("目标文件已存在")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(format!(
                        "以下 {} 个目标文件已存在，是否覆盖重写？",
                        existing.len()
                    ));
                    ui.add_space(6.0);
                    for p in existing.iter().take(5) {
                        ui.label(
                            RichText::new(p.display().to_string())
                                .size(11.5)
                                .color(Color32::from_rgb(100, 116, 139)),
                        );
                    }
                    if existing.len() > 5 {
                        ui.label(format!("…以及其他 {} 个文件", existing.len() - 5));
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("覆盖并开始").clicked() {
                            self.pending_overwrite_confirm = None;
                            self.try_start_batch(true);
                        }
                        if ui.button("取消").clicked() {
                            self.pending_overwrite_confirm = None;
                        }
                    });
                });
        }

        // 弹窗 2：清理旧缓存确认
        if let Some(rep) = self.pending_prune_confirm.clone() {
            egui::Window::new("确认清理旧版本缓存")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    let mb = rep.total_bytes as f64 / (1024.0 * 1024.0);
                    ui.label(format!(
                        "发现 {} 个旧版本缓存目录，共占用 {:.1} MB。",
                        rep.obsolete_dirs.len(),
                        mb
                    ));
                    ui.label(format!(
                        "当前配方有效缓存（{} 个）和运行中的锁定目录不会被删除。",
                        rep.kept_current
                    ));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("确认删除旧缓存").clicked() {
                            let recipe = cache::recipe_hash(&EnhanceConfig::default());
                            match cache::prune_obsolete_cache(None, &recipe, false) {
                                Ok(done) => {
                                    let freed = done.total_bytes as f64 / (1024.0 * 1024.0);
                                    self.status_line = format!(
                                        "已清理 {} 个旧缓存目录，释放 {:.1} MB",
                                        done.removed_dirs, freed
                                    );
                                    self.push_log(self.status_line.clone());
                                }
                                Err(e) => self.push_log(format!("清理旧缓存失败：{e}")),
                            }
                            self.pending_prune_confirm = None;
                        }
                        if ui.button("取消").clicked() {
                            self.pending_prune_confirm = None;
                        }
                    });
                });
        }
    }
}

pub fn run_gui(initial_paths: Vec<PathBuf>) -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(format!("{} v{}", config::APP_NAME, config::APP_VERSION))
            .with_inner_size([960.0, 690.0])
            .with_min_inner_size([780.0, 540.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        config::APP_NAME,
        options,
        Box::new(move |cc| Ok(Box::new(MangaGuiApp::new(cc, initial_paths)))),
    )
}

fn install_chinese_fonts(ctx: &egui::Context) {
    let candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhl.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ];
    let mut fonts = FontDefinitions::default();
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("cjk".to_owned(), Arc::new(FontData::from_owned(bytes)));
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk".to_owned());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push("cjk".to_owned());
            break;
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_clean_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::light();
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);
}

fn device_label(d: DeviceKind) -> &'static str {
    match d {
        DeviceKind::Auto => "自动（推荐 DirectML）",
        DeviceKind::DirectMl => "DirectML（全显卡）",
        DeviceKind::Cuda => "CUDA（NVIDIA）",
        DeviceKind::Cpu => "仅 CPU",
    }
}

fn status_colors(s: QueueItemStatus) -> (Color32, Color32) {
    match s {
        QueueItemStatus::Pending => (
            Color32::from_rgb(241, 245, 249),
            Color32::from_rgb(71, 85, 105),
        ),
        QueueItemStatus::Running => (
            Color32::from_rgb(219, 234, 254),
            Color32::from_rgb(29, 78, 216),
        ),
        QueueItemStatus::Done => (
            Color32::from_rgb(220, 252, 231),
            Color32::from_rgb(21, 128, 61),
        ),
        QueueItemStatus::Failed => (
            Color32::from_rgb(254, 226, 226),
            Color32::from_rgb(185, 28, 28),
        ),
        QueueItemStatus::Cancelled => (
            Color32::from_rgb(254, 243, 199),
            Color32::from_rgb(180, 83, 9),
        ),
    }
}

fn format_eta(sec: f64) -> String {
    if !sec.is_finite() || sec <= 0.5 {
        return "即将完成".into();
    }
    let s = sec.round() as u64;
    if s < 60 {
        format!("{s} 秒")
    } else {
        format!("{} 分 {:02} 秒", s / 60, s % 60)
    }
}

fn open_in_explorer(dir: &Path) {
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer").arg(dir).spawn();
}

fn reveal_file_in_explorer(file: &Path) {
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer")
        .arg(format!("/select,{}", file.display()))
        .spawn();
}
