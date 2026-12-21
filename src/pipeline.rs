//! 三路并发增强流水线、输出路径锁、增强记录落盘与多书零重载批处理。
//!
//! 流水线并发架构：
//! 1. **CPU 检测预取线程**：提前解码并运行第 `N+1` 页的 PP-OCRv4 文字检测，藏在 GPU 推理耗时后面；
//! 2. **主线程 GPU 推理**：独占执行第 `N` 页画面 4× + 文字合批 4× + 形态学柔边融合；
//! 3. **有界异步编码与缓存写盘线程池（最多 4 并发）**：后台异步写快速 PNG 缓存并编码 CBZ 目标页，
//!    主线程按严格 `0..total` 页序收割并顺序流式写入暂存 `.cbz`，最后并行全量回读校验。

use crate::book::{self, BookInfo};
use crate::cache::{self, BookCache, CacheMode, encode_png_bytes, pixel_hash, sha256_file};
use crate::cbz::{self, EncodedPage, ExpectedPageRecord, StreamingCbzWriter, VerifyReport};
use crate::config::{self, EnhanceConfig, OutputProfile};
use crate::enhance::det::TextCandidate;
use crate::enhance::Enhancer;
use crate::paths;
use anyhow::{Context, Result, bail};
use chrono::Local;
use crossbeam_channel::{Receiver, Sender, bounded};
use fs2::FileExt;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct JobOptions {
    pub output_dir: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub profile: OutputProfile,
    pub cache_mode: CacheMode,
    pub force_overwrite: bool,
    pub cache_root: Option<PathBuf>,
}

impl Default for JobOptions {
    fn default() -> Self {
        Self {
            output_dir: None,
            output_path: None,
            profile: OutputProfile::TabletBalanced,
            cache_mode: CacheMode::Normal,
            force_overwrite: false,
            cache_root: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BookReport {
    pub tool: String,
    pub app_version: String,
    pub pipeline_version: String,
    pub profile: String,
    pub finished_at: String,
    pub source: String,
    pub source_format: String,
    pub source_sha256: String,
    pub source_bytes: u64,
    pub output: String,
    pub output_sha256: String,
    pub output_bytes: u64,
    pub title: String,
    pub authors: String,
    pub pages: usize,
    pub enhanced_pages: usize,
    pub cached_pages: usize,
    pub failed_pages: Vec<usize>,
    pub text_regions: usize,
    pub inverted_text_regions: usize,
    pub device: String,
    pub recipe_hash: String,
    pub elapsed_seconds: f64,
    pub verify: VerifyReport,
    pub records: Vec<ExpectedPageRecord>,
}

#[derive(Debug, Clone)]
pub enum JobEvent {
    BookStarted {
        item_id: u64,
        source: PathBuf,
        title: String,
        pages: usize,
        output: PathBuf,
    },
    PageProgress {
        item_id: u64,
        page: usize,
        total: usize,
        cached: bool,
        regions: usize,
        inverted: usize,
        eta_s: f64,
    },
    Verifying {
        item_id: u64,
        total: usize,
    },
    BookFinished {
        item_id: u64,
        report: BookReport,
    },
    BookCancelled {
        item_id: u64,
        source: PathBuf,
    },
    BookFailed {
        item_id: u64,
        source: PathBuf,
        error: String,
    },
    Log(String),
}

pub struct OutputPathLock {
    _file: File,
}

impl OutputPathLock {
    pub fn acquire(output_path: &Path) -> Result<Self> {
        let lock_dir = paths::output_locks_dir();
        fs::create_dir_all(&lock_dir)?;
        let norm = output_path.to_string_lossy().to_ascii_lowercase();
        let mut h = Sha256::new();
        h.update(norm.as_bytes());
        let key = hex::encode(h.finalize());
        let lock_path = lock_dir.join(format!("{}.lock", &key[..24]));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("创建输出锁失败：{}", lock_path.display()))?;
        file.try_lock_exclusive()
            .map_err(|_| anyhow::anyhow!("另一实例正在写入同一目标文件：{}", output_path.display()))?;
        Ok(Self { _file: file })
    }
}

pub fn resolve_output_path(source: &Path, opts: &JobOptions) -> PathBuf {
    if let Some(explicit) = &opts.output_path {
        return explicit.clone();
    }
    let dir = opts
        .output_dir
        .clone()
        .unwrap_or_else(|| paths::default_output_dir(source));
    paths::output_path_for(source, &dir, opts.profile)
}

#[derive(Debug)]
struct EncodeWork {
    page_idx: usize,
    image: DynamicImage,
    profile: OutputProfile,
    save_to_cache: bool,
    regions: usize,
    inverted: usize,
    pixels_sha256_hint: Option<String>,
}

#[derive(Debug)]
struct EncodedOutcome {
    page_idx: usize,
    encoded: EncodedPage,
    cache_png: Option<(Vec<u8>, u32, u32, bool, String, usize, usize)>,
}

/// 运行单本漫画增强全流程（支持跨书复用 `&mut Enhancer` 零重载）
pub fn run_book(
    source: &Path,
    enhancer: &mut Enhancer,
    opts: &JobOptions,
    cancel: &Arc<AtomicBool>,
    item_id: u64,
    emit: &mut dyn FnMut(JobEvent),
) -> Result<BookReport> {
    let started = Instant::now();
    if cancel.load(Ordering::Relaxed) {
        bail!("任务已取消");
    }

    let source_bytes = fs::metadata(source)
        .with_context(|| format!("读取源书失败：{}", source.display()))?
        .len();
    let source_sha256 = sha256_file(source)?;

    let book = book::open_book(source, true, enhancer.cfg.text_enable)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let info: BookInfo = book.info().clone();
    let pages = book.pages().to_vec();
    let total = pages.len();
    if total == 0 {
        bail!("源书没有任何可增强页面：{}", source.display());
    }

    let output_path = resolve_output_path(source, opts);
    if output_path.exists() && !opts.force_overwrite {
        bail!("目标文件已存在（未启用覆盖）：{}", output_path.display());
    }
    let _out_lock = OutputPathLock::acquire(&output_path)?;

    let recipe = cache::recipe_hash(&enhancer.cfg);
    let cache_root = opts
        .cache_root
        .clone()
        .unwrap_or_else(paths::cache_dir);
    let mut book_cache = BookCache::open(&cache_root, &source_sha256, &recipe, opts.cache_mode)?;

    emit(JobEvent::BookStarted {
        item_id,
        source: source.to_path_buf(),
        title: info.title.clone(),
        pages: total,
        output: output_path.clone(),
    });
    emit(JobEvent::Log(format!(
        "开始增强《{}》({} 页, {}, 设备={}, 档位={})",
        info.title,
        total,
        info.format,
        enhancer.device_label,
        opts.profile.as_str()
    )));

    let mut cbz_writer = StreamingCbzWriter::create(&output_path)?;

    // 检测每页是否已命中缓存，决定哪些页需要预取检测
    let mut cached_flags = vec![false; total];
    if let Some(ref c) = book_cache {
        for i in 0..total {
            if c.load_page(i).is_some() {
                cached_flags[i] = true;
            }
        }
    }

    // 有界异步编码线程池（4 线程，主线程严格按页序收割并写入 CBZ）
    const ENCODE_WORKERS: usize = 4;
    let (work_tx, work_rx): (Sender<EncodeWork>, Receiver<EncodeWork>) = bounded(ENCODE_WORKERS);
    let (done_tx, done_rx): (Sender<Result<EncodedOutcome>>, Receiver<Result<EncodedOutcome>>) =
        bounded(ENCODE_WORKERS * 2);

    let mut worker_handles = Vec::with_capacity(ENCODE_WORKERS);
    for _ in 0..ENCODE_WORKERS {
        let rx = work_rx.clone();
        let tx = done_tx.clone();
        worker_handles.push(std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let res = (|| -> Result<EncodedOutcome> {
                    let px_hash = job
                        .pixels_sha256_hint
                        .unwrap_or_else(|| pixel_hash(&job.image));
                    let mono = matches!(job.image, DynamicImage::ImageLuma8(_));
                    let (w, h) = (job.image.width(), job.image.height());

                    // 若需写缓存或目标本身就是 TabletBalanced，只编码一次快速无损 PNG 共享！
                    let fast_png = if job.save_to_cache || job.profile == OutputProfile::TabletBalanced {
                        Some(encode_png_bytes(&job.image, true)?)
                    } else {
                        None
                    };

                    let cache_png = if job.save_to_cache {
                        fast_png.as_ref().map(|b| {
                            (
                                b.clone(),
                                w,
                                h,
                                mono,
                                px_hash.clone(),
                                job.regions,
                                job.inverted,
                            )
                        })
                    } else {
                        None
                    };

                    let encoded = cbz::encode_page(
                        &job.image,
                        job.profile,
                        fast_png,
                        Some(px_hash),
                    )?;
                    Ok(EncodedOutcome {
                        page_idx: job.page_idx,
                        encoded,
                        cache_png,
                    })
                })();
                if tx.send(res).is_err() {
                    break;
                }
            }
        }));
    }
    drop(work_rx);
    drop(done_tx);

    // CPU 后台预取第 N+1 页文字检测（单槽通道）
    let det_handle = enhancer.detector_handle();
    let cfg_for_det: EnhanceConfig = enhancer.cfg.clone();

    let mut next_write_idx = 0usize;
    let mut ready_buf: BTreeMap<usize, EncodedOutcome> = BTreeMap::new();
    let mut inflight = 0usize;

    let mut enhanced_pages = 0usize;
    let mut cached_pages = 0usize;
    let mut text_regions_total = 0usize;
    let mut inverted_total = 0usize;
    let mut failed_pages: Vec<usize> = Vec::new();
    let mut work_error: Option<anyhow::Error> = None;

    // 预取任务状态：保存下一未缓存页的解码图与检测线程句柄
    type PrefetchJob = (
        usize,
        DynamicImage,
        std::thread::JoinHandle<Result<(Vec<TextCandidate>, f64)>>,
    );
    let mut prefetch: Option<PrefetchJob> = None;

    let spawn_prefetch = |target_idx: usize,
                          book_ref: &dyn book::SourceBook,
                          pages_ref: &[book::PageRef],
                          det_opt: &Option<Arc<Mutex<ort::session::Session>>>,
                          cfg: &EnhanceConfig|
     -> Option<PrefetchJob> {
        let det_arc = det_opt.as_ref()?.clone();
        if !cfg.text_enable || target_idx >= pages_ref.len() {
            return None;
        }
        let raw = book_ref.page_bytes(&pages_ref[target_idx]).ok()?;
        let img = book::decode_image_safe(&raw, true, cfg.text_enable).ok()?;
        let img_for_det = img.clone();
        let cfg_c = cfg.clone();
        let handle = std::thread::spawn(move || {
            Enhancer::detect_candidates_with_handle(&det_arc, &img_for_det, &cfg_c)
        });
        Some((target_idx, img, handle))
    };

    // 辅助闭包：尽量排空并按序写入已经编码完成的页面
    let drain_ready = |blocking: bool,
                       done_rx: &Receiver<Result<EncodedOutcome>>,
                       ready_buf: &mut BTreeMap<usize, EncodedOutcome>,
                       next_write_idx: &mut usize,
                       inflight: &mut usize,
                       cbz_writer: &mut StreamingCbzWriter,
                       book_cache: &mut Option<BookCache>|
     -> Result<()> {
        loop {
            let item = if blocking && *inflight > 0 && !ready_buf.contains_key(next_write_idx) {
                match done_rx.recv() {
                    Ok(v) => Some(v),
                    Err(_) => None,
                }
            } else {
                match done_rx.try_recv() {
                    Ok(v) => Some(v),
                    Err(_) => None,
                }
            };
            match item {
                Some(Ok(out)) => {
                    *inflight -= 1;
                    ready_buf.insert(out.page_idx, out);
                }
                Some(Err(e)) => {
                    *inflight -= 1;
                    return Err(e);
                }
                None => break,
            }
            while let Some(out) = ready_buf.remove(next_write_idx) {
                if let (Some(cache), Some((png_b, w, h, mono, px_sha, regs, inv))) =
                    (book_cache.as_mut(), out.cache_png)
                {
                    cache.save_encoded_png(out.page_idx, &png_b, w, h, mono, px_sha, regs, inv)?;
                }
                cbz_writer.write_page(out.page_idx + 1, &out.encoded)?;
                *next_write_idx += 1;
            }
            if blocking {
                break;
            }
        }
        while let Some(out) = ready_buf.remove(next_write_idx) {
            if let (Some(cache), Some((png_b, w, h, mono, px_sha, regs, inv))) =
                (book_cache.as_mut(), out.cache_png)
            {
                cache.save_encoded_png(out.page_idx, &png_b, w, h, mono, px_sha, regs, inv)?;
            }
            cbz_writer.write_page(out.page_idx + 1, &out.encoded)?;
            *next_write_idx += 1;
        }
        Ok(())
    };

    for i in 0..total {
        if cancel.load(Ordering::Relaxed) {
            drop(work_tx);
            for h in worker_handles {
                let _ = h.join();
            }
            if let Some((_, _, ph)) = prefetch.take() {
                let _ = ph.join();
            }
            if let Some(ref c) = book_cache {
                let _ = c.flush_meta();
            }
            cbz_writer.abort();
            emit(JobEvent::BookCancelled {
                item_id,
                source: source.to_path_buf(),
            });
            bail!("用户取消了任务");
        }

        // 背压：最多同时保持 ENCODE_WORKERS 个编码在途，防止大图占爆内存
        while inflight >= ENCODE_WORKERS {
            if let Err(e) = drain_ready(
                true,
                &done_rx,
                &mut ready_buf,
                &mut next_write_idx,
                &mut inflight,
                &mut cbz_writer,
                &mut book_cache,
            ) {
                work_error = Some(e);
                break;
            }
        }
        if work_error.is_some() {
            break;
        }

        // 1. 尝试命中缓存
        if let Some((cached_img, meta)) = book_cache.as_ref().and_then(|c| c.load_page(i)) {
            cached_pages += 1;
            text_regions_total += meta.regions;
            inverted_total += meta.inverted_regions;
            work_tx
                .send(EncodeWork {
                    page_idx: i,
                    image: cached_img,
                    profile: opts.profile,
                    save_to_cache: false,
                    regions: meta.regions,
                    inverted: meta.inverted_regions,
                    pixels_sha256_hint: Some(meta.pixels_sha256),
                })
                .context("发送缓存页编码任务失败")?;
            inflight += 1;

            let done_cnt = i + 1;
            let eta_s = if done_cnt < total {
                started.elapsed().as_secs_f64() / (done_cnt as f64) * ((total - done_cnt) as f64)
            } else {
                0.0
            };
            emit(JobEvent::PageProgress {
                item_id,
                page: done_cnt,
                total,
                cached: true,
                regions: meta.regions,
                inverted: meta.inverted_regions,
                eta_s,
            });
            continue;
        }

        // 2. 获取当前页原始图像（优先取自预取结果）与预取检测
        let (src_img, precomputed) = match prefetch.take() {
            Some((pidx, pimg, handle)) if pidx == i => {
                let det_res = handle.join().ok().and_then(|r| r.ok());
                (pimg, det_res)
            }
            Some((_, _, handle)) => {
                let _ = handle.join();
                let raw = book
                    .page_bytes(&pages[i])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let img = book::decode_image_safe(&raw, true, enhancer.cfg.text_enable)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                (img, None)
            }
            None => {
                let raw = book
                    .page_bytes(&pages[i])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let img = book::decode_image_safe(&raw, true, enhancer.cfg.text_enable)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                (img, None)
            }
        };

        // 3. 在主线程开始 GPU 推理之前，立即启动下一个未缓存页的 CPU 检测预取！
        if let Some(next_uncached) = ((i + 1)..total).find(|&idx| !cached_flags[idx]) {
            if precomputed.is_some() {
                // 只有当前页已经拿到检测结果时，后台才能安全复用 det_sess 预取下一页，零锁争抢！
                prefetch = spawn_prefetch(next_uncached, book.as_ref(), &pages, &det_handle, &cfg_for_det);
            }
        }

        // 4. 执行 GPU 双通道增强（单页容错：异常时保留原图，不中断整本）
        let (out_img, regs, invs, save_cache) = match enhancer.enhance(&src_img, precomputed) {
            Ok(res) => {
                enhanced_pages += 1;
                text_regions_total += res.regions.len();
                inverted_total += res.inverted_regions;
                (res.image, res.regions.len(), res.inverted_regions, book_cache.is_some())
            }
            Err(err) => {
                failed_pages.push(i + 1);
                emit(JobEvent::Log(format!(
                    "⚠ 第 {}/{} 页增强异常，已保留原图：{}",
                    i + 1,
                    total,
                    err
                )));
                (src_img, 0, 0, false)
            }
        };

        // 若本页没有提前预取下一页（比如第 0 页），现在趁编码在途立即启动下一页预取！
        if prefetch.is_none() {
            if let Some(next_uncached) = ((i + 1)..total).find(|&idx| !cached_flags[idx]) {
                prefetch = spawn_prefetch(next_uncached, book.as_ref(), &pages, &det_handle, &cfg_for_det);
            }
        }

        // 投递给异步编码线程池
        work_tx
            .send(EncodeWork {
                page_idx: i,
                image: out_img,
                profile: opts.profile,
                save_to_cache: save_cache,
                regions: regs,
                inverted: invs,
                pixels_sha256_hint: None,
            })
            .context("发送增强页编码任务失败")?;
        inflight += 1;

        // 非阻塞排空已完成编码的页面
        if let Err(e) = drain_ready(
            false,
            &done_rx,
            &mut ready_buf,
            &mut next_write_idx,
            &mut inflight,
            &mut cbz_writer,
            &mut book_cache,
        ) {
            work_error = Some(e);
            break;
        }

        let done_cnt = i + 1;
        let eta_s = if done_cnt < total {
            started.elapsed().as_secs_f64() / (done_cnt as f64) * ((total - done_cnt) as f64)
        } else {
            0.0
        };
        emit(JobEvent::PageProgress {
            item_id,
            page: done_cnt,
            total,
            cached: false,
            regions: regs,
            inverted: invs,
            eta_s,
        });
    }

    if let Some((_, _, ph)) = prefetch.take() {
        let _ = ph.join();
    }
    drop(work_tx);

    // 排空所有剩余在途编码任务
    while inflight > 0 && work_error.is_none() {
        if let Err(e) = drain_ready(
            true,
            &done_rx,
            &mut ready_buf,
            &mut next_write_idx,
            &mut inflight,
            &mut cbz_writer,
            &mut book_cache,
        ) {
            work_error = Some(e);
            break;
        }
    }
    for h in worker_handles {
        let _ = h.join();
    }
    if let Some(ref c) = book_cache {
        let _ = c.flush_meta();
    }
    if let Some(err) = work_error {
        cbz_writer.abort();
        return Err(err);
    }

    // 完成 CBZ 原子落盘
    let (final_path, records) = cbz_writer.finish(&info, opts.profile)?;

    // 交付前全量回读校验
    emit(JobEvent::Verifying { item_id, total });
    let verify = cbz::verify_cbz(&final_path, &records, source, &source_sha256)?;
    let output_bytes = fs::metadata(&final_path)?.len();
    let output_sha256 = sha256_file(&final_path)?;
    let elapsed_seconds = started.elapsed().as_secs_f64();

    let report = BookReport {
        tool: config::APP_NAME.to_string(),
        app_version: config::APP_VERSION.to_string(),
        pipeline_version: config::PIPELINE_VERSION.to_string(),
        profile: opts.profile.as_str().to_string(),
        finished_at: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        source: source.display().to_string(),
        source_format: info.format.clone(),
        source_sha256,
        source_bytes,
        output: final_path.display().to_string(),
        output_sha256,
        output_bytes,
        title: info.title,
        authors: info.authors,
        pages: total,
        enhanced_pages,
        cached_pages,
        failed_pages,
        text_regions: text_regions_total,
        inverted_text_regions: inverted_total,
        device: enhancer.device_label.clone(),
        recipe_hash: recipe,
        elapsed_seconds,
        verify,
        records,
    };

    // 写出增强记录 JSON（紧挨着 CBZ 同目录）
    let report_path = final_path.with_extension("增强记录.json");
    if let Ok(json_bytes) = serde_json::to_vec_pretty(&report) {
        let _ = cache::atomic_write(&report_path, &json_bytes);
    }

    emit(JobEvent::Log(format!(
        "完成《{}》：{:.2}s | 新算 {} 页 / 缓存 {} 页 | 文字区 {}（黑底白字 {}）| {:.2} MB | 校验通过",
        report.title,
        report.elapsed_seconds,
        report.enhanced_pages,
        report.cached_pages,
        report.text_regions,
        report.inverted_text_regions,
        report.output_bytes as f64 / (1024.0 * 1024.0),
    )));
    emit(JobEvent::BookFinished {
        item_id,
        report: report.clone(),
    });
    Ok(report)
}
