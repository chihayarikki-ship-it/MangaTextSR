//! 断点续跑缓存与旧缓存清理。
//!
//! 每本书按 `(原书 SHA-256 前 16 位)_(配方签名 SHA-256 前 16 位)` 隔离目录：
//! - 配方或任一模型变动后旧缓存自动失效，不会混用；
//! - 单页使用快速无损 PNG 原子落盘，支持回读校验（尺寸 + 灰阶模式 + 文件 SHA-256）；
//! - 每本书缓存目录持有 `fs2` 排他锁，防止多实例并发踩踏。

use crate::config::{self, EnhanceConfig};
use crate::paths;
use anyhow::{Context, Result, bail};
use fs2::FileExt;
use image::{ColorType, DynamicImage, GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Cursor;
use std::path::{Path, PathBuf};

pub const CACHE_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    Normal,
    Rebuild,
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedPageMeta {
    pub file: String,
    pub width: u32,
    pub height: u32,
    pub mono: bool,
    pub sha256: String,
    pub pixels_sha256: String,
    pub regions: usize,
    pub inverted_regions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheManifest {
    pub schema_version: u32,
    pub pipeline_version: String,
    pub recipe_hash: String,
    pub source_sha256: String,
    pub pages: BTreeMap<usize, CachedPageMeta>,
}

/// 生成与设备无关的确定性配方签名（16 位 hex）
pub fn recipe_hash(cfg: &EnhanceConfig) -> String {
    let mut cfg_val = serde_json::to_value(cfg).unwrap_or_default();
    if let Some(obj) = cfg_val.as_object_mut() {
        // 切换 DirectML / CUDA / CPU 不应使像素等价的缓存失效
        obj.remove("device");
    }
    let payload = serde_json::json!({
        "schema": CACHE_SCHEMA_VERSION,
        "pipeline_version": config::PIPELINE_VERSION,
        "art_model": config::ART_MODEL_SHA256,
        "text_model": config::TEXT_MODEL_SHA256,
        "det_model": config::DET_MODEL_SHA256,
        "config": cfg_val,
    });
    let canonical = serde_json::to_string(&payload).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let full = hex::encode(hasher.finalize());
    full[..16].to_string()
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("读取文件失败：{}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

/// 统一计算源书（单文件或散图文件夹）的确定性 SHA-256 指纹与总字节数
pub fn source_fingerprint(path: &Path) -> Result<(String, u64)> {
    if path.is_dir() {
        let files = crate::book::dir::list_sorted_image_files(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut hasher = Sha256::new();
        let mut total_bytes = 0u64;
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let len = fs::metadata(&f)?.len();
            total_bytes += len;
            hasher.update(name.as_bytes());
            hasher.update(b"\0");
            hasher.update(len.to_le_bytes());
            let mut fp = File::open(&f)?;
            std::io::copy(&mut fp, &mut hasher)?;
            hasher.update(b"\n");
        }
        return Ok((hex::encode(hasher.finalize()), total_bytes));
    }
    let bytes = fs::metadata(path)
        .with_context(|| format!("读取源书失败：{}", path.display()))?
        .len();
    let sha = sha256_file(path)?;
    Ok((sha, bytes))
}

/// 统一 RGB 归一化后的像素 SHA-256（灰度页自动按 `(g,g,g)` 展开，流式计算零整图拷贝）
pub fn pixel_hash(img: &DynamicImage) -> String {
    let mut hasher = Sha256::new();
    match img {
        DynamicImage::ImageLuma8(gray) => {
            let mut row = vec![0u8; gray.width() as usize * 3];
            for y in 0..gray.height() {
                let src = &gray.as_raw()[(y * gray.width()) as usize..((y + 1) * gray.width()) as usize];
                for (i, &g) in src.iter().enumerate() {
                    row[i * 3] = g;
                    row[i * 3 + 1] = g;
                    row[i * 3 + 2] = g;
                }
                hasher.update(&row);
            }
        }
        DynamicImage::ImageRgb8(rgb) => {
            hasher.update(rgb.as_raw());
        }
        other => {
            let rgb = other.to_rgb8();
            hasher.update(rgb.as_raw());
        }
    }
    hex::encode(hasher.finalize())
}

/// 无损 PNG 编码（支持单通道灰阶 `L` 与 `RGB`）
pub fn encode_png_bytes(img: &DynamicImage, fast: bool) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let (w, h, color, raw_owned): (u32, u32, png::ColorType, Vec<u8>) = match img {
        DynamicImage::ImageLuma8(g) => (g.width(), g.height(), png::ColorType::Grayscale, g.as_raw().clone()),
        DynamicImage::ImageRgb8(r) => (r.width(), r.height(), png::ColorType::Rgb, r.as_raw().clone()),
        other => {
            let r = other.to_rgb8();
            (r.width(), r.height(), png::ColorType::Rgb, r.into_raw())
        }
    };
    {
        let mut encoder = png::Encoder::new(&mut buf, w, h);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        if fast {
            encoder.set_compression(png::Compression::Fast);
            encoder.set_filter(png::FilterType::Sub);
        } else {
            encoder.set_compression(png::Compression::Default);
            encoder.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
        }
        let mut writer = encoder.write_header().context("PNG 写头失败")?;
        writer.write_image_data(&raw_owned).context("PNG 写像素失败")?;
    }
    Ok(buf)
}

pub fn decode_png_strict(bytes: &[u8]) -> Result<DynamicImage> {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder.read_info().context("PNG 解码读头失败")?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).context("PNG 解码像素失败")?;
    let data = &buf[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Grayscale if info.bit_depth == png::BitDepth::Eight => {
            let im = GrayImage::from_raw(info.width, info.height, data.to_vec())
                .context("构造 GrayImage 失败")?;
            Ok(DynamicImage::ImageLuma8(im))
        }
        png::ColorType::Rgb if info.bit_depth == png::BitDepth::Eight => {
            let im = RgbImage::from_raw(info.width, info.height, data.to_vec())
                .context("构造 RgbImage 失败")?;
            Ok(DynamicImage::ImageRgb8(im))
        }
        _ => {
            // 回退通用 image 解码器
            let im = image::load_from_memory(bytes).context("通用图片解码失败")?;
            if matches!(im.color(), ColorType::L8) {
                Ok(DynamicImage::ImageLuma8(im.into_luma8()))
            } else {
                Ok(DynamicImage::ImageRgb8(im.into_rgb8()))
            }
        }
    }
}

pub struct BookCache {
    dir: PathBuf,
    _lock_file: File,
    manifest: CacheManifest,
}

impl BookCache {
    pub fn open(
        cache_root: &Path,
        source_sha256: &str,
        recipe: &str,
        mode: CacheMode,
    ) -> Result<Option<Self>> {
        if mode == CacheMode::Disabled {
            return Ok(None);
        }
        let short_src = &source_sha256[..source_sha256.len().min(16)];
        let dir = cache_root.join(format!("{short_src}_{recipe}"));
        fs::create_dir_all(&dir)
            .with_context(|| format!("创建缓存目录失败：{}", dir.display()))?;

        let lock_path = dir.join(".lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("打开缓存锁文件失败：{}", lock_path.display()))?;
        lock_file
            .try_lock_exclusive()
            .map_err(|_| anyhow::anyhow!("另一实例正在使用该书缓存：{}", dir.display()))?;

        let meta_path = dir.join("meta.json");
        let manifest = if mode == CacheMode::Normal && meta_path.is_file() {
            match fs::read(&meta_path)
                .ok()
                .and_then(|b| serde_json::from_slice::<CacheManifest>(&b).ok())
            {
                Some(m)
                    if m.schema_version == CACHE_SCHEMA_VERSION
                        && m.pipeline_version == config::PIPELINE_VERSION
                        && m.recipe_hash == recipe
                        && m.source_sha256 == source_sha256 =>
                {
                    m
                }
                _ => CacheManifest {
                    schema_version: CACHE_SCHEMA_VERSION,
                    pipeline_version: config::PIPELINE_VERSION.to_string(),
                    recipe_hash: recipe.to_string(),
                    source_sha256: source_sha256.to_string(),
                    pages: BTreeMap::new(),
                },
            }
        } else {
            CacheManifest {
                schema_version: CACHE_SCHEMA_VERSION,
                pipeline_version: config::PIPELINE_VERSION.to_string(),
                recipe_hash: recipe.to_string(),
                source_sha256: source_sha256.to_string(),
                pages: BTreeMap::new(),
            }
        };

        Ok(Some(Self {
            dir,
            _lock_file: lock_file,
            manifest,
        }))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// 尝试加载并严格校验单页缓存；校验失败返回 None（自动触发重算）
    pub fn load_page(&self, page_idx: usize) -> Option<(DynamicImage, CachedPageMeta)> {
        let meta = self.manifest.pages.get(&page_idx)?.clone();
        let path = self.dir.join(&meta.file);
        let bytes = fs::read(&path).ok()?;
        if sha256_bytes(&bytes) != meta.sha256 {
            return None;
        }
        let img = decode_png_strict(&bytes).ok()?;
        if img.width() != meta.width || img.height() != meta.height {
            return None;
        }
        let is_mono = matches!(img, DynamicImage::ImageLuma8(_));
        if is_mono != meta.mono {
            return None;
        }
        Some((img, meta))
    }

    /// 将已编码好的快速无损 PNG 原子落盘并登记到内存清单
    pub fn save_encoded_png(
        &mut self,
        page_idx: usize,
        png_bytes: &[u8],
        width: u32,
        height: u32,
        mono: bool,
        pixels_sha256: String,
        regions: usize,
        inverted_regions: usize,
    ) -> Result<()> {
        let file_name = format!("p{:05}.png", page_idx + 1);
        let target = self.dir.join(&file_name);
        atomic_write(&target, png_bytes)?;
        let meta = CachedPageMeta {
            file: file_name,
            width,
            height,
            mono,
            sha256: sha256_bytes(png_bytes),
            pixels_sha256,
            regions,
            inverted_regions,
        };
        self.manifest.pages.insert(page_idx, meta);
        Ok(())
    }

    pub fn flush_meta(&self) -> Result<()> {
        let meta_path = self.dir.join("meta.json");
        let bytes = serde_json::to_vec_pretty(&self.manifest)?;
        atomic_write(&meta_path, &bytes)
    }
}

pub fn atomic_write(target: &Path, data: &[u8]) -> Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".{}.{}.tmp",
        target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file"),
        uuid::Uuid::new_v4().simple()
    ));
    fs::write(&tmp, data).with_context(|| format!("写临时文件失败：{}", tmp.display()))?;
    if target.exists() {
        let _ = fs::remove_file(target);
    }
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        bail!("原子替换文件失败（{} -> {}）：{e}", tmp.display(), target.display());
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct PruneReport {
    pub obsolete_dirs: Vec<PathBuf>,
    pub skipped_locked: usize,
    pub kept_current: usize,
    pub total_bytes: u64,
    pub removed_dirs: usize,
}

/// 扫描并安全清理非当前配方的旧版本缓存目录（跳开被锁定目录）
pub fn prune_obsolete_cache(
    cache_root: Option<&Path>,
    current_recipe: &str,
    dry_run: bool,
) -> Result<PruneReport> {
    let root = cache_root
        .map(Path::to_path_buf)
        .unwrap_or_else(paths::cache_dir);
    let mut report = PruneReport::default();
    if !root.is_dir() {
        return Ok(report);
    }
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        // 尝试检查目录锁，避免误删正在运行的任务缓存
        let lock_path = path.join(".lock");
        let lock_guard = if lock_path.is_file() {
            match OpenOptions::new().read(true).write(true).open(&lock_path) {
                Ok(f) => {
                    if f.try_lock_exclusive().is_err() {
                        report.skipped_locked += 1;
                        continue;
                    }
                    Some(f)
                }
                Err(_) => {
                    report.skipped_locked += 1;
                    continue;
                }
            }
        } else {
            None
        };

        let meta_path = path.join("meta.json");
        let is_current = fs::read(&meta_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<CacheManifest>(&b).ok())
            .map(|m| {
                m.schema_version == CACHE_SCHEMA_VERSION
                    && m.pipeline_version == config::PIPELINE_VERSION
                    && m.recipe_hash == current_recipe
            })
            .unwrap_or(false);

        if is_current {
            report.kept_current += 1;
            drop(lock_guard);
            continue;
        }

        let dir_bytes = dir_size(&path);
        report.total_bytes += dir_bytes;
        report.obsolete_dirs.push(path.clone());
        drop(lock_guard);
        if !dry_run {
            if fs::remove_dir_all(&path).is_ok() {
                report.removed_dirs += 1;
            }
        }
    }
    Ok(report)
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(path) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                total += dir_size(&p);
            } else if let Ok(m) = p.metadata() {
                total += m.len();
            }
        }
    }
    total
}
