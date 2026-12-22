//! 平板 CBZ 编码、顺序流式封装、`ComicInfo.xml` 生成与并行回读完整性校验。

use crate::book::BookInfo;
use crate::cache::{
    decode_png_strict, encode_png_bytes, pixel_hash, sha256_bytes, source_fingerprint,
};
use crate::config::{self, OutputProfile};
use anyhow::{Context, Result, bail};
use image::DynamicImage;
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, BytesText, Event};
use quick_xml::Writer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

#[derive(Debug, Clone)]
pub struct EncodedPage {
    pub ext: &'static str,
    pub format: &'static str,
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
    pub pixels_sha256: String,
    pub lossless: bool,
    pub bytes_saved_vs_png: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedPageRecord {
    pub page: usize,
    pub name: String,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
    pub sha256: String,
    pub pixels_sha256: String,
    pub lossless: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub pages_checked: usize,
    pub pixel_hashes_checked: usize,
    pub comic_info_ok: bool,
    pub source_unchanged: bool,
}

/// 按所选档位将单页增强图编码为最终交付格式。
/// 若传入已有 `fast_png_hint`（来自缓存），`TabletBalanced` 直接复用零重复编码！
pub fn encode_page(
    img: &DynamicImage,
    profile: OutputProfile,
    fast_png_hint: Option<Vec<u8>>,
    pixels_sha256_hint: Option<String>,
) -> Result<EncodedPage> {
    let w = img.width();
    let h = img.height();
    let pixels_sha256 = pixels_sha256_hint.unwrap_or_else(|| pixel_hash(img));

    match profile {
        OutputProfile::TabletBalanced => {
            let bytes = match fast_png_hint {
                Some(b) => b,
                None => encode_png_bytes(img, true)?,
            };
            let sha256 = sha256_bytes(&bytes);
            Ok(EncodedPage {
                ext: "png",
                format: "PNG",
                bytes,
                width: w,
                height: h,
                sha256,
                pixels_sha256,
                lossless: true,
                bytes_saved_vs_png: 0,
            })
        }
        OutputProfile::TabletQ90 => {
            if w > config::WEBP_MAX_SIDE || h > config::WEBP_MAX_SIDE {
                // 超出 WebP 16383 边长上限时安全回退无损 PNG
                let bytes = match fast_png_hint {
                    Some(b) => b,
                    None => encode_png_bytes(img, true)?,
                };
                let sha256 = sha256_bytes(&bytes);
                return Ok(EncodedPage {
                    ext: "png",
                    format: "PNG",
                    bytes,
                    width: w,
                    height: h,
                    sha256,
                    pixels_sha256,
                    lossless: true,
                    bytes_saved_vs_png: 0,
                });
            }
            let rgb = img.to_rgb8();
            let enc = webp::Encoder::from_rgb(rgb.as_raw(), w, h);
            let mem = enc.encode(90.0);
            let bytes = mem.to_vec();
            let sha256 = sha256_bytes(&bytes);
            let saved = fast_png_hint
                .as_ref()
                .map(|p| p.len() as i64 - bytes.len() as i64)
                .unwrap_or(0);
            Ok(EncodedPage {
                ext: "webp",
                format: "WEBP",
                bytes,
                width: w,
                height: h,
                sha256,
                pixels_sha256,
                lossless: false,
                bytes_saved_vs_png: saved,
            })
        }
        OutputProfile::TabletLossless => {
            let png_bytes = encode_png_bytes(img, false)?;
            let png_len = png_bytes.len();
            if w <= config::WEBP_MAX_SIDE && h <= config::WEBP_MAX_SIDE {
                let rgb = img.to_rgb8();
                let enc = webp::Encoder::from_rgb(rgb.as_raw(), w, h);
                let webp_bytes = enc.encode_lossless().to_vec();
                if webp_bytes.len() < png_len {
                    let webp_len = webp_bytes.len();
                    let sha256 = sha256_bytes(&webp_bytes);
                    return Ok(EncodedPage {
                        ext: "webp",
                        format: "WEBP-LOSSLESS",
                        bytes: webp_bytes,
                        width: w,
                        height: h,
                        sha256,
                        pixels_sha256,
                        lossless: true,
                        bytes_saved_vs_png: png_len as i64 - webp_len as i64,
                    });
                }
            }
            let sha256 = sha256_bytes(&png_bytes);
            Ok(EncodedPage {
                ext: "png",
                format: "PNG",
                bytes: png_bytes,
                width: w,
                height: h,
                sha256,
                pixels_sha256,
                lossless: true,
                bytes_saved_vs_png: 0,
            })
        }
    }
}

pub fn build_comic_info_xml(info: &BookInfo, page_count: usize, profile: OutputProfile) -> Result<String> {
    let mut writer = Writer::new_with_indent(Cursor::new(Vec::new()), b' ', 2);
    writer.write_event(Event::Decl(BytesDecl::new("1.0", Some("utf-8"), None)))?;
    let mut root = BytesStart::new("ComicInfo");
    root.push_attribute(("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance"));
    root.push_attribute(("xmlns:xsd", "http://www.w3.org/2001/XMLSchema"));
    writer.write_event(Event::Start(root))?;

    let mut write_tag = |tag: &str, val: &str| -> Result<()> {
        if val.is_empty() {
            return Ok(());
        }
        writer.write_event(Event::Start(BytesStart::new(tag)))?;
        writer.write_event(Event::Text(BytesText::new(val)))?;
        writer.write_event(Event::End(BytesEnd::new(tag)))?;
        Ok(())
    };

    write_tag("Title", &info.title)?;
    if !info.authors.is_empty() {
        write_tag("Writer", &info.authors)?;
    }
    write_tag("LanguageISO", &info.language)?;
    let manga_dir = if info.reading_direction.eq_ignore_ascii_case("rtl") {
        "YesAndRightToLeft"
    } else {
        "Yes"
    };
    write_tag("Manga", manga_dir)?;
    write_tag("PageCount", &page_count.to_string())?;
    write_tag(
        "Notes",
        &format!(
            "Enhanced by {} v{} ({}, 4x Art + TextBSR)",
            config::APP_NAME,
            config::APP_VERSION,
            profile.as_str()
        ),
    )?;

    writer.write_event(Event::End(BytesEnd::new("ComicInfo")))?;
    let bytes = writer.into_inner().into_inner();
    Ok(String::from_utf8(bytes)?)
}

pub struct StreamingCbzWriter {
    target_path: PathBuf,
    tmp_path: PathBuf,
    zip: Option<ZipWriter<BufWriter<File>>>,
    records: Vec<ExpectedPageRecord>,
}

impl StreamingCbzWriter {
    pub fn create(target_path: &Path) -> Result<Self> {
        let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("创建输出目录失败：{}", parent.display()))?;
        let tmp_path = parent.join(format!(
            ".{}.{}.tmp.cbz",
            target_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("out"),
            uuid::Uuid::new_v4().simple()
        ));
        let file = File::create(&tmp_path)
            .with_context(|| format!("创建暂存 CBZ 失败：{}", tmp_path.display()))?;
        let zip = ZipWriter::new(BufWriter::with_capacity(512 * 1024, file));
        Ok(Self {
            target_path: target_path.to_path_buf(),
            tmp_path,
            zip: Some(zip),
            records: Vec::new(),
        })
    }

    pub fn write_page(&mut self, page_no_1based: usize, encoded: &EncodedPage) -> Result<()> {
        let entry_name = format!("{page_no_1based:04}.{}", encoded.ext);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        let z = self.zip.as_mut().context("CBZ writer 已关闭")?;
        z.start_file(&entry_name, opts)?;
        z.write_all(&encoded.bytes)?;
        self.records.push(ExpectedPageRecord {
            page: page_no_1based,
            name: entry_name,
            format: encoded.format.to_string(),
            width: encoded.width,
            height: encoded.height,
            bytes: encoded.bytes.len(),
            sha256: encoded.sha256.clone(),
            pixels_sha256: encoded.pixels_sha256.clone(),
            lossless: encoded.lossless,
        });
        Ok(())
    }

    pub fn finish(
        mut self,
        info: &BookInfo,
        profile: OutputProfile,
    ) -> Result<(PathBuf, Vec<ExpectedPageRecord>)> {
        let xml = build_comic_info_xml(info, self.records.len(), profile)?;
        {
            let z = self.zip.as_mut().context("CBZ writer 已关闭")?;
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            z.start_file("ComicInfo.xml", opts)?;
            z.write_all(xml.as_bytes())?;
        }
        let z = self.zip.take().unwrap();
        let mut bw = z.finish().context("CBZ 封装 finish 失败")?;
        bw.flush()?;
        drop(bw);

        if self.target_path.exists() {
            let _ = fs::remove_file(&self.target_path);
        }
        fs::rename(&self.tmp_path, &self.target_path).with_context(|| {
            format!(
                "原子落盘 CBZ 失败：{} -> {}",
                self.tmp_path.display(),
                self.target_path.display()
            )
        })?;
        Ok((self.target_path.clone(), std::mem::take(&mut self.records)))
    }

    pub fn abort(mut self) {
        self.zip.take();
        let _ = fs::remove_file(&self.tmp_path);
    }
}

impl Drop for StreamingCbzWriter {
    fn drop(&mut self) {
        if self.zip.is_some() {
            self.zip.take();
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// 交付后全量回读校验：ZIP 结构 + 每页字节 SHA-256 + 解码尺寸 + 无损像素 SHA-256 + 原书未改动
pub fn verify_cbz(
    cbz_path: &Path,
    expected: &[ExpectedPageRecord],
    source_path: &Path,
    source_sha256_before: &str,
) -> Result<VerifyReport> {
    let (src_after, _) = source_fingerprint(source_path)?;
    if src_after != source_sha256_before {
        bail!("安全警报：原书内容发生变化！");
    }

    let file = File::open(cbz_path)
        .with_context(|| format!("回读校验打开 CBZ 失败：{}", cbz_path.display()))?;
    let mut archive = ZipArchive::new(file).context("回读校验解析 ZIP 失败")?;

    // 1. 校验 ComicInfo.xml 存在且为合法 XML
    let mut xml_str = String::new();
    archive
        .by_name("ComicInfo.xml")
        .context("CBZ 缺少 ComicInfo.xml")?
        .read_to_string(&mut xml_str)?;
    roxmltree::Document::parse(&xml_str).context("ComicInfo.xml 格式非法")?;

    // 2. 串行读取所有页字节（zip crate 要求 &mut ZipArchive），再 rayon 并行解码校验
    let mut raw_entries: Vec<(&ExpectedPageRecord, Vec<u8>)> = Vec::with_capacity(expected.len());
    for rec in expected {
        let mut entry = archive
            .by_name(&rec.name)
            .with_context(|| format!("CBZ 缺少页面条目：{}", rec.name))?;
        let mut buf = Vec::with_capacity(rec.bytes);
        entry.read_to_end(&mut buf)?;
        raw_entries.push((rec, buf));
    }

    let pixel_checked: Result<Vec<usize>> = raw_entries
        .par_iter()
        .map(|(rec, buf)| {
            if buf.len() != rec.bytes {
                bail!("页 {} 字节数不匹配：期望 {} 实际 {}", rec.name, rec.bytes, buf.len());
            }
            let got_sha = sha256_bytes(buf);
            if got_sha != rec.sha256 {
                bail!("页 {} 字节 SHA-256 不一致", rec.name);
            }
            let decoded = if rec.format == "PNG" {
                decode_png_strict(buf)?
            } else {
                image::load_from_memory(buf)
                    .with_context(|| format!("页 {} 图像解码失败", rec.name))?
            };
            if decoded.width() != rec.width || decoded.height() != rec.height {
                bail!(
                    "页 {} 尺寸不一致：期望 {}x{} 实际 {}x{}",
                    rec.name,
                    rec.width,
                    rec.height,
                    decoded.width(),
                    decoded.height()
                );
            }
            if rec.lossless {
                let got_px = pixel_hash(&decoded);
                if got_px != rec.pixels_sha256 {
                    bail!("页 {} 无损像素回读 SHA-256 不一致", rec.name);
                }
                Ok(1usize)
            } else {
                Ok(0usize)
            }
        })
        .collect();

    let px_count: usize = pixel_checked?.into_iter().sum();

    Ok(VerifyReport {
        ok: true,
        pages_checked: expected.len(),
        pixel_hashes_checked: px_count,
        comic_info_ok: true,
        source_unchanged: true,
    })
}
