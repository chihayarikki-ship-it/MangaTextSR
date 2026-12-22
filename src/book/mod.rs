pub mod cbz;
pub mod dir;
pub mod epub;
pub mod ion;
pub mod kfx;
pub mod mobi;

use crate::config;
use image::{DynamicImage, ImageFormat, ImageReader, Rgb, RgbImage};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BookError {
    #[error("{0}")]
    Io(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Reflowable(String),
}

#[derive(Debug, Clone)]
pub struct PageRef {
    pub index: usize, // 1-based
    pub id: String,
    pub location: String,
    pub size: (u32, u32),
    pub format: String,
}

#[derive(Debug, Clone)]
pub struct BookInfo {
    pub path: PathBuf,
    pub pages: usize,
    pub title: String,
    pub authors: String,
    pub language: String,
    pub reading_direction: String, // "rtl" | "ltr" | ""
    pub format: String,            // "kfx" | "epub" | "mobi" | "azw3" | "cbz"
}

pub trait SourceBook: Send + Sync {
    fn info(&self) -> &BookInfo;
    fn pages(&self) -> &[PageRef];
    fn page_bytes(&self, page: &PageRef) -> Result<Vec<u8>, BookError>;

    fn page_image(&self, page: &PageRef) -> Result<DynamicImage, BookError> {
        let raw = self.page_bytes(page)?;
        decode_image_safe(&raw, false, true)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassifyKind {
    Comic(usize),
    Text(String),
    Unsupported(String),
}

pub fn check_decode_size(w: u32, h: u32) -> Result<(), BookError> {
    if w == 0 || h == 0 {
        return Err(BookError::Unsupported(format!("图片尺寸无效：{w}×{h}")));
    }
    let pixels = (w as usize).saturating_mul(h as usize);
    if pixels > config::MAX_DECODE_PIXELS || w.max(h) > config::MAX_DECODE_SIDE {
        return Err(BookError::Unsupported(format!(
            "图片尺寸 {w}×{h} 超出解码内存预算（最多 {} 像素，单边 {}）",
            config::MAX_DECODE_PIXELS,
            config::MAX_DECODE_SIDE
        )));
    }
    Ok(())
}

pub fn check_enhance_size(w: u32, h: u32, text_enable: bool) -> Result<(), BookError> {
    check_decode_size(w, h)?;
    let pixels = (w as usize).saturating_mul(h as usize);
    if pixels > config::MAX_ENHANCE_PIXELS || w.max(h) > config::MAX_ENHANCE_SIDE {
        return Err(BookError::Unsupported(format!(
            "原图尺寸 {w}×{h} 超出增强内存预算（最多 {} 像素，单边 {}）",
            config::MAX_ENHANCE_PIXELS,
            config::MAX_ENHANCE_SIDE
        )));
    }
    if text_enable {
        let ratio = (config::DET_MIN_SIDE as f64 / w.min(h) as f64).max(1.0);
        let dw = ((((w as f64 * ratio) as u32 + 16) / 32) * 32).max(32);
        let dh = ((((h as f64 * ratio) as u32 + 16) / 32) * 32).max(32);
        if (dw as usize) * (dh as usize) > config::MAX_DETECT_PIXELS
            || dw.max(dh) > config::MAX_DETECT_SIDE
        {
            return Err(BookError::Unsupported(format!(
                "原图尺寸 {w}×{h} 会使文字检测放大到 {dw}×{dh}，超出检测内存预算"
            )));
        }
    }
    Ok(())
}

pub fn probe_image(
    data: &[u8],
    index: usize,
    label: &str,
    enhancement: bool,
    text_enable: bool,
) -> Result<((u32, u32), String), BookError> {
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| {
            BookError::Unsupported(format!("第 {index} 页图片格式无法识别（{label}）：{e}"))
        })?;
    let fmt = reader.format().unwrap_or(ImageFormat::Jpeg);
    let (w, h) = reader.into_dimensions().map_err(|e| {
        BookError::Unsupported(format!("第 {index} 页图片尺寸无法读取（{label}）：{e}"))
    })?;
    check_decode_size(w, h)?;
    if enhancement {
        check_enhance_size(w, h, text_enable)?;
    }
    let fmt_str = match fmt {
        ImageFormat::Png => "png",
        ImageFormat::Gif => "gif",
        ImageFormat::WebP => "webp",
        ImageFormat::Bmp => "bmp",
        _ => "jpg",
    };
    Ok(((w, h), fmt_str.to_string()))
}

/// 解码图像并将带 Alpha 透明通道的页面合成到纯白纸张背景上
pub fn decode_image_safe(
    data: &[u8],
    enhancement: bool,
    text_enable: bool,
) -> Result<DynamicImage, BookError> {
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| BookError::Unsupported(format!("无法识别图片格式：{e}")))?;
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| BookError::Unsupported(format!("无法读取图片尺寸：{e}")))?;
    check_decode_size(w, h)?;
    if enhancement {
        check_enhance_size(w, h, text_enable)?;
    }
    let img = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| BookError::Unsupported(format!("解码失败：{e}")))?
        .decode()
        .map_err(|e| BookError::Unsupported(format!("解码图片失败：{e}")))?;

    Ok(flatten_alpha(img))
}

pub fn flatten_alpha(img: DynamicImage) -> DynamicImage {
    match img {
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageRgb8(_) => img,
        other if other.color().has_alpha() => {
            let rgba = other.to_rgba8();
            let (w, h) = rgba.dimensions();
            let mut rgb = RgbImage::new(w, h);
            for (x, y, p) in rgba.enumerate_pixels() {
                let a = p[3] as u32;
                let inv = 255 - a;
                let r = ((p[0] as u32 * a + 255 * inv + 127) / 255) as u8;
                let g = ((p[1] as u32 * a + 255 * inv + 127) / 255) as u8;
                let b = ((p[2] as u32 * a + 255 * inv + 127) / 255) as u8;
                rgb.put_pixel(x, y, Rgb([r, g, b]));
            }
            DynamicImage::ImageRgb8(rgb)
        }
        other => DynamicImage::ImageRgb8(other.to_rgb8()),
    }
}

pub fn open_book(
    path: &Path,
    enhancement: bool,
    text_enable: bool,
) -> Result<Box<dyn SourceBook>, BookError> {
    if path.is_dir() {
        return Ok(Box::new(dir::DirBook::open(path, enhancement, text_enable)?));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "kfx" => Ok(Box::new(kfx::KfxBook::open(path, enhancement, text_enable)?)),
        "epub" => Ok(Box::new(epub::EpubBook::open(path, enhancement, text_enable)?)),
        "mobi" | "azw3" => Ok(Box::new(mobi::MobiBook::open(path, enhancement, text_enable)?)),
        "cbz" | "zip" => Ok(Box::new(cbz::CbzBook::open(path, enhancement, text_enable)?)),
        _ => Err(BookError::Unsupported(format!(
            "不支持的输入格式：{}（支持 kfx / epub / mobi / azw3 / cbz / zip 或散图文件夹）",
            path.display()
        ))),
    }
}

pub fn classify_input(path: &Path) -> ClassifyKind {
    match open_book(path, false, true) {
        Ok(b) => ClassifyKind::Comic(b.info().pages),
        Err(BookError::Reflowable(msg)) => ClassifyKind::Text(msg),
        Err(e) => ClassifyKind::Unsupported(e.to_string()),
    }
}
