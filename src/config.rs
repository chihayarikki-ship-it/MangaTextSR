use serde::{Deserialize, Serialize};

pub const APP_NAME: &str = "MangaTextSR";
pub const APP_VERSION: &str = "4.0.0";
pub const PIPELINE_VERSION: &str = "4.0.0";

pub const ART_MODEL_FILE: &str = "realesr-animevideov3.onnx";
pub const ART_MODEL_SHA256: &str =
    "da431cf0705359e2d9f412495f7cca96ab6058689ddd1c6c49dcd7eeeb87a733";
pub const TEXT_MODEL_FILE: &str = "textbsr-official.onnx";
pub const TEXT_MODEL_SHA256: &str =
    "3348d400cc23f32a4489c4087f76cf9814a50d0e386e55bd5047da8f9bfdd1bd";
pub const DET_MODEL_FILE: &str = "ch_PP-OCRv4_det_infer.onnx";
pub const DET_MODEL_SHA256: &str =
    "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9";

pub const MAX_ENHANCE_PIXELS: usize = 12_000_000;
pub const MAX_ENHANCE_SIDE: u32 = 8192;
pub const MAX_DECODE_PIXELS: usize = 48_000_000;
pub const MAX_DECODE_SIDE: u32 = 16384;
pub const DET_MIN_SIDE: u32 = 1280;
pub const MAX_DETECT_PIXELS: usize = 16_000_000;
pub const MAX_DETECT_SIDE: u32 = 8192;
pub const WEBP_MAX_SIDE: u32 = 16383;

pub const ART_TILE: usize = 1536;
pub const ART_PAD: usize = 48;
pub const TEXT_TILE: usize = 512;
pub const TEXT_PAD: usize = 32;
pub const TEXT_MAX_BATCH: usize = 8;
pub const TEXT_MAX_SHORT_SIDE: u32 = 256;

pub const MORPH_CLOSE_WHITE_LEVEL: u8 = 212;
pub const MORPH_CLOSE_KERNEL: usize = 13;

pub const INV_TEXT_SCORE_MIN: f32 = 0.78;
pub const INV_TEXT_DARK_LEVEL: u8 = 90;
pub const INV_TEXT_DARK_MIN: f32 = 0.45;
pub const INV_TEXT_BRIGHT_LEVEL: u8 = 180;
pub const INV_TEXT_BRIGHT_MIN: f32 = 0.06;
pub const INV_TEXT_BRIGHT_MAX: f32 = 0.48;
pub const INV_TEXT_P10_MAX: u8 = 18;
pub const INV_TEXT_P95_MIN: u8 = 215;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OutputProfile {
    /// 默认保真：4x 双通道超分 -> 无损 PNG -> CBZ
    TabletBalanced,
    /// 平板瘦身：4x 双通道超分 -> WebP Q90 -> CBZ（体积省 ~75%）
    TabletQ90,
    /// 极限无损：4x 双通道超分 -> 逐页择小 PNG / 无损 WebP -> CBZ
    TabletLossless,
}

impl OutputProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TabletBalanced => "tablet-balanced",
            Self::TabletQ90 => "tablet-q90",
            Self::TabletLossless => "tablet-lossless",
        }
    }

    pub fn suffix(&self) -> &'static str {
        match self {
            Self::TabletBalanced => "_平板4倍_画面与文字增强无损.cbz",
            Self::TabletQ90 => "_平板4倍_WebP_Q90瘦身.cbz",
            Self::TabletLossless => "_平板4倍_极限无损.cbz",
        }
    }

    pub fn display_label(&self) -> &'static str {
        match self {
            Self::TabletBalanced => "平板默认保真 · 4倍超分 + 文字 · 无损 PNG (CBZ)",
            Self::TabletQ90 => "平板瘦身 · 4倍超分 + 文字 · WebP Q90 省约 75% (CBZ)",
            Self::TabletLossless => "平板极限无损 · 4倍超分 + 文字 · 最小无损 (CBZ)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceKind {
    Auto,
    DirectMl,
    Cuda,
    Cpu,
}

impl DeviceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectMl => "directml",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnhanceConfig {
    pub det_min_short: u32,
    pub det_min_long: u32,
    pub det_max_aspect: f32,
    pub det_white_min: f32,
    pub det_dark_min: f32,
    pub det_dark_max: f32,
    pub det_white_level: u8,
    pub det_dark_level: u8,
    pub det_white_p90_min: u8,
    pub det_score_min: f32,
    pub det_split_hollow: bool,
    pub pad_left: u32,
    pub pad_top: u32,
    pub pad_right: u32,
    pub pad_bottom: u32,
    pub feather_px: f32,
    pub morph_close_halo: bool,
    pub text_short_side: u32,
    pub preserve_large_text: bool,
    pub text_bucket_step: u32,
    pub text_edge_percent: u32,
    pub inverted_text_enable: bool,
    pub text_enable: bool,
    pub output_scale: u32,
    pub art_tile: usize,
    pub art_pad: usize,
    pub text_tile: usize,
    pub text_pad: usize,
    pub device: DeviceKind,
}

impl Default for EnhanceConfig {
    fn default() -> Self {
        Self {
            det_min_short: 12,
            det_min_long: 20,
            det_max_aspect: 35.0,
            det_white_min: 0.34,
            det_dark_min: 0.03,
            det_dark_max: 0.52,
            det_white_level: 215,
            det_dark_level: 105,
            det_white_p90_min: 235,
            det_score_min: 0.50,
            det_split_hollow: true,
            pad_left: 3,
            pad_top: 3,
            pad_right: 4,
            pad_bottom: 4,
            feather_px: 1.25,
            morph_close_halo: true,
            text_short_side: 64,
            preserve_large_text: true,
            text_bucket_step: 32,
            text_edge_percent: 55,
            inverted_text_enable: true,
            text_enable: true,
            output_scale: 4,
            art_tile: ART_TILE,
            art_pad: ART_PAD,
            text_tile: TEXT_TILE,
            text_pad: TEXT_PAD,
            device: DeviceKind::Auto,
        }
    }
}
