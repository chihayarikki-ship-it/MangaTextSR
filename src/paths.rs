use crate::config::OutputProfile;
use std::path::{Path, PathBuf};

pub const SUPPORTED_INPUT_SUFFIXES: &[&str] = &["kfx", "epub", "mobi", "azw3", "cbz", "zip"];
pub const SUPPORTED_IMAGE_SUFFIXES: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp"];

pub const OUTPUT_SUFFIXES: &[&str] = &[
    "_增强.kfx",
    "_平板4倍FP32_Q90.cbz",
    "_平板4倍FP32_快速无损PNG.cbz",
    "_平板4倍_画面与文字增强无损.cbz",
    "_平板4倍_WebP_Q90瘦身.cbz",
    "_平板4倍_极限无损.cbz",
    "_平板4倍FP32_无损.cbz",
];

pub fn is_supported_input(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| SUPPORTED_INPUT_SUFFIXES.contains(&s.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| SUPPORTED_IMAGE_SUFFIXES.contains(&s.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn looks_like_output(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    OUTPUT_SUFFIXES
        .iter()
        .any(|suf| name.ends_with(&suf.to_ascii_lowercase()))
}

/// 定位工程根（exe 所在目录，若没有 models/ 则向上回溯最多 2 层方便 cargo target/release 运行）
pub fn project_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("MANGATEXTSR_ROOT") {
        let p = PathBuf::from(env_root);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = cur.as_ref() {
                if dir.join("models").is_dir() {
                    return dir.clone();
                }
                cur = dir.parent().map(Path::to_path_buf);
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub fn models_dir() -> PathBuf {
    project_root().join("models")
}

pub fn data_dir() -> PathBuf {
    if let Ok(env_data) = std::env::var("MANGATEXTSR_DATA") {
        let p = PathBuf::from(env_data);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    project_root().join("data")
}

pub fn cache_dir() -> PathBuf {
    data_dir().join("cache")
}

pub fn logs_dir() -> PathBuf {
    data_dir().join("logs")
}

pub fn output_locks_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    base.join("MangaTextSR").join("output-locks")
}

pub fn default_output_dir(source: &Path) -> PathBuf {
    source
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("CBZ")
}

pub fn format_output_dir(folder: &Path) -> PathBuf {
    if folder
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.eq_ignore_ascii_case("cbz"))
        .unwrap_or(false)
    {
        folder.to_path_buf()
    } else {
        folder.join("CBZ")
    }
}

pub fn output_path_for(source: &Path, output_dir: &Path, profile: OutputProfile) -> PathBuf {
    let folder = format_output_dir(output_dir);
    let stem = if source.is_dir() {
        source.file_name().and_then(|s| s.to_str())
    } else {
        source.file_stem().and_then(|s| s.to_str())
    }
    .unwrap_or("manga");
    folder.join(format!("{stem}{}", profile.suffix()))
}
