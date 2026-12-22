//! 纯 Rust 散图文件夹漫画只读源书（自然排序 + 可选 ComicInfo.xml 元数据继承）。

use crate::book::cbz::natural_cmp;
use crate::book::{BookError, BookInfo, PageRef, SourceBook, probe_image};
use crate::paths;
use std::fs;
use std::path::{Path, PathBuf};

pub struct DirBook {
    dir: PathBuf,
    info: BookInfo,
    pages: Vec<PageRef>,
}

/// 列出目录本层所有有效漫画图片文件名（已自然排序，忽略隐藏文件）
pub fn list_sorted_image_files(dir: &Path) -> Result<Vec<PathBuf>, BookError> {
    let rd = fs::read_dir(dir)
        .map_err(|e| BookError::Io(format!("读取散图目录失败（{}）：{e}", dir.display())))?;
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if paths::is_supported_image(&p) {
            files.push(p);
        }
    }
    files.sort_by(|a, b| {
        let na = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let nb = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
        natural_cmp(na, nb)
    });
    Ok(files)
}

impl DirBook {
    pub fn open(dir: &Path, enhancement: bool, text_enable: bool) -> Result<Self, BookError> {
        if !dir.is_dir() {
            return Err(BookError::Io(format!("找不到输入目录：{}", dir.display())));
        }
        let files = list_sorted_image_files(dir)?;
        if files.is_empty() {
            return Err(BookError::Unsupported(format!(
                "目录里没有可增强的图片页：{}",
                dir.display()
            )));
        }

        let mut title = String::new();
        let mut writer = String::new();
        let mut language = String::new();
        let mut direction = String::new();

        // 可选继承目录本层的 ComicInfo.xml
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|s| s.eq_ignore_ascii_case("comicinfo.xml"))
                        .unwrap_or(false)
                {
                    if let Ok(xml) = fs::read_to_string(&p) {
                        if let Ok(doc) = roxmltree::Document::parse(&xml) {
                            for node in doc.root_element().children() {
                                if !node.is_element() {
                                    continue;
                                }
                                let text = node.text().unwrap_or("").trim();
                                if text.is_empty() {
                                    continue;
                                }
                                match node.tag_name().name().to_ascii_lowercase().as_str() {
                                    "title" => title = text.to_string(),
                                    "writer" => writer = text.to_string(),
                                    "languageiso" => language = text.to_string(),
                                    "manga" => {
                                        let low = text.to_ascii_lowercase();
                                        if low.contains("righttoleft") || low == "yes" {
                                            direction = "rtl".into();
                                        } else if low == "no" {
                                            direction = "ltr".into();
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }

        let mut pages = Vec::with_capacity(files.len());
        for (i, file_path) in files.iter().enumerate() {
            let idx = i + 1;
            let file_name = file_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("page")
                .to_string();
            let bytes = fs::read(file_path).map_err(|e| {
                BookError::Io(format!("读取散图失败（{}）：{e}", file_path.display()))
            })?;
            let (size, fmt_name) = probe_image(&bytes, idx, &file_name, enhancement, text_enable)?;
            pages.push(PageRef {
                index: idx,
                id: format!("dir-{idx:04}"),
                location: file_name,
                size,
                format: fmt_name,
            });
        }

        let fallback_title = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("MangaDir")
            .to_string();

        Ok(Self {
            dir: dir.to_path_buf(),
            info: BookInfo {
                path: dir.to_path_buf(),
                pages: pages.len(),
                title: if title.is_empty() {
                    fallback_title
                } else {
                    title
                },
                authors: writer,
                language,
                reading_direction: if direction.is_empty() {
                    "rtl".into()
                } else {
                    direction
                },
                format: "dir".into(),
            },
            pages,
        })
    }
}

impl SourceBook for DirBook {
    fn info(&self) -> &BookInfo {
        &self.info
    }

    fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    fn page_bytes(&self, page: &PageRef) -> Result<Vec<u8>, BookError> {
        let p = self.dir.join(&page.location);
        fs::read(&p).map_err(|e| BookError::Io(format!("读取散图失败（{}）：{e}", p.display())))
    }
}
