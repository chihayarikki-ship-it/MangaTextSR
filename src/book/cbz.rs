//! 纯 Rust CBZ 漫画只读解包器（自然排序 + ComicInfo.xml 元数据继承）。

use crate::book::{BookError, BookInfo, PageRef, SourceBook, probe_image};
use std::cmp::Ordering;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use zip::ZipArchive;

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "gif", "bmp"];

pub struct CbzBook {
    path: PathBuf,
    info: BookInfo,
    pages: Vec<PageRef>,
}

impl CbzBook {
    pub fn open(path: &Path, enhancement: bool, text_enable: bool) -> Result<Self, BookError> {
        if !path.is_file() {
            return Err(BookError::Io(format!("找不到输入文件：{}", path.display())));
        }
        if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) == 0 {
            return Err(BookError::Unsupported(format!(
                "文件是 0 字节（空文件）：{}",
                path.display()
            )));
        }
        let file = File::open(path).map_err(|e| BookError::Io(format!("打开 CBZ 失败：{e}")))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| BookError::Unsupported(format!("无法打开 CBZ（压缩包损坏）：{e}")))?;

        let mut title = String::new();
        let mut writer = String::new();
        let mut language = String::new();
        let mut direction = String::new();
        let mut comic_info_name: Option<String> = None;
        let mut members = Vec::<String>::new();

        for i in 0..archive.len() {
            let Ok(entry) = archive.by_index(i) else {
                continue;
            };
            if entry.is_dir() {
                continue;
            }
            let name = entry.name().to_string();
            let p = Path::new(&name);
            let skip = p.components().any(|c| {
                let s = c.as_os_str().to_string_lossy();
                s == "__MACOSX" || s.starts_with('.')
            });
            if skip {
                continue;
            }
            if p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.eq_ignore_ascii_case("comicinfo.xml"))
                .unwrap_or(false)
            {
                if comic_info_name.is_none() {
                    comic_info_name = Some(name);
                }
                continue;
            }
            if p.extension()
                .and_then(|e| e.to_str())
                .map(|s| IMAGE_EXTS.contains(&s.to_ascii_lowercase().as_str()))
                .unwrap_or(false)
            {
                members.push(name);
            }
        }

        if let Some(ci) = comic_info_name {
            if let Ok(mut entry) = archive.by_name(&ci) {
                let mut xml = String::new();
                if entry.read_to_string(&mut xml).is_ok() {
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
            }
        }

        members.sort_by(|a, b| natural_cmp(a, b));
        if members.is_empty() {
            return Err(BookError::Unsupported(format!(
                "这本 CBZ 里没有可增强的图片页：{}",
                path.display()
            )));
        }

        let mut pages = Vec::with_capacity(members.len());
        for (i, member) in members.iter().enumerate() {
            let idx = i + 1;
            let mut entry = archive
                .by_name(member)
                .map_err(|e| BookError::Unsupported(format!("读取 CBZ 图片失败：{e}")))?;
            let mut bytes = Vec::with_capacity(entry.size() as usize);
            entry
                .read_to_end(&mut bytes)
                .map_err(|e| BookError::Io(format!("读取 CBZ 数据失败：{e}")))?;
            let (size, fmt_name) = probe_image(&bytes, idx, member, enhancement, text_enable)?;
            pages.push(PageRef {
                index: idx,
                id: format!("cbz-{idx:04}"),
                location: member.clone(),
                size,
                format: fmt_name,
            });
        }

        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("CBZ")
            .to_string();

        let fmt_label = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| s == "zip")
            .unwrap_or_else(|| "cbz".into());

        Ok(CbzBook {
            path: path.to_path_buf(),
            info: BookInfo {
                path: path.to_path_buf(),
                pages: pages.len(),
                title: if title.is_empty() {
                    fallback_title
                } else {
                    title
                },
                authors: writer,
                language,
                reading_direction: direction,
                format: fmt_label,
            },
            pages,
        })
    }
}

impl SourceBook for CbzBook {
    fn info(&self) -> &BookInfo {
        &self.info
    }

    fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    fn page_bytes(&self, page: &PageRef) -> Result<Vec<u8>, BookError> {
        let file = File::open(&self.path)
            .map_err(|e| BookError::Io(format!("读取 CBZ 失败：{e}")))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| BookError::Unsupported(format!("打开 CBZ 失败：{e}")))?;
        let mut entry = archive
            .by_name(&page.location)
            .map_err(|e| BookError::Unsupported(format!("读取 CBZ 条目失败：{e}")))?;
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry
            .read_to_end(&mut bytes)
            .map_err(|e| BookError::Io(format!("读取 CBZ 字节失败：{e}")))?;
        Ok(bytes)
    }
}

pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ia = a.chars().peekable();
    let mut ib = b.chars().peekable();
    loop {
        match (ia.peek(), ib.peek()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&ca), Some(&cb)) if ca.is_ascii_digit() && cb.is_ascii_digit() => {
                let mut na = String::new();
                while let Some(&c) = ia.peek() {
                    if c.is_ascii_digit() {
                        na.push(c);
                        ia.next();
                    } else {
                        break;
                    }
                }
                let mut nb = String::new();
                while let Some(&c) = ib.peek() {
                    if c.is_ascii_digit() {
                        nb.push(c);
                        ib.next();
                    } else {
                        break;
                    }
                }
                let va = na.trim_start_matches('0');
                let vb = nb.trim_start_matches('0');
                let ord = va.len().cmp(&vb.len()).then_with(|| va.cmp(vb));
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            (Some(_), Some(_)) => {
                let ca = ia.next().unwrap().to_lowercase().next().unwrap_or('\0');
                let cb = ib.next().unwrap().to_lowercase().next().unwrap_or('\0');
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
        }
    }
}
