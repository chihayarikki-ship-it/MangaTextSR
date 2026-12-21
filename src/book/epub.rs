//! 纯 Rust EPUB 漫画只读解包器（zip + roxmltree + HTML 图片正则/标签提取）。

use crate::book::{BookError, BookInfo, PageRef, SourceBook, probe_image};
use percent_encoding::percent_decode_str;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use zip::ZipArchive;

const FONT_OBFUSCATION_ALGS: &[&str] = &[
    "http://www.idpf.org/2008/embedding",
    "http://ns.adobe.com/pdf/enc#RC",
];
const MAX_XML_BYTES: u64 = 2 * 1024 * 1024;
const MAX_HTML_BYTES: u64 = 4 * 1024 * 1024;

pub struct EpubBook {
    path: PathBuf,
    info: BookInfo,
    pages: Vec<PageRef>,
}

impl EpubBook {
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
        let file = File::open(path).map_err(|e| BookError::Io(format!("打开 EPUB 失败：{e}")))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| BookError::Unsupported(format!("无法打开 EPUB（压缩包损坏）：{e}")))?;

        let names: HashSet<String> = (0..archive.len())
            .filter_map(|i| archive.by_index(i).ok().map(|f| f.name().to_string()))
            .collect();

        // 1. DRM 检测
        if names.contains("META-INF/encryption.xml") {
            let xml = read_zip_string(&mut archive, "META-INF/encryption.xml", MAX_XML_BYTES)?;
            let doc = roxmltree::Document::parse(&xml).map_err(|_| {
                BookError::Unsupported("这本 EPUB 包含加密清单，无法确认是否受 DRM 保护。".into())
            })?;
            for node in doc.descendants() {
                if node.tag_name().name() == "EncryptedData" {
                    let alg = node
                        .descendants()
                        .find(|n| n.tag_name().name() == "EncryptionMethod")
                        .and_then(|n| n.attribute("Algorithm"))
                        .unwrap_or("");
                    if !FONT_OBFUSCATION_ALGS.contains(&alg) {
                        return Err(BookError::Unsupported(
                            "这本 EPUB 受 DRM 加密保护，无法读取。".into(),
                        ));
                    }
                }
            }
        }

        // 2. 找 OPF 路径
        let opf_path = find_opf_path(&mut archive, &names)?;
        let opf_dir = parent_posix(&opf_path);
        let opf_xml = read_zip_string(&mut archive, &opf_path, MAX_XML_BYTES)?;
        let opf_doc = roxmltree::Document::parse(&opf_xml)
            .map_err(|e| BookError::Unsupported(format!("解析 EPUB 清单失败：{e}")))?;

        let mut title = String::new();
        let mut authors = Vec::<String>::new();
        let mut language = String::new();
        let mut fixed_layout = false;
        let mut direction = String::new();
        let mut manifest: HashMap<String, (String, String)> = HashMap::new();
        let mut spine_ids = Vec::<String>::new();

        for node in opf_doc.descendants() {
            match node.tag_name().name().to_ascii_lowercase().as_str() {
                "title" if title.is_empty() => {
                    if let Some(t) = node.text().map(str::trim).filter(|s| !s.is_empty()) {
                        title = t.to_string();
                    }
                }
                "creator" => {
                    if let Some(a) = node.text().map(str::trim).filter(|s| !s.is_empty()) {
                        authors.push(a.to_string());
                    }
                }
                "language" if language.is_empty() => {
                    if let Some(l) = node.text().map(str::trim).filter(|s| !s.is_empty()) {
                        language = l.to_string();
                    }
                }
                "meta" => {
                    let prop = node
                        .attribute("property")
                        .or_else(|| node.attribute("name"))
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let val = node
                        .text()
                        .or_else(|| node.attribute("content"))
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if (prop == "rendition:layout" && val == "pre-paginated")
                        || (prop == "fixed-layout" && val == "true")
                    {
                        fixed_layout = true;
                    } else if prop == "primary-writing-mode" && direction.is_empty() {
                        if val.contains("rl") {
                            direction = "rtl".into();
                        } else if val.contains("lr") {
                            direction = "ltr".into();
                        }
                    }
                }
                "item" => {
                    if let (Some(id), Some(href)) = (node.attribute("id"), node.attribute("href")) {
                        let mtype = node
                            .attribute("media-type")
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if let Some(resolved) = resolve_zip_path(&opf_dir, href) {
                            manifest.insert(id.to_string(), (resolved, mtype));
                        }
                    }
                }
                "spine" => {
                    let ppd = node
                        .attribute("page-progression-direction")
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if ppd == "rtl" || ppd == "ltr" {
                        direction = ppd;
                    }
                }
                "itemref" => {
                    if let Some(idref) = node.attribute("idref") {
                        spine_ids.push(idref.to_string());
                    }
                }
                _ => {}
            }
        }

        // 3. 按 spine 提取图片页序
        let mut page_entries = Vec::<String>::new();
        let mut total_text_chars = 0usize;
        for idref in &spine_ids {
            let Some((target, mtype)) = manifest.get(idref) else {
                continue;
            };
            if !names.contains(target) {
                continue;
            }
            if mtype.starts_with("image/") {
                page_entries.push(target.clone());
                continue;
            }
            let low = target.to_ascii_lowercase();
            if mtype == "application/xhtml+xml"
                || mtype == "text/html"
                || low.ends_with(".xhtml")
                || low.ends_with(".html")
                || low.ends_with(".htm")
            {
                if let Ok(html) = read_zip_string(&mut archive, target, MAX_HTML_BYTES) {
                    let (imgs, chars) = extract_html_images(&html, &parent_posix(target), &names);
                    total_text_chars += chars;
                    page_entries.extend(imgs);
                }
            }
        }

        if page_entries.is_empty() && fixed_layout {
            for (resolved, mtype) in manifest.values() {
                if mtype.starts_with("image/") && names.contains(resolved) {
                    page_entries.push(resolved.clone());
                }
            }
        }

        if page_entries.is_empty() {
            return Err(BookError::Reflowable(
                "这本 EPUB 没有漫画页图，属于纯文字书。".into(),
            ));
        }
        if !fixed_layout {
            if page_entries.len() < 3 && total_text_chars > 1500 {
                return Err(BookError::Reflowable(
                    "这本 EPUB 是带少量插图的可重排文字书，不适合整页漫画增强。".into(),
                ));
            }
            if total_text_chars / page_entries.len().max(1) > 600 {
                return Err(BookError::Reflowable(
                    "这本 EPUB 正文以可重排文字为主，不适合整页漫画增强。".into(),
                ));
            }
        }

        let mut pages = Vec::with_capacity(page_entries.len());
        for (i, member) in page_entries.iter().enumerate() {
            let idx = i + 1;
            let bytes = read_zip_bytes(&mut archive, member)?;
            let (size, fmt_name) = probe_image(&bytes, idx, member, enhancement, text_enable)?;
            pages.push(PageRef {
                index: idx,
                id: format!("epub-{idx:04}"),
                location: member.clone(),
                size,
                format: fmt_name,
            });
        }

        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("EPUB")
            .to_string();

        Ok(EpubBook {
            path: path.to_path_buf(),
            info: BookInfo {
                path: path.to_path_buf(),
                pages: pages.len(),
                title: if title.is_empty() { fallback_title } else { title },
                authors: authors.join("、"),
                language,
                reading_direction: direction,
                format: "epub".into(),
            },
            pages,
        })
    }
}

impl SourceBook for EpubBook {
    fn info(&self) -> &BookInfo {
        &self.info
    }

    fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    fn page_bytes(&self, page: &PageRef) -> Result<Vec<u8>, BookError> {
        let file = File::open(&self.path)
            .map_err(|e| BookError::Io(format!("读取 EPUB 失败：{e}")))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| BookError::Unsupported(format!("打开 EPUB 失败：{e}")))?;
        read_zip_bytes(&mut archive, &page.location)
    }
}

fn find_opf_path(
    archive: &mut ZipArchive<File>,
    names: &HashSet<String>,
) -> Result<String, BookError> {
    if names.contains("META-INF/container.xml") {
        if let Ok(xml) = read_zip_string(archive, "META-INF/container.xml", MAX_XML_BYTES) {
            if let Ok(doc) = roxmltree::Document::parse(&xml) {
                for node in doc.descendants() {
                    if node.tag_name().name() == "rootfile" {
                        if let Some(full) = node.attribute("full-path") {
                            if names.contains(full) {
                                return Ok(full.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    let mut opfs: Vec<&String> = names
        .iter()
        .filter(|n| n.to_ascii_lowercase().ends_with(".opf"))
        .collect();
    opfs.sort();
    opfs.first()
        .map(|s| (*s).clone())
        .ok_or_else(|| BookError::Unsupported("这本 EPUB 缺少 OPF 目录清单。".into()))
}

fn read_zip_bytes(archive: &mut ZipArchive<File>, name: &str) -> Result<Vec<u8>, BookError> {
    let mut entry = archive
        .by_name(name)
        .map_err(|e| BookError::Unsupported(format!("读取 EPUB 条目 {name} 失败：{e}")))?;
    let mut buf = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut buf)
        .map_err(|e| BookError::Io(format!("读取 EPUB 数据失败：{e}")))?;
    Ok(buf)
}

fn read_zip_string(
    archive: &mut ZipArchive<File>,
    name: &str,
    max_bytes: u64,
) -> Result<String, BookError> {
    let mut entry = archive
        .by_name(name)
        .map_err(|e| BookError::Unsupported(format!("读取 EPUB 条目 {name} 失败：{e}")))?;
    if entry.size() > max_bytes {
        return Err(BookError::Unsupported(format!("EPUB 文本条目过大：{name}")));
    }
    let mut buf = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut buf)
        .map_err(|e| BookError::Io(format!("读取 EPUB 文本失败：{e}")))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parent_posix(path: &str) -> String {
    match path.rsplit_once('/') {
        Some((dir, _)) => dir.to_string(),
        None => String::new(),
    }
}

fn resolve_zip_path(base_dir: &str, href: &str) -> Option<String> {
    let no_frag = href.split('#').next()?.split('?').next()?.trim();
    if no_frag.is_empty() || no_frag.contains("://") || no_frag.starts_with("data:") {
        return None;
    }
    let decoded = percent_decode_str(no_frag).decode_utf8_lossy();
    let combined = if base_dir.is_empty() {
        decoded.into_owned()
    } else {
        format!("{base_dir}/{decoded}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn extract_html_images(
    html: &str,
    base_dir: &str,
    names: &HashSet<String>,
) -> (Vec<String>, usize) {
    static IMG_TAG_RE: OnceLock<Regex> = OnceLock::new();
    static ATTR_RE: OnceLock<Regex> = OnceLock::new();
    static STRIP_RE: OnceLock<Regex> = OnceLock::new();
    static NOISE_RE: OnceLock<Regex> = OnceLock::new();

    let img_tag_re = IMG_TAG_RE.get_or_init(|| Regex::new(r"(?is)<(?:img|image)\b[^>]*>").unwrap());
    let attr_re = ATTR_RE.get_or_init(|| {
        Regex::new(r#"(?i)(?:src|xlink:href|href)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))"#).unwrap()
    });
    let noise_re = NOISE_RE.get_or_init(|| {
        Regex::new(r"(?is)<(?:script|style|title)\b[^>]*>.*?</(?:script|style|title)>").unwrap()
    });
    let strip_re = STRIP_RE.get_or_init(|| Regex::new(r"(?s)<[^>]+>").unwrap());

    let mut images = Vec::new();
    for m in img_tag_re.find_iter(html) {
        let tag = m.as_str();
        if let Some(cap) = attr_re.captures(tag) {
            let href = cap
                .get(1)
                .or_else(|| cap.get(2))
                .or_else(|| cap.get(3))
                .map(|v| v.as_str())
                .unwrap_or("");
            if let Some(resolved) = resolve_zip_path(base_dir, href) {
                if names.contains(&resolved) && !images.contains(&resolved) {
                    images.push(resolved);
                }
            }
        }
    }

    let cleaned = noise_re.replace_all(html, "");
    let plain = strip_re.replace_all(&cleaned, "");
    let text_chars = plain.chars().filter(|c| !c.is_whitespace()).count();
    (images, text_chars)
}
