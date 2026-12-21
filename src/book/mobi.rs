//! 纯 Rust MOBI / AZW3 (KF8 / Dual-MOBI) 漫画只读解包器。

use crate::book::{BookError, BookInfo, PageRef, SourceBook, probe_image};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

const NON_IMAGE_MAGICS: &[&[u8]] = &[
    b"FLIS",
    b"FCIS",
    b"BOUNDARY",
    b"SRCS",
    b"DATP",
    b"FDST",
    b"INDX",
    b"FONT",
    b"RESC",
    b"AUDI",
    b"VIDE",
    b"CONT",
    b"\xe9\x8e\r\n",
];

pub struct MobiBook {
    info: BookInfo,
    pages: Vec<PageRef>,
    payloads: HashMap<String, Vec<u8>>,
}

struct MobiHeader {
    compression: u16,
    text_length: u32,
    text_rec_count: u16,
    title: String,
    authors: Vec<String>,
    language: String,
    direction: String,
    fixed_layout: bool,
    first_image_index: Option<usize>,
    cover_offset: Option<usize>,
    thumb_offset: Option<usize>,
    kf8_boundary: Option<usize>,
    extra_flags: u32,
}

impl MobiBook {
    pub fn open(path: &Path, enhancement: bool, text_enable: bool) -> Result<Self, BookError> {
        if !path.is_file() {
            return Err(BookError::Io(format!("找不到输入文件：{}", path.display())));
        }
        let raw = std::fs::read(path)
            .map_err(|e| BookError::Io(format!("读取 MOBI/AZW3 失败：{e}")))?;
        if raw.len() < 78 {
            return Err(BookError::Unsupported(format!(
                "不是有效的 MOBI/AZW3 文件：{}",
                path.display()
            )));
        }
        if &raw[60..64] != b"BOOK" || &raw[64..68] != b"MOBI" {
            return Err(BookError::Unsupported(format!(
                "不支持的 PalmDB 类型（需要 BOOK/MOBI）：{}",
                path.display()
            )));
        }
        let num_records = u16::from_be_bytes([raw[76], raw[77]]) as usize;
        if num_records < 2 || 78 + num_records * 8 > raw.len() {
            return Err(BookError::Unsupported("MOBI/AZW3 记录索引表损坏。".into()));
        }

        let mut offsets = Vec::with_capacity(num_records + 1);
        for i in 0..num_records {
            let p = 78 + i * 8;
            offsets.push(u32::from_be_bytes(raw[p..p + 4].try_into().unwrap()) as usize);
        }
        offsets.push(raw.len());

        let rec = |idx: usize| -> &[u8] {
            let s = offsets[idx];
            let e = offsets[idx + 1];
            if s <= e && e <= raw.len() {
                &raw[s..e]
            } else {
                &[]
            }
        };

        let mut meta = parse_header_record(rec(0))?;
        let mut text_base = 1usize;

        if let Some(b_idx) = meta.kf8_boundary {
            if b_idx > 0 && b_idx + 1 < num_records && rec(b_idx).starts_with(b"BOUNDARY") {
                let kf8 = parse_header_record(rec(b_idx + 1))?;
                if !kf8.title.is_empty() {
                    meta.title = kf8.title;
                }
                if !kf8.authors.is_empty() {
                    meta.authors = kf8.authors;
                }
                if !kf8.language.is_empty() {
                    meta.language = kf8.language;
                }
                if !kf8.direction.is_empty() {
                    meta.direction = kf8.direction;
                }
                if kf8.fixed_layout {
                    meta.fixed_layout = true;
                }
                if kf8.cover_offset.is_some() {
                    meta.cover_offset = kf8.cover_offset;
                }
                if kf8.thumb_offset.is_some() {
                    meta.thumb_offset = kf8.thumb_offset;
                }
                if meta.first_image_index.is_none() && kf8.first_image_index.is_some() {
                    meta.first_image_index = kf8.first_image_index;
                }
                if matches!(kf8.compression, 1 | 2) {
                    meta.compression = kf8.compression;
                    meta.text_rec_count = kf8.text_rec_count;
                    meta.text_length = kf8.text_length;
                    meta.extra_flags = kf8.extra_flags;
                    text_base = b_idx + 2;
                }
            }
        }

        let first_img = meta
            .first_image_index
            .filter(|&v| v > 0 && v < num_records)
            .unwrap_or_else(|| (text_base + (meta.text_rec_count as usize).max(1)).min(num_records));

        let mut images_by_idx: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut ordered_indices: Vec<usize> = Vec::new();
        for r_idx in first_img..num_records {
            if let Some(payload) = extract_image_payload(rec(r_idx)) {
                let img_idx = r_idx - first_img;
                images_by_idx.insert(img_idx, payload.to_vec());
                ordered_indices.push(img_idx);
            }
        }

        if let Some(thumb) = meta.thumb_offset {
            if images_by_idx.len() > 1 && images_by_idx.remove(&thumb).is_some() {
                ordered_indices.retain(|&v| v != thumb);
            }
        }

        let mut html_order = Vec::<usize>::new();
        let mut text_chars = 0usize;

        if matches!(meta.compression, 1 | 2) {
            let mut html_bytes = Vec::<u8>::new();
            for k in 0..(meta.text_rec_count as usize) {
                if text_base + k >= num_records || html_bytes.len() >= 2 * 1024 * 1024 {
                    break;
                }
                let trimmed = strip_trailing_entries(rec(text_base + k), meta.extra_flags);
                if meta.compression == 2 {
                    html_bytes.extend_from_slice(&palmdoc_decompress(trimmed));
                } else {
                    html_bytes.extend_from_slice(trimmed);
                }
            }
            let html = String::from_utf8_lossy(&html_bytes);
            static IMG_REF_RE: OnceLock<Regex> = OnceLock::new();
            static TAG_RE: OnceLock<Regex> = OnceLock::new();
            let img_re = IMG_REF_RE.get_or_init(|| {
                Regex::new(
                    r#"(?i)(?:recindex|mediarecindex)\s*=\s*["']?(\d+)["']?|kindle:embed:([0-9a-fA-F]+)"#,
                )
                .unwrap()
            });
            let tag_re = TAG_RE.get_or_init(|| Regex::new(r"(?s)<[^>]+>").unwrap());

            let mut seen = HashSet::new();
            for cap in img_re.captures_iter(&html) {
                let idx0_opt = if let Some(m) = cap.get(1) {
                    m.as_str().parse::<usize>().ok().and_then(|v| v.checked_sub(1))
                } else if let Some(m) = cap.get(2) {
                    usize::from_str_radix(m.as_str(), 16)
                        .ok()
                        .and_then(|v| v.checked_sub(1))
                } else {
                    None
                };
                if let Some(idx0) = idx0_opt {
                    if images_by_idx.contains_key(&idx0) && seen.insert(idx0) {
                        html_order.push(idx0);
                    }
                }
            }
            let plain = tag_re.replace_all(&html, "");
            text_chars = plain.chars().filter(|c| !c.is_whitespace()).count();
        } else if !meta.fixed_layout && meta.text_length > 20_000 {
            if images_by_idx.is_empty()
                || (meta.text_length as usize) / images_by_idx.len().max(1) > 4000
            {
                return Err(BookError::Reflowable(
                    "这本 MOBI/AZW3 正文为可重排文字书，不适合整页漫画增强。".into(),
                ));
            }
        }

        if images_by_idx.is_empty() {
            return Err(BookError::Reflowable(
                "这本 MOBI/AZW3 没有漫画页图，属于纯文字书。".into(),
            ));
        }
        if !meta.fixed_layout && matches!(meta.compression, 1 | 2) {
            if images_by_idx.len() < 3 && text_chars > 1500 {
                return Err(BookError::Reflowable(
                    "这本 MOBI/AZW3 是带少量插图的可重排文字书，不适合整页漫画增强。".into(),
                ));
            }
            if text_chars / images_by_idx.len().max(1) > 600 {
                return Err(BookError::Reflowable(
                    "这本 MOBI/AZW3 正文以可重排文字为主，不适合整页漫画增强。".into(),
                ));
            }
        }

        let mut final_indices = if !html_order.is_empty()
            && html_order.len() >= (ordered_indices.len() / 2).max(1)
        {
            let mut v = html_order;
            if let Some(cov) = meta.cover_offset {
                if images_by_idx.contains_key(&cov) && !v.contains(&cov) {
                    v.insert(0, cov);
                }
            }
            v
        } else {
            let mut v = ordered_indices;
            if let Some(cov) = meta.cover_offset {
                if let Some(pos) = v.iter().position(|&x| x == cov) {
                    v.remove(pos);
                    v.insert(0, cov);
                }
            }
            v
        };
        final_indices.retain(|idx| images_by_idx.contains_key(idx));

        let mut pages = Vec::with_capacity(final_indices.len());
        let mut payloads = HashMap::with_capacity(final_indices.len());
        for (i, img_idx) in final_indices.into_iter().enumerate() {
            let pos = i + 1;
            let bytes = images_by_idx.remove(&img_idx).unwrap();
            let loc = format!("mobi-img-{img_idx:04}");
            let (size, fmt_name) = probe_image(&bytes, pos, &loc, enhancement, text_enable)?;
            pages.push(PageRef {
                index: pos,
                id: loc.clone(),
                location: loc.clone(),
                size,
                format: fmt_name,
            });
            payloads.insert(loc, bytes);
        }

        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("MOBI")
            .to_string();
        let fmt_label = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("mobi")
            .to_ascii_lowercase();

        Ok(MobiBook {
            info: BookInfo {
                path: path.to_path_buf(),
                pages: pages.len(),
                title: if meta.title.is_empty() {
                    fallback_title
                } else {
                    meta.title
                },
                authors: meta.authors.join("、"),
                language: meta.language,
                reading_direction: meta.direction,
                format: fmt_label,
            },
            pages,
            payloads,
        })
    }
}

impl SourceBook for MobiBook {
    fn info(&self) -> &BookInfo {
        &self.info
    }

    fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    fn page_bytes(&self, page: &PageRef) -> Result<Vec<u8>, BookError> {
        self.payloads
            .get(&page.location)
            .cloned()
            .ok_or_else(|| BookError::Unsupported(format!("缺少第 {} 页图像数据", page.index)))
    }
}

fn parse_header_record(rec0: &[u8]) -> Result<MobiHeader, BookError> {
    if rec0.len() < 16 {
        return Err(BookError::Unsupported("MOBI/AZW3 头部损坏。".into()));
    }
    let compression = u16::from_be_bytes([rec0[0], rec0[1]]);
    let text_length = u32::from_be_bytes(rec0[4..8].try_into().unwrap());
    let text_rec_count = u16::from_be_bytes([rec0[8], rec0[9]]);
    let encryption = u16::from_be_bytes([rec0[12], rec0[13]]);
    if encryption != 0 {
        return Err(BookError::Unsupported(
            "这本 MOBI/AZW3 受 DRM 加密保护，无法读取。".into(),
        ));
    }

    let mut hdr = MobiHeader {
        compression,
        text_length,
        text_rec_count,
        title: String::new(),
        authors: Vec::new(),
        language: String::new(),
        direction: String::new(),
        fixed_layout: false,
        first_image_index: None,
        cover_offset: None,
        thumb_offset: None,
        kf8_boundary: None,
        extra_flags: 0,
    };

    if rec0.len() < 32 || &rec0[16..20] != b"MOBI" {
        return Ok(hdr);
    }
    let hdr_len = u32::from_be_bytes(rec0[20..24].try_into().unwrap()) as usize;
    if rec0.len() >= 92 {
        let fn_off = u32::from_be_bytes(rec0[84..88].try_into().unwrap()) as usize;
        let fn_len = u32::from_be_bytes(rec0[88..92].try_into().unwrap()) as usize;
        if fn_len > 0 && fn_off + fn_len <= rec0.len() {
            hdr.title = String::from_utf8_lossy(&rec0[fn_off..fn_off + fn_len])
                .trim_matches(['\0', ' '])
                .to_string();
        }
    }
    if rec0.len() >= 112 {
        let first_img = u32::from_be_bytes(rec0[108..112].try_into().unwrap());
        if first_img != u32::MAX {
            hdr.first_image_index = Some(first_img as usize);
        }
    }
    if hdr_len >= 228 && rec0.len() >= 244 {
        hdr.extra_flags = u32::from_be_bytes(rec0[240..244].try_into().unwrap());
    }
    let exth_flags = if rec0.len() >= 132 {
        u32::from_be_bytes(rec0[128..132].try_into().unwrap())
    } else {
        0
    };
    let exth_off = 16 + hdr_len;
    if (exth_flags & 0x40) != 0
        && exth_off + 12 <= rec0.len()
        && &rec0[exth_off..exth_off + 4] == b"EXTH"
    {
        let rec_count =
            u32::from_be_bytes(rec0[exth_off + 8..exth_off + 12].try_into().unwrap()) as usize;
        let mut pos = exth_off + 12;
        for _ in 0..rec_count {
            if pos + 8 > rec0.len() {
                break;
            }
            let rtype = u32::from_be_bytes(rec0[pos..pos + 4].try_into().unwrap());
            let rlen = u32::from_be_bytes(rec0[pos + 4..pos + 8].try_into().unwrap()) as usize;
            if rlen < 8 || pos + rlen > rec0.len() {
                break;
            }
            let val = &rec0[pos + 8..pos + rlen];
            pos += rlen;
            match rtype {
                100 => {
                    let s = String::from_utf8_lossy(val)
                        .trim_matches(['\0', ' '])
                        .to_string();
                    if !s.is_empty() {
                        hdr.authors.push(s);
                    }
                }
                121 if val.len() == 4 => {
                    let b = u32::from_be_bytes(val.try_into().unwrap());
                    if b != u32::MAX {
                        hdr.kf8_boundary = Some(b as usize);
                    }
                }
                201 if val.len() == 4 => {
                    let v = u32::from_be_bytes(val.try_into().unwrap());
                    if v != u32::MAX {
                        hdr.cover_offset = Some(v as usize);
                    }
                }
                202 if val.len() == 4 => {
                    let v = u32::from_be_bytes(val.try_into().unwrap());
                    if v != u32::MAX {
                        hdr.thumb_offset = Some(v as usize);
                    }
                }
                503 => {
                    let s = String::from_utf8_lossy(val)
                        .trim_matches(['\0', ' '])
                        .to_string();
                    if !s.is_empty() {
                        hdr.title = s;
                    }
                }
                524 => {
                    hdr.language = String::from_utf8_lossy(val)
                        .trim_matches(['\0', ' '])
                        .to_string();
                }
                527 => {
                    let d = String::from_utf8_lossy(val).to_ascii_lowercase();
                    if d.contains("rtl") || d.contains("right") {
                        hdr.direction = "rtl".into();
                    } else if d.contains("ltr") || d.contains("left") {
                        hdr.direction = "ltr".into();
                    }
                }
                531 => {
                    if String::from_utf8_lossy(val)
                        .trim_matches(['\0', ' '])
                        .eq_ignore_ascii_case("true")
                    {
                        hdr.fixed_layout = true;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(hdr)
}

fn extract_image_payload(record: &[u8]) -> Option<&[u8]> {
    if record.len() < 16 {
        return None;
    }
    if NON_IMAGE_MAGICS.iter().any(|m| record.starts_with(m)) {
        return None;
    }
    let payload = if record.starts_with(b"CRES") {
        if record.len() <= 16 {
            return None;
        }
        &record[12..]
    } else {
        record
    };
    if payload.starts_with(&[0xFF, 0xD8, 0xFF])
        || payload.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
        || payload.starts_with(b"GIF87a")
        || payload.starts_with(b"GIF89a")
        || (payload.len() >= 12 && &payload[0..4] == b"RIFF" && &payload[8..12] == b"WEBP")
    {
        Some(payload)
    } else {
        None
    }
}

fn strip_trailing_entries(record: &[u8], extra_flags: u32) -> &[u8] {
    if extra_flags == 0 {
        return record;
    }
    let mut buf = record;
    let mut flags = extra_flags >> 1;
    while flags != 0 {
        if (flags & 1) != 0 {
            if buf.is_empty() {
                break;
            }
            let mut size = 0usize;
            let mut shift = 0u32;
            let mut pos = buf.len();
            while pos > 0 && shift < 28 {
                pos -= 1;
                let b = buf[pos];
                size |= ((b & 0x7F) as usize) << shift;
                shift += 7;
                if (b & 0x80) != 0 {
                    break;
                }
            }
            if size > 0 && size <= buf.len() {
                buf = &buf[..buf.len() - size];
            }
        }
        flags >>= 1;
    }
    if (extra_flags & 1) != 0 && !buf.is_empty() {
        let overlap = ((buf[buf.len() - 1] & 0x03) + 1) as usize;
        if overlap <= buf.len() {
            buf = &buf[..buf.len() - overlap];
        }
    }
    buf
}

fn palmdoc_decompress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    let mut i = 0usize;
    while i < data.len() {
        let c = data[i];
        i += 1;
        if c == 0 || (9..=0x7F).contains(&c) {
            out.push(c);
        } else if (1..=8).contains(&c) {
            let end = (i + c as usize).min(data.len());
            out.extend_from_slice(&data[i..end]);
            i = end;
        } else if c >= 0xC0 {
            out.push(0x20);
            out.push(c ^ 0x80);
        } else {
            if i >= data.len() {
                break;
            }
            let pair = ((c as usize) << 8) | (data[i] as usize);
            i += 1;
            let dist = (pair >> 3) & 0x07FF;
            let len = (pair & 0x0007) + 3;
            if dist == 0 || dist > out.len() {
                continue;
            }
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    out
}
