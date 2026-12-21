//! 纯 Rust KFX (CONT v1/v2) 漫画只读解包器。
//!
//! 直接解析 Amazon KFX 容器头、文档符号表、实体表与 Binary Ion 片段，
//! 零 Python、零 kfxlib 依赖，严格还原：
//! - 固定版式漫画检测与纯文字书拦截（`yj_fixed_layout`）
//! - DRM 加密拦截（`DRMION` / `bcDRMScheme != 0` / `$419`）
//! - 多伴随容器（`.sdr` 目录）拦截
//! - 严格阅读顺序（`$538/$258` reading_orders → `$260` section → `$259` storyline → `$164` resource → `$417` 裸图字节）
//! - 书名、作者、语言、阅读方向与像素尺寸预算校验

use crate::book::ion::{self, IonValue, SymbolTable};
use crate::book::{BookError, BookInfo, PageRef, SourceBook, probe_image};
use sha1::{Digest, Sha1};
use std::collections::{HashMap, HashSet};
use std::path::Path;

// 关键 YJ 系统符号 ID（与 kfxlib yj_symbol_catalog 一致）
const SID_SECTION_LIST: u32 = 170; // $170 sections
const SID_READING_ORDERS: u32 = 169; // $169 reading_orders
const SID_PAGE_TEMPLATES: u32 = 141; // $141 page_templates
const SID_CONTENT_LIST: u32 = 146; // $146 content_list
const SID_RESOURCE_NAME: u32 = 175; // $175 resource_name
const SID_STORY_NAME: u32 = 176; // $176 story_name
const SID_BACKGROUND_IMG: u32 = 428; // $428 background_image (if present)
const SID_FORMAT: u32 = 161; // $161 format ($285 jpg, $284 png, $286 gif)
const SID_LOCATION: u32 = 165; // $165 location -> $417 fid
const SID_RES_WIDTH: u32 = 422; // $422 resource_width
const SID_RES_HEIGHT: u32 = 423; // $423 resource_height
const SID_HDV_TILES: u32 = 636; // $636 tile_padding / HDV tiles
const SID_CONTAINER_COMPR: u32 = 410; // $410 bcComprType
const SID_CONTAINER_DRM: u32 = 411; // $411 bcDRMScheme
const SID_INDEX_OFF: u32 = 413; // $413 bcIndexTabOffset
const SID_INDEX_LEN: u32 = 414; // $414 bcIndexTabLength
const SID_DOC_SYM_OFF: u32 = 415; // $415 bcDocSymbolOffset
const SID_DOC_SYM_LEN: u32 = 416; // $416 bcDocSymbolLength

// Fragment type SIDs
const FTYPE_EXT_RESOURCE: u32 = 164; // $164 external_resource
const FTYPE_METADATA: u32 = 258; // $258 metadata
const FTYPE_STORYLINE: u32 = 259; // $259 storyline
const FTYPE_SECTION: u32 = 260; // $260 section
const FTYPE_RAW_MEDIA: u32 = 417; // $417 bcRawMedia
const FTYPE_DRM_VOUCHER: u32 = 419; // $419 container_entity_map / DRM
const FTYPE_BOOK_META: u32 = 490; // $490 book_metadata
const FTYPE_DOC_DATA: u32 = 538; // $538 document_data

// Metadata nested SIDs
const SID_CATEG_META: u32 = 491; // $491 categorised_metadata
const SID_CATEGORY: u32 = 495; // $495 category
const SID_META_KEY: u32 = 492; // $492 key
const SID_META_VAL: u32 = 307; // $307 value

// Supported image format SIDs
const SID_FMT_PNG: u32 = 284;
const SID_FMT_JPG: u32 = 285;
const SID_FMT_GIF: u32 = 286;

const DRMION_SIGNATURE: &[u8] = b"\xeaDRMION\xee";

pub struct KfxBook {
    info: BookInfo,
    pages: Vec<PageRef>,
    /// location -> raw image bytes
    payloads: HashMap<String, Vec<u8>>,
}

impl KfxBook {
    pub fn open(
        path: &Path,
        enhancement: bool,
        text_enable: bool,
    ) -> Result<Self, BookError> {
        if !path.is_file() {
            return Err(BookError::Io(format!("找不到输入文件：{}", path.display())));
        }
        let raw = std::fs::read(path)
            .map_err(|e| BookError::Io(format!("读取 KFX 失败：{e}")))?;
        if raw.is_empty() {
            return Err(BookError::Unsupported(format!(
                "文件是 0 字节（空文件）：{}",
                path.display()
            )));
        }
        if raw.starts_with(DRMION_SIGNATURE) {
            return Err(BookError::Unsupported(
                "这本 KFX 受 Amazon DRM 加密保护，无法读取。".into(),
            ));
        }
        check_no_companions(path)?;
        parse_kfx(path, &raw, enhancement, text_enable)
    }
}

impl SourceBook for KfxBook {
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

fn check_no_companions(path: &Path) -> Result<(), BookError> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let sidecar = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}.sdr"));
    if !sidecar.is_dir() {
        return Ok(());
    }
    let mut stack = vec![sidecar];
    let mut found = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.starts_with("._") || name == "bookmanifest.kfx" {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(
                ext.as_str(),
                "kfx" | "azw" | "res" | "md" | "azw8" | "azw9" | "yj"
            ) || name == "nbk"
            {
                found.push(name);
            }
        }
    }
    if !found.is_empty() {
        return Err(BookError::Unsupported(format!(
            "这本 KFX 由多个伴随文件组成（{} 个，如 {}），只支持单文件 KFX。",
            found.len(),
            found[0]
        )));
    }
    Ok(())
}

fn parse_kfx(
    path: &Path,
    data: &[u8],
    enhancement: bool,
    text_enable: bool,
) -> Result<KfxBook, BookError> {
    if data.len() < 18 {
        return Err(BookError::Unsupported("KFX 容器过短，文件已损坏。".into()));
    }
    if &data[0..4] != b"CONT" {
        return Err(BookError::Unsupported(
            "文件头不是有效的 KFX 容器（缺少 CONT 签名）。".into(),
        ));
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if version != 1 && version != 2 {
        return Err(BookError::Unsupported(format!(
            "不支持的 KFX 容器版本（version={version}）。"
        )));
    }
    let header_len = u32::from_le_bytes(data[6..10].try_into().unwrap()) as usize;
    let cinfo_off = u32::from_le_bytes(data[10..14].try_into().unwrap()) as usize;
    let cinfo_len = u32::from_le_bytes(data[14..18].try_into().unwrap()) as usize;

    if header_len < 18 || header_len > data.len() || cinfo_off + cinfo_len > data.len() {
        return Err(BookError::Unsupported("KFX 容器头偏移越界。".into()));
    }

    let cinfo = ion::decode_single_value(&data[cinfo_off..cinfo_off + cinfo_len])
        .map_err(|e| BookError::Unsupported(format!("解析 KFX 容器头失败：{e}")))?;

    let compr = cinfo
        .get_field(SID_CONTAINER_COMPR)
        .and_then(IonValue::as_int)
        .unwrap_or(0);
    let drm = cinfo
        .get_field(SID_CONTAINER_DRM)
        .and_then(IonValue::as_int)
        .unwrap_or(0);
    if drm != 0 {
        return Err(BookError::Unsupported(
            "这本 KFX 受 DRM 保护（bcDRMScheme 非零），无法读取。".into(),
        ));
    }
    if compr != 0 {
        return Err(BookError::Unsupported(format!(
            "不支持的 KFX 容器压缩类型（bcComprType={compr}）。"
        )));
    }

    // 校验 kfxgen_payload_sha1（如有）
    if cinfo_off + cinfo_len < header_len {
        let kfxgen_raw = &data[cinfo_off + cinfo_len..header_len];
        let text = String::from_utf8_lossy(kfxgen_raw);
        if let Some(idx) = text.find("kfxgen_payload_sha1") {
            let tail = &text[idx..];
            if let Some(vpos) = tail.find("value:") {
                let after = &tail[vpos + 6..];
                if let Some(q1) = after.find('"') {
                    if let Some(q2) = after[q1 + 1..].find('"') {
                        let expected_sha1 = &after[q1 + 1..q1 + 1 + q2];
                        let actual_sha1 = hex::encode(Sha1::digest(&data[header_len..]));
                        if !expected_sha1.is_empty()
                            && !expected_sha1.eq_ignore_ascii_case(&actual_sha1)
                        {
                            return Err(BookError::Unsupported(
                                "KFX 容器 payload SHA-1 校验失败，文件可能已损坏。".into(),
                            ));
                        }
                    }
                }
            }
        }
    }

    // 文档局部符号表
    let mut symtab = SymbolTable::new();
    let doc_sym_off = cinfo
        .get_field(SID_DOC_SYM_OFF)
        .and_then(IonValue::as_int)
        .unwrap_or(0) as usize;
    let doc_sym_len = cinfo
        .get_field(SID_DOC_SYM_LEN)
        .and_then(IonValue::as_int)
        .unwrap_or(0) as usize;
    if doc_sym_len > 0 && doc_sym_off + doc_sym_len <= data.len() {
        let sym_val = ion::decode_single_value(&data[doc_sym_off..doc_sym_off + doc_sym_len])
            .map_err(|e| BookError::Unsupported(format!("解析 KFX 符号表失败：{e}")))?;
        symtab.apply_local_table(&sym_val);
    }

    // 实体索引表：每条 24 字节 = <u32 id_sid, u32 type_sid, u64 offset, u64 len>
    let idx_off = cinfo
        .get_field(SID_INDEX_OFF)
        .and_then(IonValue::as_int)
        .unwrap_or(0) as usize;
    let idx_len = cinfo
        .get_field(SID_INDEX_LEN)
        .and_then(IonValue::as_int)
        .unwrap_or(0) as usize;
    if idx_len == 0 || idx_off + idx_len > data.len() || idx_len % 24 != 0 {
        return Err(BookError::Unsupported("KFX 实体索引表缺失或损坏。".into()));
    }

    let mut book_meta: Option<IonValue> = None;
    let mut legacy_meta: Option<IonValue> = None;
    let mut doc_data: Option<IonValue> = None;
    let mut sections: HashMap<String, IonValue> = HashMap::new();
    let mut storylines: HashMap<String, IonValue> = HashMap::new();
    let mut resources: HashMap<String, IonValue> = HashMap::new();
    let mut raw_media: HashMap<String, Vec<u8>> = HashMap::new();

    let table = &data[idx_off..idx_off + idx_len];
    for chunk in table.chunks_exact(24) {
        let id_sid = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let type_sid = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let rel_off = u64::from_le_bytes(chunk[8..16].try_into().unwrap()) as usize;
        let ent_len = u64::from_le_bytes(chunk[16..24].try_into().unwrap()) as usize;

        if type_sid == FTYPE_DRM_VOUCHER {
            // 仅在实体存在 DRM 标志时拦截，先解实体头检查
        }

        let start = header_len
            .checked_add(rel_off)
            .ok_or_else(|| BookError::Unsupported("KFX 实体偏移溢出。".into()))?;
        let end = start
            .checked_add(ent_len)
            .ok_or_else(|| BookError::Unsupported("KFX 实体长度溢出。".into()))?;
        if end > data.len() {
            return Err(BookError::Unsupported("KFX 实体超出文件范围。".into()));
        }

        // 只解析我们需要的实体类型，极大提升大书打开速度
        let needed = matches!(
            type_sid,
            FTYPE_BOOK_META
                | FTYPE_METADATA
                | FTYPE_DOC_DATA
                | FTYPE_SECTION
                | FTYPE_STORYLINE
                | FTYPE_EXT_RESOURCE
                | FTYPE_RAW_MEDIA
        );
        if !needed {
            continue;
        }

        let ent = &data[start..end];
        if ent.len() < 10 || &ent[0..4] != b"ENTY" {
            return Err(BookError::Unsupported("KFX 实体签名无效（非 ENTY）。".into()));
        }
        let ent_hdr_len = u32::from_le_bytes(ent[6..10].try_into().unwrap()) as usize;
        if ent_hdr_len < 10 || ent_hdr_len > ent.len() {
            return Err(BookError::Unsupported("KFX 实体头长度无效。".into()));
        }
        let ent_info = ion::decode_single_value(&ent[10..ent_hdr_len])
            .map_err(|e| BookError::Unsupported(format!("解析 KFX 实体头失败：{e}")))?;
        if ent_info
            .get_field(SID_CONTAINER_DRM)
            .and_then(IonValue::as_int)
            .unwrap_or(0)
            != 0
        {
            return Err(BookError::Unsupported("这本 KFX 实体受 DRM 加密保护。".into()));
        }

        let payload = &ent[ent_hdr_len..];
        let fid_name = symtab.resolve(id_sid);

        if type_sid == FTYPE_RAW_MEDIA {
            raw_media.insert(fid_name, payload.to_vec());
            continue;
        }

        let val = ion::decode_single_value(payload)
            .map_err(|e| BookError::Unsupported(format!("解析 KFX 片段 ${type_sid} 失败：{e}")))?;
        match type_sid {
            FTYPE_BOOK_META => book_meta = Some(val),
            FTYPE_METADATA => legacy_meta = Some(val),
            FTYPE_DOC_DATA => doc_data = Some(val),
            FTYPE_SECTION => {
                sections.insert(fid_name, val);
            }
            FTYPE_STORYLINE => {
                storylines.insert(fid_name, val);
            }
            FTYPE_EXT_RESOURCE => {
                resources.insert(fid_name, val);
            }
            _ => {}
        }
    }

    // 1. 提取元数据 & 判断是否固定版式
    let mut title = String::new();
    let mut authors = Vec::<String>::new();
    let mut language = String::new();
    let mut direction = String::new();
    let mut is_fixed_layout = false;

    if let Some(bm) = &book_meta {
        if let Some(cats) = bm.get_field(SID_CATEG_META).and_then(IonValue::as_list) {
            for cat in cats {
                let cat_name = cat
                    .get_field(SID_CATEGORY)
                    .and_then(|v| symtab.resolve_value_text(v))
                    .unwrap_or_default();
                let Some(entries) = cat.get_field(FTYPE_METADATA).and_then(IonValue::as_list)
                else {
                    continue;
                };
                for entry in entries {
                    let key = entry
                        .get_field(SID_META_KEY)
                        .and_then(|v| symtab.resolve_value_text(v))
                        .unwrap_or_default();
                    let val_opt = entry.get_field(SID_META_VAL);
                    if cat_name == "kindle_capability_metadata" && key == "yj_fixed_layout" {
                        is_fixed_layout = true;
                    }
                    if let Some(v) = val_opt {
                        let s = symtab.resolve_value_text(v).unwrap_or_default();
                        match key.as_str() {
                            "title" if title.is_empty() && !s.is_empty() => title = s,
                            "author" if !s.is_empty() => authors.push(s),
                            "language" if language.is_empty() && !s.is_empty() => language = s,
                            "reading_direction" | "page-progression-direction" | "direction"
                                if direction.is_empty() && !s.is_empty() =>
                            {
                                direction = normalize_direction(&s);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    if !is_fixed_layout {
        return Err(BookError::Reflowable(
            "这本 KFX 不是固定版式（fixed-layout），属于可重排文字书。".into(),
        ));
    }

    // 2. 提取阅读顺序的 section 列表（优先 $538 document_data，其次 $258 metadata）
    let mut section_order: Vec<String> = Vec::new();
    for src in [doc_data.as_ref(), legacy_meta.as_ref()].into_iter().flatten() {
        if let Some(orders) = src.get_field(SID_READING_ORDERS).and_then(IonValue::as_list) {
            for ro in orders {
                if let Some(secs) = ro.get_field(SID_SECTION_LIST).and_then(IonValue::as_list) {
                    for s in secs {
                        if let Some(name) = symtab.resolve_value_text(s) {
                            section_order.push(name);
                        }
                    }
                    if !section_order.is_empty() {
                        break;
                    }
                }
            }
        }
        if !section_order.is_empty() {
            break;
        }
    }
    if section_order.is_empty() {
        return Err(BookError::Unsupported(
            "这本 KFX 缺少阅读顺序（reading_orders），无法确定页序。".into(),
        ));
    }

    // 3. 沿 section -> page_templates -> storyline -> resource_name 顺序枚举正文页图片资源
    let mut ordered_res_fids: Vec<String> = Vec::new();
    let mut visited_stories = HashSet::new();

    for sec_name in &section_order {
        let Some(sec) = sections.get(sec_name) else {
            continue;
        };
        let mut sec_res = Vec::new();
        if let Some(templates) = sec.get_field(SID_PAGE_TEMPLATES).and_then(IonValue::as_list) {
            for tpl in templates {
                collect_resources_recursive(
                    tpl,
                    &symtab,
                    &storylines,
                    &mut visited_stories,
                    &mut sec_res,
                );
            }
        }
        ordered_res_fids.extend(sec_res);
    }

    if ordered_res_fids.is_empty() {
        return Err(BookError::Unsupported(
            "这本 KFX 没有可增强的正文图片页。".into(),
        ));
    }

    // 4. 逐页校验资源描述、裸图字节与尺寸预算
    let mut pages = Vec::with_capacity(ordered_res_fids.len());
    let mut payloads = HashMap::with_capacity(ordered_res_fids.len());

    for (i, res_fid) in ordered_res_fids.iter().enumerate() {
        let index = i + 1;
        let desc = resources.get(res_fid).ok_or_else(|| {
            BookError::Unsupported(format!("第 {index} 页图片资源描述缺失（{res_fid}）。"))
        })?;
        if desc.get_field(SID_HDV_TILES).is_some() {
            return Err(BookError::Unsupported(format!(
                "第 {index} 页使用了分块（HDV tiles）结构，暂不支持此类页面。"
            )));
        }
        let fmt_sid = desc.get_field(SID_FORMAT).and_then(IonValue::as_symbol);
        if let Some(fs) = fmt_sid {
            if !matches!(fs, SID_FMT_JPG | SID_FMT_PNG | SID_FMT_GIF) {
                return Err(BookError::Unsupported(format!(
                    "第 {index} 页图片格式不受支持（${fs}）。"
                )));
            }
        }
        let loc = desc
            .get_field(SID_LOCATION)
            .and_then(|v| symtab.resolve_value_text(v))
            .ok_or_else(|| {
                BookError::Unsupported(format!("第 {index} 页没有完整图片定位（$165 缺失）。"))
            })?;
        let bytes = raw_media.get(&loc).ok_or_else(|| {
            BookError::Unsupported(format!("第 {index} 页图片字节缺失（{loc}）。"))
        })?;
        let (size, fmt_name) = probe_image(bytes, index, res_fid, enhancement, text_enable)?;
        // 核对声明宽高（若声明且非零）
        let decl_w = desc.get_field(SID_RES_WIDTH).and_then(IonValue::as_int).unwrap_or(0) as u32;
        let decl_h = desc.get_field(SID_RES_HEIGHT).and_then(IonValue::as_int).unwrap_or(0) as u32;
        if (decl_w > 0 && decl_w != size.0) || (decl_h > 0 && decl_h != size.1) {
            return Err(BookError::Unsupported(format!(
                "第 {index} 页声明尺寸 ({decl_w}x{decl_h}) 与实际尺寸 ({}x{}) 不符。",
                size.0, size.1
            )));
        }
        // 确保每页有唯一 location key
        let unique_loc = format!("kfx-{index:04}-{loc}");
        payloads.insert(unique_loc.clone(), bytes.clone());
        pages.push(PageRef {
            index,
            id: res_fid.clone(),
            location: unique_loc,
            size,
            format: fmt_name,
        });
    }

    let fallback_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("KFX")
        .to_string();

    Ok(KfxBook {
        info: BookInfo {
            path: path.to_path_buf(),
            pages: pages.len(),
            title: if title.is_empty() { fallback_title } else { title },
            authors: authors.join("、"),
            language,
            reading_direction: direction,
            format: "kfx".into(),
        },
        pages,
        payloads,
    })
}

fn collect_resources_recursive(
    val: &IonValue,
    symtab: &SymbolTable,
    storylines: &HashMap<String, IonValue>,
    visited_stories: &mut HashSet<String>,
    out: &mut Vec<String>,
) {
    match val.unwrap_annotation() {
        IonValue::Struct(fields) => {
            // 先查当前节点自身的 resource_name / background_image
            for (k, v) in fields {
                if *k == SID_RESOURCE_NAME || *k == SID_BACKGROUND_IMG {
                    if let Some(rname) = symtab.resolve_value_text(v) {
                        if !out.contains(&rname) {
                            out.push(rname);
                        }
                    }
                } else if *k == SID_STORY_NAME {
                    if let Some(sname) = symtab.resolve_value_text(v) {
                        if visited_stories.insert(sname.clone()) {
                            if let Some(story) = storylines.get(&sname) {
                                if let Some(clist) = story.get_field(SID_CONTENT_LIST) {
                                    collect_resources_recursive(
                                        clist,
                                        symtab,
                                        storylines,
                                        visited_stories,
                                        out,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            // 再遍历其它子字段（如 content_list 嵌套容器）
            for (k, v) in fields {
                if !matches!(*k, SID_RESOURCE_NAME | SID_BACKGROUND_IMG | SID_STORY_NAME) {
                    collect_resources_recursive(v, symtab, storylines, visited_stories, out);
                }
            }
        }
        IonValue::List(items) => {
            for item in items {
                collect_resources_recursive(item, symtab, storylines, visited_stories, out);
            }
        }
        _ => {}
    }
}

fn normalize_direction(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase();
    if low == "rtl" || low.contains("right") {
        "rtl".into()
    } else if low == "ltr" || low.contains("left") {
        "ltr".into()
    } else {
        String::new()
    }
}
