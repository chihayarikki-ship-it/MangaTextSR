//! 精简纯 Rust Amazon Binary Ion 1.0 解码器（专为 KFX 只读解包设计）。
//!
//! 覆盖 KFX 容器与实体中实际使用的全部 Ion 类型：
//! Null / Bool / Int / NegInt / Float / Decimal / Timestamp / Symbol / String /
//! Clob / Blob / List / SExp / Struct / Annotation 以及系统/局部符号表。

use anyhow::{Result, bail};
use std::collections::HashMap;

pub const ION_IVM: [u8; 4] = [0xE0, 0x01, 0x00, 0xEA];

/// Ion 1.0 系统符号（SID 1..=9）
const ION_SYSTEM_SYMBOLS: &[&str] = &[
    "$ion",
    "$ion_1_0",
    "$ion_symbol_table",
    "name",
    "version",
    "imports",
    "symbols",
    "max_id",
    "$ion_shared_symbol_table",
];

#[derive(Debug, Clone)]
pub enum IonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Symbol(u32),
    String(String),
    Blob(Vec<u8>),
    List(Vec<IonValue>),
    Struct(Vec<(u32, IonValue)>),
    Annotated(Vec<u32>, Box<IonValue>),
}

impl IonValue {
    pub fn unwrap_annotation(&self) -> &IonValue {
        match self {
            IonValue::Annotated(_, inner) => inner.unwrap_annotation(),
            other => other,
        }
    }

    pub fn as_struct(&self) -> Option<&[(u32, IonValue)]> {
        match self.unwrap_annotation() {
            IonValue::Struct(fields) => Some(fields),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[IonValue]> {
        match self.unwrap_annotation() {
            IonValue::List(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self.unwrap_annotation() {
            IonValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_symbol(&self) -> Option<u32> {
        match self.unwrap_annotation() {
            IonValue::Symbol(s) => Some(*s),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self.unwrap_annotation() {
            IonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_field(&self, sid: u32) -> Option<&IonValue> {
        self.as_struct()?
            .iter()
            .find(|(k, _)| *k == sid)
            .map(|(_, v)| v)
    }

    pub fn has_annotation(&self, sid: u32) -> bool {
        match self {
            IonValue::Annotated(anns, _) => anns.contains(&sid),
            _ => false,
        }
    }
}

/// 符号表：SID -> 符号名（包括 `$10`..`$max_yj` 与文档局部符号）
#[derive(Debug, Clone)]
pub struct SymbolTable {
    by_id: HashMap<u32, String>,
    by_name: HashMap<String, u32>,
    next_id: u32,
}

impl SymbolTable {
    pub fn new() -> Self {
        let mut by_id = HashMap::new();
        let mut by_name = HashMap::new();
        for (idx, name) in ION_SYSTEM_SYMBOLS.iter().enumerate() {
            let sid = (idx + 1) as u32;
            by_id.insert(sid, (*name).to_string());
            by_name.insert((*name).to_string(), sid);
        }
        Self {
            by_id,
            by_name,
            next_id: 10,
        }
    }

    /// 吸收 `$ion_symbol_table` 结构：先按 imports.max_id 推进基址，再追加局部 symbols
    pub fn apply_local_table(&mut self, table_struct: &IonValue) {
        // SID 6 = imports, SID 7 = symbols, SID 8 = max_id
        let mut max_imported = 9u32;
        if let Some(imports) = table_struct.get_field(6).and_then(IonValue::as_list) {
            for imp in imports {
                if let Some(mid) = imp.get_field(8).and_then(IonValue::as_int) {
                    if mid > 0 {
                        // kfxlib imports `YJ_symbols` with max_id = total symbols including system 9
                        // or relative count; in KFX container info `max_id` is the absolute end SID.
                        max_imported = max_imported.max(mid as u32);
                    }
                }
            }
        }
        self.next_id = max_imported + 1;
        if let Some(syms) = table_struct.get_field(7).and_then(IonValue::as_list) {
            for s in syms {
                if let Some(name) = s.as_str() {
                    let sid = self.next_id;
                    self.by_id.insert(sid, name.to_string());
                    self.by_name.entry(name.to_string()).or_insert(sid);
                    self.next_id += 1;
                } else {
                    self.next_id += 1;
                }
            }
        }
    }

    /// 把 SID 格式化为与 kfxlib 一致的名字（已注册局部符号返回原名，其余返回 `$<id>`）
    pub fn resolve(&self, sid: u32) -> String {
        if let Some(name) = self.by_id.get(&sid) {
            name.clone()
        } else {
            format!("${sid}")
        }
    }

    /// 如果值是 String 返回字符串，如果是 Symbol 返回解析后的符号名
    pub fn resolve_value_text(&self, v: &IonValue) -> Option<String> {
        match v.unwrap_annotation() {
            IonValue::String(s) => Some(s.clone()),
            IonValue::Symbol(sid) => Some(self.resolve(*sid)),
            _ => None,
        }
    }
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            bail!("Binary Ion 数据意外截断");
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("Binary Ion 长度溢出"))?;
        if end > self.data.len() {
            bail!("Binary Ion 读取越界（需要 {len} 字节，剩余 {}）", self.remaining());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_var_uint(&mut self) -> Result<u64> {
        let mut val = 0u64;
        for _ in 0..10 {
            let b = self.read_u8()?;
            val = (val << 7) | u64::from(b & 0x7F);
            if b & 0x80 != 0 {
                return Ok(val);
            }
        }
        bail!("Binary Ion VarUInt 超过 10 字节");
    }

    fn read_uint_be(&mut self, len: usize) -> Result<u64> {
        let bytes = self.read_slice(len)?;
        let mut val = 0u64;
        for &b in bytes {
            val = (val << 8) | u64::from(b);
        }
        Ok(val)
    }

    fn read_len(&mut self, l: u8) -> Result<usize> {
        if l == 14 {
            Ok(self.read_var_uint()? as usize)
        } else {
            Ok(l as usize)
        }
    }

    fn read_value(&mut self) -> Result<IonValue> {
        loop {
            let desc = self.read_u8()?;
            let t = desc >> 4;
            let l = desc & 0x0F;

            // NOP pad (type 0, l != 15)
            if t == 0 {
                if l == 15 {
                    return Ok(IonValue::Null);
                }
                let pad_len = self.read_len(l)?;
                let _ = self.read_slice(pad_len)?;
                continue;
            }

            // Null of any type
            if l == 15 {
                return Ok(IonValue::Null);
            }

            return match t {
                // Bool
                1 => Ok(IonValue::Bool(l != 0)),
                // Positive Int
                2 => {
                    let len = self.read_len(l)?;
                    let v = self.read_uint_be(len)?;
                    Ok(IonValue::Int(v as i64))
                }
                // Negative Int
                3 => {
                    let len = self.read_len(l)?;
                    let v = self.read_uint_be(len)?;
                    Ok(IonValue::Int(-(v as i64)))
                }
                // Float
                4 => {
                    let len = self.read_len(l)?;
                    let bytes = self.read_slice(len)?;
                    let f = match len {
                        0 => 0.0,
                        4 => f64::from(f32::from_be_bytes(bytes.try_into()?)),
                        8 => f64::from_be_bytes(bytes.try_into()?),
                        _ => 0.0,
                    };
                    Ok(IonValue::Float(f))
                }
                // Decimal / Timestamp: skip bytes cleanly
                5 | 6 => {
                    let len = self.read_len(l)?;
                    let _ = self.read_slice(len)?;
                    Ok(IonValue::Null)
                }
                // Symbol
                7 => {
                    let len = self.read_len(l)?;
                    let sid = self.read_uint_be(len)? as u32;
                    Ok(IonValue::Symbol(sid))
                }
                // String
                8 => {
                    let len = self.read_len(l)?;
                    let bytes = self.read_slice(len)?;
                    Ok(IonValue::String(String::from_utf8_lossy(bytes).into_owned()))
                }
                // Clob / Blob
                9 | 10 => {
                    let len = self.read_len(l)?;
                    let bytes = self.read_slice(len)?;
                    Ok(IonValue::Blob(bytes.to_vec()))
                }
                // List / SExp
                11 | 12 => {
                    let len = self.read_len(l)?;
                    let sub_bytes = self.read_slice(len)?;
                    let mut sub = Reader::new(sub_bytes);
                    let mut items = Vec::new();
                    while sub.remaining() > 0 {
                        items.push(sub.read_value()?);
                    }
                    Ok(IonValue::List(items))
                }
                // Struct
                13 => {
                    let len = if l == 1 {
                        self.read_var_uint()? as usize
                    } else {
                        self.read_len(l)?
                    };
                    let sub_bytes = self.read_slice(len)?;
                    let mut sub = Reader::new(sub_bytes);
                    let mut fields = Vec::new();
                    while sub.remaining() > 0 {
                        let field_sid = sub.read_var_uint()? as u32;
                        let val = sub.read_value()?;
                        fields.push((field_sid, val));
                    }
                    Ok(IonValue::Struct(fields))
                }
                // Annotation wrapper
                14 => {
                    let total_len = self.read_len(l)?;
                    let sub_bytes = self.read_slice(total_len)?;
                    let mut sub = Reader::new(sub_bytes);
                    let annot_len = sub.read_var_uint()? as usize;
                    let annot_bytes = sub.read_slice(annot_len)?;
                    let mut a_reader = Reader::new(annot_bytes);
                    let mut annots = Vec::new();
                    while a_reader.remaining() > 0 {
                        annots.push(a_reader.read_var_uint()? as u32);
                    }
                    let inner = sub.read_value()?;
                    Ok(IonValue::Annotated(annots, Box::new(inner)))
                }
                _ => bail!("不支持的 Binary Ion 类型码: {t}"),
            };
        }
    }
}

/// 解码一个带 IVM 头（或裸 Ion）的单值
pub fn decode_single_value(data: &[u8]) -> Result<IonValue> {
    if data.is_empty() {
        bail!("Binary Ion 数据为空");
    }
    let body = if data.len() >= 4 && data[0..4] == ION_IVM {
        &data[4..]
    } else {
        data
    };
    let mut reader = Reader::new(body);
    reader.read_value()
}
