//! Đọc/ghi tệp **safetensors** (định dạng chuẩn của Hugging Face) bằng Rust thuần, 0 crate.
//!
//! Cấu trúc tệp: 8 byte đầu = độ dài header (u64 little-endian) → header JSON (tên tensor →
//! `{dtype, shape, data_offsets}`) → vùng dữ liệu tensor. Hỗ trợ đọc F32, F16, BF16 (và giữ nguyên
//! byte thô cho kiểu khác); ghi F32.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I64,
    I32,
    U8,
    Other,
}

impl Dtype {
    fn from_str(s: &str) -> Dtype {
        match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "U8" => Dtype::U8,
            _ => Dtype::Other,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SafeTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Vùng byte của tensor trong buffer gốc `[start, end)` (zero-copy).
    start: usize,
    end: usize,
}

impl SafeTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn nbytes(&self) -> usize {
        self.end - self.start
    }
}

/// Bộ tensor đọc từ tệp safetensors — giữ toàn bộ tệp trong một buffer và trỏ vào đó (không nhân đôi RAM).
#[derive(Clone, Debug)]
pub struct SafeTensors {
    buf: Vec<u8>,
    tensors: Vec<(String, SafeTensor)>,
    index: HashMap<String, usize>,
}

/// Chuyển `f16` (IEEE 754 half, little-endian) → `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // số dưới chuẩn (subnormal)
            let mut m = mant;
            let mut e: i32 = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Chuyển `bf16` (brain float, little-endian) → `f32`.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

impl SafeTensors {
    pub fn from_file(path: &Path) -> Result<SafeTensors, String> {
        let bytes = fs::read(path).map_err(|e| format!("không đọc được {}: {}", path.display(), e))?;
        SafeTensors::from_bytes(bytes)
    }

    /// Nhận quyền sở hữu toàn bộ tệp (zero-copy: tensor chỉ là khoảng offset trong buffer).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<SafeTensors, String> {
        if bytes.len() < 8 {
            return Err("tệp safetensors quá ngắn".into());
        }
        let header_len = u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if header_len > bytes.len() - 8 || header_len > 256 * 1024 * 1024 {
            return Err(format!("độ dài header không hợp lệ: {}", header_len));
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len]).map_err(|_| "header safetensors không phải UTF-8".to_string())?;
        let header = parse_json(header_str)?;
        let data_start = 8 + header_len;
        let data_len = bytes.len() - data_start;
        let pairs = match header {
            Json::Obj(p) => p,
            _ => return Err("header safetensors phải là JSON object".into()),
        };
        let mut tensors: Vec<(String, SafeTensor)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for (name, meta) in pairs {
            if name == "__metadata__" {
                continue;
            }
            let dtype_s = meta.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| format!("tensor '{}' thiếu dtype", name))?;
            let shape_arr = meta.get("shape").and_then(|v| v.as_arr()).ok_or_else(|| format!("tensor '{}' thiếu shape", name))?;
            let shape: Vec<usize> = shape_arr
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| format!("shape lỗi ở '{}'", name)))
                .collect::<Result<_, _>>()?;
            let offs = meta.get("data_offsets").and_then(|v| v.as_arr()).ok_or_else(|| format!("tensor '{}' thiếu data_offsets", name))?;
            if offs.len() != 2 {
                return Err(format!("data_offsets của '{}' phải có 2 phần tử", name));
            }
            let start = offs[0].as_u64().ok_or_else(|| format!("offset đầu lỗi ở '{}'", name))? as usize;
            let end = offs[1].as_u64().ok_or_else(|| format!("offset cuối lỗi ở '{}'", name))? as usize;
            if start > end || end > data_len {
                return Err(format!("vùng dữ liệu của '{}' vượt quá tệp ({}..{} / {})", name, start, end, data_len));
            }
            index.insert(name.clone(), tensors.len());
            tensors.push((name, SafeTensor { dtype: Dtype::from_str(dtype_s), shape, start: data_start + start, end: data_start + end }));
        }
        Ok(SafeTensors { buf: bytes, tensors, index })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|(n, _)| n.as_str()).collect()
    }

    pub fn get(&self, name: &str) -> Option<&SafeTensor> {
        self.index.get(name).and_then(|&i| self.tensors.get(i)).map(|(_, t)| t)
    }

    /// Byte thô của tensor (không copy).
    pub fn bytes_of(&self, name: &str) -> Option<&[u8]> {
        self.get(name).map(|t| &self.buf[t.start..t.end])
    }

    /// Lấy dữ liệu tensor dưới dạng `f32` (tự chuyển F16/BF16; lỗi nếu kiểu khác).
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.get(name).ok_or_else(|| format!("không có tensor '{}'", name))?;
        tensor_to_f32(t.dtype, &self.buf[t.start..t.end], t.numel())
    }

    /// Ghi danh sách tensor `(tên, shape, dữ liệu f32)` thành tệp safetensors (sắp xếp tên cho tất định).
    pub fn to_bytes(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        let mut sorted: Vec<&(String, Vec<usize>, Vec<f32>)> = tensors.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, shape, data)) in sorted.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let nbytes = data.len() * 4;
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                escape_json(name),
                shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                offset,
                offset + nbytes
            ));
            offset += nbytes;
        }
        header.push('}');
        // độ dài header theo chuẩn safetensors nên là bội số của 8 (đệm khoảng trắng)
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut out = Vec::with_capacity(8 + header.len() + offset);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for (_, _, data) in sorted {
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    pub fn save(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> std::io::Result<()> {
        fs::write(path, SafeTensors::to_bytes(tensors))
    }
}

fn tensor_to_f32(dtype: Dtype, data: &[u8], n: usize) -> Result<Vec<f32>, String> {
    match dtype {
        Dtype::F32 => {
            if data.len() != n * 4 {
                return Err(format!("tensor F32: {} byte không khớp {} phần tử", data.len(), n));
            }
            Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        }
        Dtype::F16 => {
            if data.len() != n * 2 {
                return Err(format!("tensor F16: {} byte không khớp {} phần tử", data.len(), n));
            }
            Ok(data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
        }
        Dtype::BF16 => {
            if data.len() != n * 2 {
                return Err(format!("tensor BF16: {} byte không khớp {} phần tử", data.len(), n));
            }
            Ok(data.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
        }
        other => Err(format!("không hỗ trợ chuyển kiểu {:?} sang f32", other)),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------- JSON tối giản (đủ cho header safetensors)

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }
}

pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = JsonParser { b: s.as_bytes(), i: 0 };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(format!("JSON thừa dữ liệu tại vị trí {}", p.i));
    }
    Ok(v)
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("JSON: mong '{}' tại vị trí {}", c as char, self.i))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("JSON: giá trị không hợp lệ tại vị trí {}", self.i)),
        }
    }
    fn literal(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(format!("JSON: mong '{}' tại vị trí {}", word, self.i))
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("JSON: mong ',' hoặc '}}' tại vị trí {}", self.i)),
            }
        }
        Ok(Json::Obj(pairs))
    }
    fn array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("JSON: mong ',' hoặc ']' tại vị trí {}", self.i)),
            }
        }
        Ok(Json::Arr(items))
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.i).ok_or_else(|| "JSON: chuỗi chưa đóng".to_string())?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or_else(|| "JSON: escape bị cắt".to_string())?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.b.get(self.i..self.i + 4).ok_or_else(|| "JSON: \\u bị cắt".to_string())?)
                                .map_err(|_| "JSON: \\u lỗi".to_string())?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "JSON: \\u không phải hex".to_string())?;
                            self.i += 4;
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(format!("JSON: escape lạ '\\{}'", e as char)),
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // ký tự UTF-8 nhiều byte: chỉ giải mã đúng số byte của ký tự này (không quét cả phần còn lại)
                    let start = self.i - 1;
                    let len = if c >= 0xF0 {
                        4
                    } else if c >= 0xE0 {
                        3
                    } else {
                        2
                    };
                    let end = (start + len).min(self.b.len());
                    let rest = std::str::from_utf8(&self.b[start..end]).map_err(|_| "JSON: UTF-8 lỗi".to_string())?;
                    let ch = rest.chars().next().ok_or_else(|| "JSON: chuỗi lỗi".to_string())?;
                    self.i = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Ok(out)
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "JSON: số lỗi".to_string())?;
        s.parse::<f64>().map(Json::Num).map_err(|_| format!("JSON: số không hợp lệ '{}'", s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ghi_va_doc_lai_tensor_f32() {
        let tensors = vec![
            ("b".to_string(), vec![2, 2], vec![1.0f32, -2.0, 3.5, 0.25]),
            ("a".to_string(), vec![3], vec![0.0f32, 42.0, -7.5]),
        ];
        let bytes = SafeTensors::to_bytes(&tensors);
        let st = SafeTensors::from_bytes(bytes).expect("đọc được");
        assert_eq!(st.len(), 2);
        assert_eq!(st.names(), vec!["a", "b"]); // đã sắp xếp tên
        assert_eq!(st.get_f32("a").unwrap(), vec![0.0f32, 42.0, -7.5]);
        assert_eq!(st.get("b").unwrap().shape, vec![2, 2]);
        assert_eq!(st.get_f32("b").unwrap(), vec![1.0f32, -2.0, 3.5, 0.25]);
        assert!(st.get_f32("khong_co").is_err());
    }

    #[test]
    fn doc_f16_va_bf16() {
        // header thủ công: "a" = F16 [2] (1.0 = 0x3C00, -2.0 = 0xC000), "b" = BF16 [2] (1.0 = 0x3F80, 0.5 = 0x3F00)
        let header = r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]},"__metadata__":{"format":"pt"}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
        bytes.extend_from_slice(&0xC000u16.to_le_bytes());
        bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
        bytes.extend_from_slice(&0x3F00u16.to_le_bytes());
        let st = SafeTensors::from_bytes(bytes).expect("đọc được");
        assert_eq!(st.len(), 2);
        assert_eq!(st.get_f32("a").unwrap(), vec![1.0f32, -2.0]);
        assert_eq!(st.get_f32("b").unwrap(), vec![1.0f32, 0.5]);
        assert!((f16_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-12); // số dưới chuẩn nhỏ nhất
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }

    #[test]
    fn tep_hong_bao_loi_ro_rang() {
        assert!(SafeTensors::from_bytes(b"abc".to_vec()).is_err());
        let mut bad = Vec::new();
        bad.extend_from_slice(&999u64.to_le_bytes());
        assert!(SafeTensors::from_bytes(bad).is_err());
        let header = r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&(header.len() as u64).to_le_bytes());
        trunc.extend_from_slice(header.as_bytes());
        trunc.extend_from_slice(&[0u8; 8]); // thiếu 8 byte
        assert!(SafeTensors::from_bytes(trunc).is_err());
    }
}
