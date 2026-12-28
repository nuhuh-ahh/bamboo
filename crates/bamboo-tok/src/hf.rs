//! Tokenizer tương thích **HuggingFace GPT-2 / Qwen2.5** (byte-level BPE) đọc trực tiếp từ thư mục model:
//! `vocab.json` + `merges.txt` (không cần `tokenizers`/Python).
//!
//! - Tiền tách từ theo đúng regex của Qwen2.5 (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`),
//!   ánh xạ byte ↔ ký tự kiểu GPT-2 (ByteLevel), gộp BPE theo bảng rank trong `merges.txt`.
//! - Hỗ trợ token đặc biệt ChatML của Qwen (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`…).
//! - Chuẩn hoá tiếng Việt NFD → NFC trước khi mã hoá (xấp xỉ bước normalizer NFC của Qwen).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::normalize::normalize_vi;

pub const QWEN_ENDOFTEXT: u32 = 151643;
pub const QWEN_IM_START: u32 = 151644;
pub const QWEN_IM_END: u32 = 151645;

/// Token đặc biệt chuẩn của Qwen2.5 (id, chuỗi).
const QWEN_SPECIALS: [(u32, &str); 22] = [
    (151643, "<|endoftext|>"),
    (151644, "<|im_start|>"),
    (151645, "<|im_end|>"),
    (151646, "<|object_ref_start|>"),
    (151647, "<|object_ref_end|>"),
    (151648, "<|box_start|>"),
    (151649, "<|box_end|>"),
    (151650, "<|quad_start|>"),
    (151651, "<|quad_end|>"),
    (151652, "<|vision_start|>"),
    (151653, "<|vision_end|>"),
    (151654, "<|vision_pad|>"),
    (151655, "<|image_pad|>"),
    (151656, "<|video_pad|>"),
    (151657, "<tool_call>"),
    (151658, "</tool_call>"),
    (151659, "<|fim_prefix|>"),
    (151660, "<|fim_middle|>"),
    (151661, "<|fim_suffix|>"),
    (151662, "<|fim_pad|>"),
    (151663, "<|repo_name|>"),
    (151664, "<|file_sep|>"),
];

fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    // GPT-2: byte 33..=126, 161..=172, 174..=255 giữ nguyên ký tự; còn lại ánh xạ sang U+0100+n
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0u32..256 {
        let c = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            char::from_u32(b).unwrap()
        } else {
            let ch = char::from_u32(256 + n).unwrap();
            n += 1;
            ch
        };
        enc[b as usize] = c;
        dec.insert(c, b as u8);
    }
    (enc, dec)
}

/// Tokenizer HF byte-level BPE (Qwen2.5 / GPT-2).
#[derive(Debug)]
pub struct HfTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a, b) → (rank, id sau khi gộp)
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_by_id: HashMap<u32, String>,
    special_by_text: HashMap<String, u32>,
    cache: RefCell<HashMap<Vec<u8>, Vec<u32>>>,
    /// Tự chuẩn hoá tiếng Việt (NFD → NFC) trước khi mã hoá.
    pub normalize: bool,
}

impl HfTokenizer {
    /// Nạp từ thư mục chứa `vocab.json` + `merges.txt` (vd thư mục model Qwen2.5).
    pub fn load(dir: &Path) -> Result<HfTokenizer, String> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let vocab_text = fs::read_to_string(&vocab_path).map_err(|e| format!("không đọc được {}: {}", vocab_path.display(), e))?;
        let merges_text = fs::read_to_string(&merges_path).map_err(|e| format!("không đọc được {}: {}", merges_path.display(), e))?;
        let vocab = parse_vocab_json(&vocab_text)?;
        if vocab.is_empty() {
            return Err("vocab.json rỗng".into());
        }
        let (byte_encoder, byte_decoder) = bytes_to_unicode();
        // Mọi ký tự byte-level phải có trong vocab
        for &c in byte_encoder.iter() {
            let s = c.to_string();
            if !vocab.contains_key(&s) {
                return Err(format!("vocab thiếu ký tự byte-level '{}' (U+{:04X})", c, c as u32));
            }
        }
        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        let mut rank = 0u32;
        for line in merges_text.lines() {
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let (a_s, b_s) = line.split_once(' ').ok_or_else(|| format!("dòng merges không hợp lệ: '{}'", line))?;
            let a = *vocab.get(a_s).ok_or_else(|| format!("merges: token '{}' không có trong vocab", a_s))?;
            let b = *vocab.get(b_s).ok_or_else(|| format!("merges: token '{}' không có trong vocab", b_s))?;
            let merged = format!("{}{}", a_s, b_s);
            let nid = *vocab.get(&merged).ok_or_else(|| format!("merges: token gộp '{}' không có trong vocab", merged))?;
            merges.insert((a, b), (rank, nid));
            rank += 1;
        }
        let mut special_by_id = HashMap::new();
        let mut special_by_text = HashMap::new();
        for (id, text) in QWEN_SPECIALS {
            special_by_id.insert(id, text.to_string());
            special_by_text.insert(text.to_string(), id);
        }
        Ok(HfTokenizer {
            vocab,
            id_to_token,
            merges,
            byte_encoder,
            byte_decoder,
            special_by_id,
            special_by_text,
            cache: RefCell::new(HashMap::new()),
            normalize: true,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len().max(self.special_by_id.keys().max().map(|m| *m as usize + 1).unwrap_or(0))
    }

    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special_by_text.get(text).copied()
    }

    /// Mã hoá văn bản thường (không nhận diện token đặc biệt).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm;
        let src: &str = if self.normalize {
            norm = normalize_vi(text);
            &norm
        } else {
            text
        };
        let mut out = Vec::new();
        let mut cache = self.cache.borrow_mut();
        for chunk in pretokenize_qwen(src) {
            let key = chunk.as_bytes();
            if let Some(ids) = cache.get(key) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.bpe_chunk(key);
            cache.insert(key.to_vec(), ids.clone());
            out.extend_from_slice(&ids);
        }
        out
    }

    /// Mã hoá văn bản có chứa token đặc biệt dạng chữ (vd `<|im_start|>user\n…<|im_end|>`).
    pub fn encode_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut found: Option<(usize, &str, u32)> = None;
            for (lit, id) in &self.special_by_text {
                if let Some(pos) = rest.find(lit.as_str()) {
                    let better = match found {
                        None => true,
                        Some((p, l, _)) => pos < p || (pos == p && lit.len() > l.len()),
                    };
                    if better {
                        found = Some((pos, lit.as_str(), *id));
                    }
                }
            }
            match found {
                Some((pos, lit, id)) => {
                    if pos > 0 {
                        out.extend(self.encode(&rest[..pos]));
                    }
                    out.push(id);
                    rest = &rest[pos + lit.len()..];
                }
                None => {
                    out.extend(self.encode(rest));
                    break;
                }
            }
        }
        out
    }

    fn bpe_chunk(&self, bytes: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| self.vocab[&self.byte_encoder[b as usize].to_string()]).collect();
        while ids.len() >= 2 {
            let mut best: Option<(u32, u32, u32, u32)> = None; // (rank, a, b, nid)
            for w in ids.windows(2) {
                if let Some(&(rank, nid)) = self.merges.get(&(w[0], w[1])) {
                    if best.map_or(true, |b| rank < b.0) {
                        best = Some((rank, w[0], w[1], nid));
                    }
                }
            }
            let Some((_, a, b, nid)) = best else { break };
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    out.push(nid);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
        ids
    }

    /// Giải mã id → văn bản UTF-8; **bỏ qua** token đặc biệt (ChatML…) để hiển thị sạch.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if self.special_by_id.contains_key(&id) {
                continue;
            }
            let Some(tok) = self.id_to_token.get(id as usize) else { continue };
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Giải mã có giữ lại token đặc biệt dưới dạng chữ (để gỡ chat template).
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(lit) = self.special_by_id.get(&id) {
                s.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
                s.push_str(lit);
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        s.push_str(&String::from_utf8_lossy(&bytes));
        s
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cls {
    Space,
    Letter,
    Digit,
    Punct,
}

fn class_of(c: char) -> Cls {
    if c.is_whitespace() {
        Cls::Space
    } else if c.is_alphabetic() {
        Cls::Letter
    } else if c.is_numeric() {
        Cls::Digit
    } else {
        Cls::Punct
    }
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Tiền tách từ theo regex Qwen2.5 (thứ tự nhánh giữ nguyên như regex gốc).
pub fn pretokenize_qwen(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = chars[i].0;
        let mut j = i;
        let c = chars[i].1;

        // 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && i + 1 < n {
            let rest: String = chars[i + 1..(i + 3).min(n)].iter().map(|x| x.1.to_ascii_lowercase()).collect();
            let mut matched = 0usize;
            for pat in ["re", "ve", "ll", "s", "t", "m", "d"] {
                if rest.starts_with(pat) {
                    matched = pat.chars().count();
                    break;
                }
            }
            if matched > 0 {
                j = i + 1 + matched;
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if j == i {
            if class_of(c) == Cls::Letter {
                j = i + 1;
                while j < n && class_of(chars[j].1) == Cls::Letter {
                    j += 1;
                }
            } else if !is_newline(c) && class_of(c) != Cls::Digit && i + 1 < n && class_of(chars[i + 1].1) == Cls::Letter {
                j = i + 2;
                while j < n && class_of(chars[j].1) == Cls::Letter {
                    j += 1;
                }
            }
        }

        // 3) \p{N}
        if j == i && class_of(c) == Cls::Digit {
            j = i + 1;
        }

        // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
        if j == i {
            let mut k = i;
            if c == ' ' && i + 1 < n && class_of(chars[i + 1].1) == Cls::Punct {
                k = i + 1;
            }
            if k < n && class_of(chars[k].1) == Cls::Punct {
                k += 1;
                while k < n && class_of(chars[k].1) == Cls::Punct {
                    k += 1;
                }
                while k < n && is_newline(chars[k].1) {
                    k += 1;
                }
                j = k;
            }
        }

        // 5) \s*[\r\n]+  — dãy khoảng trắng có chứa xuống dòng: lấy tới \r/\n cuối cùng
        if j == i && class_of(c) == Cls::Space {
            let mut k = i;
            let mut last_nl: Option<usize> = None;
            while k < n && class_of(chars[k].1) == Cls::Space {
                if is_newline(chars[k].1) {
                    last_nl = Some(k);
                }
                k += 1;
            }
            if let Some(ln) = last_nl {
                j = ln + 1;
            } else if k == n {
                // 6) \s+(?!\S) — khoảng trắng cuối chuỗi
                j = k;
            } else {
                // 7) \s+
                j = k;
            }
        }

        if j == i {
            j = i + 1; // không rơi vào đây với văn bản hợp lệ, nhưng luôn tiến để không treo
        }
        let end = if j < n { chars[j].0 } else { text.len() };
        out.push(&text[start..end]);
        i = j;
    }
    out
}

// ---------------------------------------------------------------- đọc vocab.json (JSON phẳng: chuỗi → số)

fn parse_vocab_json(s: &str) -> Result<HashMap<String, u32>, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut out = HashMap::new();
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    if i >= b.len() || b[i] != b'{' {
        return Err("vocab.json phải bắt đầu bằng '{'".into());
    }
    i += 1;
    loop {
        skip_ws(&mut i);
        if i >= b.len() {
            return Err("vocab.json bị cắt".into());
        }
        if b[i] == b'}' {
            break;
        }
        if b[i] != b'"' {
            return Err(format!("vocab.json: mong chuỗi tại vị trí {}", i));
        }
        let key = parse_json_string(b, &mut i)?;
        skip_ws(&mut i);
        if i >= b.len() || b[i] != b':' {
            return Err(format!("vocab.json: mong ':' tại vị trí {}", i));
        }
        i += 1;
        skip_ws(&mut i);
        let num_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == num_start {
            return Err(format!("vocab.json: mong số tại vị trí {}", i));
        }
        let id: u32 = std::str::from_utf8(&b[num_start..i])
            .map_err(|_| "vocab.json: số lỗi".to_string())?
            .parse()
            .map_err(|_| "vocab.json: id không hợp lệ".to_string())?;
        out.insert(key, id);
        skip_ws(&mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
            continue;
        }
        if i < b.len() && b[i] == b'}' {
            break;
        }
        return Err(format!("vocab.json: mong ',' hoặc '}}' tại vị trí {}", i));
    }
    Ok(out)
}

fn parse_json_string(b: &[u8], i: &mut usize) -> Result<String, String> {
    *i += 1; // bỏ '"'
    let mut out = String::new();
    loop {
        let c = *b.get(*i).ok_or_else(|| "vocab.json: chuỗi chưa đóng".to_string())?;
        *i += 1;
        match c {
            b'"' => break,
            b'\\' => {
                let e = *b.get(*i).ok_or_else(|| "vocab.json: escape bị cắt".to_string())?;
                *i += 1;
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
                        let code = read_hex4(b, i)?;
                        if (0xD800..0xDC00).contains(&code) {
                            // cặp surrogate
                            if b.get(*i) == Some(&b'\\') && b.get(*i + 1) == Some(&b'u') {
                                *i += 2;
                                let low = read_hex4(b, i)?;
                                if (0xDC00..0xE000).contains(&low) {
                                    let cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return Err("vocab.json: escape lạ".into()),
                }
            }
            c if c < 0x80 => out.push(c as char),
            _ => {
                let start = *i - 1;
                let len = if c >= 0xF0 {
                    4
                } else if c >= 0xE0 {
                    3
                } else {
                    2
                };
                let end = (start + len).min(b.len());
                let rest = std::str::from_utf8(&b[start..end]).map_err(|_| "vocab.json: UTF-8 lỗi".to_string())?;
                let ch = rest.chars().next().ok_or_else(|| "vocab.json: chuỗi lỗi".to_string())?;
                *i = start + ch.len_utf8();
                out.push(ch);
            }
        }
    }
    Ok(out)
}

fn read_hex4(b: &[u8], i: &mut usize) -> Result<u32, String> {
    let hex = b.get(*i..*i + 4).ok_or_else(|| "vocab.json: \\u bị cắt".to_string())?;
    let s = std::str::from_utf8(hex).map_err(|_| "vocab.json: \\u lỗi".to_string())?;
    let v = u32::from_str_radix(s, 16).map_err(|_| "vocab.json: \\u không phải hex".to_string())?;
    *i += 4;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_anh_xa_la_song_anh() {
        let (enc, dec) = bytes_to_unicode();
        for b in 0..=255u32 {
            let c = enc[b as usize];
            assert_eq!(dec.get(&c), Some(&(b as u8)), "byte {} → {:?} → sai", b, c);
        }
        // ' ' (32) → U+0120 'Ġ'; 'A' (65) → 'A'
        assert_eq!(enc[32], '\u{0120}');
        assert_eq!(enc[65], 'A');
    }

    #[test]
    fn tien_tach_tu_khop_regex_qwen() {
        let parts = pretokenize_qwen("Hello, world! 12345 giá 50000đ");
        assert_eq!(parts, vec!["Hello", ",", " world", "!", " ", "1", "2", "3", "4", "5", " giá", " ", "5", "0", "0", "0", "0", "đ"]);
        let parts2 = pretokenize_qwen("I'm fine.\n  next");
        assert_eq!(parts2, vec!["I", "'m", " fine", ".\n", "  ", "next"]);
        let parts3 = pretokenize_qwen("Thủ đô của Việt Nam là Hà Nội.");
        assert_eq!(parts3, vec!["Thủ", " đô", " của", " Việt", " Nam", " là", " Hà", " Nội", "."]);
    }

    #[test]
    fn vocab_va_merges_tong_hop_chay_dung() {
        // vocab.json + merges.txt nhỏ tự dựng: byte-level chars + vài merge
        let dir = std::env::temp_dir().join(format!("bamboo_hf_tok_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (enc, _) = bytes_to_unicode();
        let esc = |c: char| -> String {
            match c {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                c => c.to_string(),
            }
        };
        let mut vocab = String::from("{");
        for b in 0..=255u32 {
            if b > 0 {
                vocab.push(',');
            }
            vocab.push_str(&format!("\"{}\":{}", esc(enc[b as usize]), b));
        }
        // thêm token gộp: "he" (104+101), "he l" (he + 32), "he ll" , "he llo"...
        let mut next_id = 256u32;
        let mut add = |vocab: &mut String, s: &str| {
            vocab.push_str(&format!(",\"{}\":{}", s, next_id));
            next_id += 1;
        };
        let he: String = format!("{}{}", enc[104], enc[101]);
        add(&mut vocab, &he);
        let hel: String = format!("{}l", he);
        add(&mut vocab, &hel);
        let hell: String = format!("{}l", hel);
        add(&mut vocab, &hell);
        let hello: String = format!("{}o", hell);
        add(&mut vocab, &hello);
        let sp: String = enc[32].to_string();
        let sp_hello: String = format!("{}{}", sp, hello);
        add(&mut vocab, &sp_hello);
        vocab.push('}');
        fs::write(dir.join("vocab.json"), vocab).unwrap();
        fs::write(dir.join("merges.txt"), "#version: 0.2\nh e\nhe l\nhel l\nhell o\n\u{0120} hello\n").unwrap();

        let tok = HfTokenizer::load(&dir).expect("nạp được");
        let ids = tok.encode("hello hello!");
        // "hello" → 1 token; " hello" → 1 token; "!" → byte token 33
        assert_eq!(ids, vec![hello_id(&tok), sp_hello_id(&tok), 33]);
        assert_eq!(tok.decode(&ids), "hello hello!");
        // token đặc biệt
        let ids2 = tok.encode_special("<|im_start|>hello<|im_end|>");
        assert_eq!(ids2, vec![QWEN_IM_START, hello_id(&tok), QWEN_IM_END]);
        assert_eq!(tok.decode(&ids2), "hello");
        assert_eq!(tok.decode_raw(&ids2), "<|im_start|>hello<|im_end|>");
        let _ = fs::remove_dir_all(&dir);
    }

    fn hello_id(tok: &HfTokenizer) -> u32 {
        let (enc, _) = bytes_to_unicode();
        let s = format!("{}{}{}{}{}", enc[104], enc[101], enc[108], enc[108], enc[111]);
        tok.vocab[&s]
    }
    fn sp_hello_id(tok: &HfTokenizer) -> u32 {
        let (enc, _) = bytes_to_unicode();
        let s = format!("{}{}{}{}{}{}", enc[32], enc[104], enc[101], enc[108], enc[108], enc[111]);
        tok.vocab[&s]
    }

    /// Test với thư mục Qwen2.5 thật nếu có trên máy (bỏ qua nếu chưa tải).
    #[test]
    fn qwen_that_roundtrip_va_token_dac_biet() {
        let dir = match std::env::var("BAMBOO_QWEN_DIR") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => match std::env::var("LOCALAPPDATA") {
                Ok(l) => std::path::PathBuf::from(l).join("BAMBOO/models/qwen2.5-0.5b-instruct"),
                Err(_) => return,
            },
        };
        if !dir.join("vocab.json").is_file() || !dir.join("merges.txt").is_file() {
            eprintln!("bỏ qua test Qwen thật: không thấy {}", dir.display());
            return;
        }
        let tok = HfTokenizer::load(&dir).expect("nạp tokenizer Qwen");
        assert!(tok.vocab_size() >= 151665);
        let samples = [
            "Hello world!",
            "Thủ đô của Việt Nam là Hà Nội.",
            "Hôm nay trời đẹp, nắng vàng trải khắp cánh đồng.",
            "Xin chào! Bạn khỏe không? Tôi là BAMBOO, trợ lý tiếng Việt viết bằng Rust thuần.",
            "中文 是一个 很 有趣 的 语言。你好，世界！",
            "2 cộng 3 nhân 4 bằng mấy? 2+3*4=14",
            "  nhiều   khoảng trắng\nvà xuống dòng\tTab  ",
            "Emoji 🎉🚀 và ký tự đặc biệt: @#$%^&*()_+-=[]{}|;':\",./<>?",
        ];
        for s in samples {
            let ids = tok.encode(s);
            assert!(!ids.is_empty(), "rỗng: {}", s);
            let back = tok.decode(&ids);
            assert_eq!(back, normalize_vi(s), "roundtrip sai với: {}", s);
        }
        // Câu tiếng Việt phải nén tốt (ít token hơn hẳn số ký tự)
        let vi = "Thủ đô của Việt Nam là Hà Nội, một thành phố nghìn năm văn hiến.";
        let ids = tok.encode(vi);
        assert!(ids.len() < vi.chars().count() / 2 + 4, "nén kém: {} token cho {} ký tự", ids.len(), vi.chars().count());
        // ChatML
        let chat = tok.encode_special("<|im_start|>user\nXin chào<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(chat[0], QWEN_IM_START);
        assert!(chat.contains(&QWEN_IM_END));
        assert_eq!(tok.decode(&chat), "user\nXin chào\nassistant\n");
        // Token "Hello" + " world" là token đơn (kiểm tra vocab hợp lý)
        let hw = tok.encode("Hello world");
        assert_eq!(hw.len(), 2, "Hello world phải là 2 token, được {:?}", hw);
    }
}
