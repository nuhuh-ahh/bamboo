//! Byte-level BPE viết tay (0 crate): học merges từ văn bản, mã hoá/giải mã đa ngôn ngữ
//! (Việt – Anh – Trung – emoji…) theo đơn vị byte UTF-8 nên không bao giờ có token `<unk>`.
//!
//! Bố cục id:
//! - `0..256`   : 256 token byte cơ sở
//! - `256..260` : token đặc biệt (`<|endoftext|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`)
//! - `260..`    : các token ghép (merge) theo thứ tự học được

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::normalize::{is_combining_mark, normalize_vi};

pub const N_BYTE_TOKENS: u32 = 256;
pub const SPECIAL_END_OF_TEXT: u32 = 256;
pub const SPECIAL_PAD: u32 = 257;
pub const SPECIAL_USER: u32 = 258;
pub const SPECIAL_ASSISTANT: u32 = 259;
pub const FIRST_MERGE_ID: u32 = 260;

/// Token đặc biệt: (chuỗi, id). `encode_with_specials` nhận diện các chuỗi này trong văn bản.
pub const SPECIAL_TOKENS: [(&str, u32); 4] = [
    ("<|endoftext|>", SPECIAL_END_OF_TEXT),
    ("<|pad|>", SPECIAL_PAD),
    ("<|user|>", SPECIAL_USER),
    ("<|assistant|>", SPECIAL_ASSISTANT),
];

/// Bộ tokenizer BPE. Có cache theo từng mảnh (chunk) để mã hoá văn bản lặp lại rất nhanh.
#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    vocab: Vec<Vec<u8>>,
    merges: Vec<(u32, u32, u32)>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
    cache: RefCell<HashMap<Vec<u8>, Vec<u32>>>,
    /// Tự chuẩn hoá tiếng Việt (NFD → NFC) trước khi mã hoá. Mặc định bật.
    pub normalize: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cls {
    Space,
    Letter,
    Digit,
    Punct,
}

fn class_of(c: char) -> Cls {
    if c.is_whitespace() {
        Cls::Space
    } else if c.is_alphabetic() || is_combining_mark(c) {
        Cls::Letter
    } else if c.is_numeric() {
        Cls::Digit
    } else {
        Cls::Punct
    }
}

/// Tách văn bản thành các "mảnh" kiểu GPT-2 (không dùng regex):
/// dấu câu, cụm chữ cái (dấu cách đứng trước dính vào từ), cụm số tối đa 3 chữ số, khoảng trắng.
pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = chars[i].0;
        let c = chars[i].1;
        let mut j;
        if c == ' ' && i + 1 < n && !chars[i + 1].1.is_whitespace() {
            // dấu cách đơn dính vào mảnh kế tiếp
            let cls = class_of(chars[i + 1].1);
            j = i + 1;
            match cls {
                Cls::Letter => {
                    while j < n && class_of(chars[j].1) == Cls::Letter {
                        j += 1;
                    }
                }
                Cls::Digit => {
                    let mut cnt = 0;
                    while j < n && chars[j].1.is_numeric() && cnt < 3 {
                        j += 1;
                        cnt += 1;
                    }
                }
                Cls::Punct => {
                    while j < n && class_of(chars[j].1) == Cls::Punct {
                        j += 1;
                    }
                }
                Cls::Space => j = i + 1,
            }
        } else {
            j = i + 1;
            match class_of(c) {
                Cls::Space => {
                    while j < n && chars[j].1.is_whitespace() {
                        j += 1;
                    }
                }
                Cls::Letter => {
                    while j < n && class_of(chars[j].1) == Cls::Letter {
                        j += 1;
                    }
                }
                Cls::Digit => {
                    let mut cnt = 1;
                    while j < n && chars[j].1.is_numeric() && cnt < 3 {
                        j += 1;
                        cnt += 1;
                    }
                }
                Cls::Punct => {
                    while j < n && class_of(chars[j].1) == Cls::Punct {
                        j += 1;
                    }
                }
            }
        }
        let end = if j < n { chars[j].0 } else { text.len() };
        out.push(&text[start..end]);
        i = j;
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return Err("hex lẻ".into());
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err("ký tự hex không hợp lệ".into()),
        }
    };
    for pair in b.chunks(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

impl BpeTokenizer {
    /// Học BPE từ một văn bản duy nhất.
    pub fn train(text: &str, vocab_size: usize) -> BpeTokenizer {
        Self::train_on([text], vocab_size)
    }

    /// Học BPE từ nhiều văn bản (gộp tần suất các mảnh trước khi học).
    pub fn train_on<I, S>(texts: I, vocab_size: usize) -> BpeTokenizer
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut freq: HashMap<Vec<u8>, u64> = HashMap::new();
        for t in texts {
            for chunk in pretokenize(t.as_ref()) {
                *freq.entry(chunk.as_bytes().to_vec()).or_insert(0) += 1;
            }
        }
        let mut words: Vec<(Vec<u32>, u64)> = freq
            .into_iter()
            .map(|(k, v)| (k.into_iter().map(|b| b as u32).collect::<Vec<u32>>(), v))
            .collect();
        words.sort_by(|a, b| a.0.cmp(&b.0)); // tất định dù HashMap đổi thứ tự

        let target = vocab_size.max(FIRST_MERGE_ID as usize);
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(target);
        for b in 0..N_BYTE_TOKENS {
            vocab.push(vec![b as u8]);
        }
        for (lit, _) in SPECIAL_TOKENS {
            vocab.push(lit.as_bytes().to_vec());
        }
        let mut merges: Vec<(u32, u32, u32)> = Vec::new();

        while vocab.len() < target {
            let mut counts: HashMap<(u32, u32), u64> = HashMap::new();
            for (ids, f) in &words {
                for w in ids.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += *f;
                }
            }
            // cặp tốt nhất: tần suất lớn nhất; hoà thì cặp nhỏ hơn (tất định)
            let mut best: Option<((u32, u32), u64)> = None;
            for (&pair, &cnt) in &counts {
                if cnt < 2 {
                    continue;
                }
                match best {
                    None => best = Some((pair, cnt)),
                    Some((bp, bc)) => {
                        if cnt > bc || (cnt == bc && pair < bp) {
                            best = Some((pair, cnt));
                        }
                    }
                }
            }
            let Some(((a, b), _)) = best else { break };
            let new_id = vocab.len() as u32;
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(bytes);
            merges.push((a, b, new_id));
            for (ids, _) in words.iter_mut() {
                let mut out = Vec::with_capacity(ids.len());
                let mut i = 0;
                while i < ids.len() {
                    if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(ids[i]);
                        i += 1;
                    }
                }
                *ids = out;
            }
        }

        let mut tok = BpeTokenizer {
            vocab,
            merges: Vec::new(),
            ranks: HashMap::new(),
            cache: RefCell::new(HashMap::new()),
            normalize: true,
        };
        tok.set_merges(merges);
        tok
    }

    fn set_merges(&mut self, merges: Vec<(u32, u32, u32)>) {
        self.ranks.clear();
        for (rank, &(a, b, new_id)) in merges.iter().enumerate() {
            self.ranks.insert((a, b), (rank as u32, new_id));
        }
        self.merges = merges;
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn merges_len(&self) -> usize {
        self.merges.len()
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        SPECIAL_TOKENS.iter().find(|(lit, _)| *lit == name).map(|(_, id)| *id)
    }

    /// Mã hoá văn bản (mặc định chuẩn hoá tiếng Việt trước).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.normalize {
            self.encode_raw(&normalize_vi(text))
        } else {
            self.encode_raw(text)
        }
    }

    fn encode_raw(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cache = self.cache.borrow_mut();
        for chunk in pretokenize(text) {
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

    /// Mã hoá văn bản có chứa token đặc biệt dạng chữ (vd `<|user|>`).
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut found: Option<(usize, &str, u32)> = None;
            for (lit, id) in SPECIAL_TOKENS {
                if let Some(pos) = rest.find(lit) {
                    let better = match found {
                        None => true,
                        Some((p, l, _)) => pos < p || (pos == p && lit.len() > l.len()),
                    };
                    if better {
                        found = Some((pos, lit, id));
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

    /// Áp dụng BPE cho một mảnh byte: lặp chọn cặp kề có rank nhỏ nhất rồi gộp.
    fn bpe_chunk(&self, bytes: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        while ids.len() >= 2 {
            let mut best: Option<(u32, u32, u32, u32)> = None; // (rank, a, b, new_id)
            for w in ids.windows(2) {
                if let Some(&(rank, new_id)) = self.ranks.get(&(w[0], w[1])) {
                    if best.map_or(true, |b| rank < b.0) {
                        best = Some((rank, w[0], w[1], new_id));
                    }
                }
            }
            let Some((_, a, b, new_id)) = best else { break };
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    out.push(new_id);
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

    /// Giải mã id → văn bản UTF-8 (mất mát nếu chuỗi byte không hợp lệ).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Lưu tokenizer ra tệp văn bản (dạng hex, đọc được bằng mắt).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut s = String::with_capacity(self.vocab.len() * 12);
        s.push_str("BAMBOO-TOK 1\n");
        for (id, bytes) in self.vocab.iter().enumerate() {
            s.push_str("V ");
            s.push_str(&id.to_string());
            s.push(' ');
            s.push_str(&hex_encode(bytes));
            s.push('\n');
        }
        for (rank, &(a, b, nid)) in self.merges.iter().enumerate() {
            s.push_str(&format!("M {} {} {} {}\n", rank, a, b, nid));
        }
        fs::write(path, s)
    }

    /// Nạp tokenizer đã lưu bằng [`BpeTokenizer::save`].
    pub fn load(path: &Path) -> Result<BpeTokenizer, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("không đọc được {}: {}", path.display(), e))?;
        let mut lines = text.lines();
        let head = lines.next().ok_or_else(|| "tệp rỗng".to_string())?;
        if head.trim() != "BAMBOO-TOK 1" {
            return Err("không phải tệp tokenizer BAMBOO-TOK".into());
        }
        let mut vocab: Vec<Vec<u8>> = Vec::new();
        let mut merges: Vec<(u32, u32, u32)> = Vec::new();
        for (ln, line) in lines.enumerate() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("V") => {
                    let id: usize = it
                        .next()
                        .ok_or_else(|| format!("dòng {}: thiếu id", ln + 2))?
                        .parse()
                        .map_err(|_| format!("dòng {}: id lỗi", ln + 2))?;
                    let hx = it.next().ok_or_else(|| format!("dòng {}: thiếu hex", ln + 2))?;
                    let bytes = hex_decode(hx).map_err(|e| format!("dòng {}: {}", ln + 2, e))?;
                    if id != vocab.len() {
                        return Err(format!("dòng {}: id vocab không liên tiếp", ln + 2));
                    }
                    vocab.push(bytes);
                }
                Some("M") => {
                    let _rank: usize = it
                        .next()
                        .ok_or_else(|| format!("dòng {}: thiếu rank", ln + 2))?
                        .parse()
                        .map_err(|_| format!("dòng {}: rank lỗi", ln + 2))?;
                    let a: u32 = it
                        .next()
                        .ok_or_else(|| format!("dòng {}: thiếu a", ln + 2))?
                        .parse()
                        .map_err(|_| format!("dòng {}: a lỗi", ln + 2))?;
                    let b: u32 = it
                        .next()
                        .ok_or_else(|| format!("dòng {}: thiếu b", ln + 2))?
                        .parse()
                        .map_err(|_| format!("dòng {}: b lỗi", ln + 2))?;
                    let nid: u32 = it
                        .next()
                        .ok_or_else(|| format!("dòng {}: thiếu new id", ln + 2))?
                        .parse()
                        .map_err(|_| format!("dòng {}: new id lỗi", ln + 2))?;
                    merges.push((a, b, nid));
                }
                Some(other) => return Err(format!("dòng {}: bản ghi lạ '{}'", ln + 2, other)),
                None => {}
            }
        }
        if vocab.len() < FIRST_MERGE_ID as usize {
            return Err("vocab quá nhỏ".into());
        }
        let mut tok = BpeTokenizer {
            vocab,
            merges: Vec::new(),
            ranks: HashMap::new(),
            cache: RefCell::new(HashMap::new()),
            normalize: true,
        };
        tok.set_merges(merges);
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORPUS: &str = "\
Hôm nay trời đẹp, nắng vàng trải khắp cánh đồng. Hôm nay trời mát, gió nhẹ thổi qua hàng cây.
Học sinh chải khỏe, học giỏi. Tiếng Việt là ngôn ngữ giàu đẹp của dân tộc Việt Nam.
Xin chào! Bạn khỏe không? Tôi tên là BAMBOO, trợ lý tiếng Việt viết bằng Rust thuần.
Hello world! This is a tiny byte-level BPE tokenizer written in pure Rust with zero dependencies.
The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog again.
Rust is a systems programming language focused on safety, speed, and concurrency.
Hôm nay trời đẹp, tôi đi học. Ngày mai trời mát, tôi đi chơi. Hôm qua trời mưa, tôi ở nhà.
中文 是一个 很 有趣 的 语言。你好，世界！你好，世界！";

    #[test]
    fn tach_manh_kieu_gpt2() {
        let parts = pretokenize("Hello, world! 12345 giá 50000đ");
        assert_eq!(parts, vec!["Hello", ",", " world", "!", " 123", "45", " giá", " 500", "00", "đ"]);
        let parts2 = pretokenize("  hai  dấu cách\nxuống dòng");
        assert_eq!(parts2, vec!["  ", "hai", "  ", "dấu", " cách", "\n", "xuống", " dòng"]);
    }

    #[test]
    fn huan_luyen_va_roundtrip_da_ngon_ngu() {
        let tok = BpeTokenizer::train(CORPUS, 360);
        assert_eq!(tok.vocab_size(), 360);
        assert!(tok.merges_len() > 0);
        let samples = [
            "Hôm nay trời đẹp, nắng vàng trải khắp cánh đồng.",
            "Xin chào! Bạn khỏe không?",
            "Hello world! This is a tiny BPE tokenizer.",
            "中文 是一个 很 有趣 的 语言。",
            "Câu chưa từng thấy: Ủn ỉn con lợn 🐖 nhảy qua hàng rào!",
            "  nhiều   khoảng trắng\nvà xuống dòng\tTab",
        ];
        for s in samples {
            let ids = tok.encode(s);
            assert!(!ids.is_empty(), "rỗng: {}", s);
            assert_eq!(tok.decode(&ids), s, "roundtrip sai: {}", s);
        }
        // Trong miền dữ liệu huấn luyện: token phải ít hơn hẳn số byte.
        let ids = tok.encode("Hôm nay trời đẹp, nắng vàng trải khắp cánh đồng.");
        let bytes = "Hôm nay trời đẹp, nắng vàng trải khắp cánh đồng.".len();
        assert!(ids.len() * 2 < bytes, "nén kém: {} token / {} byte", ids.len(), bytes);
    }

    #[test]
    fn chuan_hoa_tieng_viet_nfd_cung_id_voi_nfc() {
        let tok = BpeTokenizer::train(CORPUS, 360);
        let nfc = "Tiếng Việt giàu đẹp";
        let nfd = "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t gia\u{0300}u đe\u{0323}p";
        assert_eq!(tok.encode(nfd), tok.encode(nfc));
        // Tắt chuẩn hoá thì mã hoá khác đi (vì byte khác).
        let mut raw = tok.clone();
        raw.normalize = false;
        assert_ne!(raw.encode(nfd), raw.encode(nfc));
    }

    #[test]
    fn token_dac_biet_va_giai_ma() {
        let tok = BpeTokenizer::train(CORPUS, 300);
        let ids = tok.encode_with_specials("<|user|>xin chào<|assistant|>chào bạn<|endoftext|>");
        assert_eq!(ids[0], SPECIAL_USER);
        assert!(ids.contains(&SPECIAL_ASSISTANT));
        assert_eq!(*ids.last().unwrap(), SPECIAL_END_OF_TEXT);
        let text = tok.decode(&ids);
        assert!(text.starts_with("<|user|>"));
        assert!(text.ends_with("<|endoftext|>"));
        assert_eq!(tok.special_id("<|assistant|>"), Some(SPECIAL_ASSISTANT));
    }

    #[test]
    fn luu_va_nap_lai_giong_het() {
        let tok = BpeTokenizer::train(CORPUS, 340);
        let path = std::env::temp_dir().join(format!("bamboo_tok_test_{}.tok", std::process::id()));
        tok.save(&path).expect("lưu được");
        let loaded = BpeTokenizer::load(&path).expect("nạp được");
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.vocab_size(), tok.vocab_size());
        assert_eq!(loaded.merges_len(), tok.merges_len());
        for s in ["Hôm nay trời mát, gió nhẹ thổi qua hàng cây.", "Hello world! 12345", "中文 你好"] {
            assert_eq!(loaded.encode(s), tok.encode(s), "encode khác sau khi nạp: {}", s);
        }
    }

    #[test]
    fn vocab_rat_nho_khong_merge_van_roundtrip() {
        let tok = BpeTokenizer::train("abc abc abc", 260);
        assert_eq!(tok.vocab_size(), 260);
        assert_eq!(tok.merges_len(), 0);
        assert_eq!(tok.decode(&tok.encode("abc xyz 🎉")), "abc xyz 🎉");
    }
}
