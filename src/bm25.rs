//! Chỉ mục từ khóa BM25 (Okapi) cho tiếng Việt.
//!
//! - Chuẩn hóa không dấu để so khớp chịu được việc người dùng gõ thiếu dấu;
//! - Nếu token trùng cả dấu thì tính trọng số đầy đủ, nếu chỉ trùng khi bỏ dấu
//!   thì nhân hệ số phạt DIACRITIC_PENALTY (giữ được sự phân biệt "má" ≠ "ma");
//! - Câu hỏi của mỗi mục tri thức có trọng số Q_WEIGHT, câu trả lời A_WEIGHT;
//! - Hỗ trợ sửa lỗi gõ (Levenshtein có chặn) dựa trên từ vựng đã thấy.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::text::{fold_token, is_content, tokenize};

const K1: f32 = 1.5;
const B: f32 = 0.75;
const DIACRITIC_PENALTY: f32 = 0.7;

struct Doc {
    len: f32,
    canon: HashMap<String, f32>,  // token còn dấu -> tổng trọng số
    folded: HashMap<String, f32>, // token bỏ dấu -> tổng trọng số
}

struct Posting {
    doc: u32,
    tf: f32,
}

pub struct Hit {
    pub doc: u32,
    pub score: f32,
    pub norm: f32,     // score / tổng IDF của truy vấn (xấp xỉ tỉ lệ truy vấn khớp có trọng số)
    pub coverage: f32, // phần IDF của truy vấn được tài liệu khớp, trong [0, 1]
    pub max_idf: f32,  // IDF lớn nhất trong các token khớp (token "neo" đặc trưng nhất)
}

pub struct Bm25 {
    docs: Vec<Doc>,
    postings: HashMap<String, Vec<Posting>>,
    total_len: f32,
    vocab: HashSet<String>,
}

impl Bm25 {
    pub fn new() -> Self {
        Bm25 {
            docs: Vec::new(),
            postings: HashMap::new(),
            total_len: 0.0,
            vocab: HashSet::new(),
        }
    }

    /// Thêm một tài liệu gồm nhiều trường (văn bản, trọng số trường). Trả về id tài liệu.
    pub fn add_doc(&mut self, fields: &[(&str, f32)]) -> u32 {
        let mut doc = Doc {
            len: 0.0,
            canon: HashMap::new(),
            folded: HashMap::new(),
        };
        for (text, fw) in fields {
            for tok in tokenize(text) {
                if !is_content(&tok) {
                    continue;
                }
                let ft = fold_token(&tok);
                *doc.canon.entry(tok).or_insert(0.0) += *fw;
                *doc.folded.entry(ft).or_insert(0.0) += *fw;
                doc.len += *fw;
            }
        }
        let id = self.docs.len() as u32;
        self.total_len += doc.len;
        for (ft, tf) in &doc.folded {
            self.postings
                .entry(ft.clone())
                .or_default()
                .push(Posting { doc: id, tf: *tf });
            self.vocab.insert(ft.clone());
        }
        self.docs.push(doc);
        id
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    pub fn idf(&self, folded: &str) -> f32 {
        let n = self.docs.len() as f32;
        let df = self.df(folded) as f32;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// Số tài liệu chứa token (đã bỏ dấu).
    pub fn df(&self, folded: &str) -> usize {
        self.postings.get(folded).map_or(0, |p| p.len())
    }

    pub fn has(&self, folded: &str) -> bool {
        self.vocab.contains(folded)
    }

    /// Tìm các tài liệu khớp truy vấn, sắp xếp giảm dần theo điểm BM25.
    pub fn search(&self, q_tokens: &[String]) -> Vec<Hit> {
        if self.docs.is_empty() || q_tokens.is_empty() {
            return Vec::new();
        }
        let n = self.docs.len() as f32;
        let avgdl = (self.total_len / n).max(1e-3);
        let mut score_map: HashMap<u32, f32> = HashMap::new();
        let mut match_map: HashMap<u32, f32> = HashMap::new();
        let mut max_map: HashMap<u32, f32> = HashMap::new();
        let mut idf_sum = 0.0f32;
        let mut seen: HashSet<String> = HashSet::new();

        for qt in q_tokens {
            let ft = fold_token(qt);
            if !seen.insert(ft.clone()) {
                continue;
            }
            // Token không khớp tài liệu nào vẫn được tính vào tổng IDF của truy vấn:
            // nếu bỏ qua, một câu hỏi toàn từ lạ mà chỉ trùng đúng một từ phổ biến
            // sẽ bị chấm điểm cao một cách vô lý.
            let idf = self.idf(&ft);
            idf_sum += idf;
            let Some(plist) = self.postings.get(&ft) else {
                continue;
            };
            for p in plist {
                let doc = &self.docs[p.doc as usize];
                let exact = doc.canon.get(qt).copied().unwrap_or(0.0);
                let tf = exact + (p.tf - exact) * DIACRITIC_PENALTY;
                if tf <= 0.0 {
                    continue;
                }
                let dl = doc.len.max(1.0);
                let s = idf * (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * dl / avgdl));
                *score_map.entry(p.doc).or_insert(0.0) += s;
                *match_map.entry(p.doc).or_insert(0.0) += idf;
                let m = max_map.entry(p.doc).or_insert(0.0);
                if idf > *m {
                    *m = idf;
                }
            }
        }
        if idf_sum <= 0.0 {
            return Vec::new();
        }

        // Chuẩn hóa: điểm tối đa lý thuyết của một truy vấn là khi mọi token đều khớp
        // với tf = 1.0 trong một tài liệu độ dài trung bình, khi đó thừa số BM25 = 1.0.
        // Vì vậy norm = score / tổng IDF (xấp xỉ "tỉ lệ truy vấn được khớp có trọng số").
        let denom = idf_sum.max(1e-6);
        let mut hits: Vec<Hit> = score_map
            .iter()
            .map(|(d, s)| Hit {
                doc: *d,
                score: *s,
                norm: (s / denom).clamp(0.0, 1.0),
                coverage: (match_map.get(d).copied().unwrap_or(0.0) / idf_sum.max(1e-6)).clamp(0.0, 1.0),
                max_idf: max_map.get(d).copied().unwrap_or(0.0),
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        hits
    }

    /// Gợi ý từ đúng trong từ vựng cho một token gõ sai (chỉ khi token chưa có trong từ vựng).
    pub fn suggest(&self, folded_token: &str) -> Option<String> {
        if self.vocab.contains(folded_token) {
            return None;
        }
        let len = folded_token.chars().count();
        if len < 3 {
            return None;
        }
        let maxd = if len <= 5 { 1 } else { 2 };
        let mut best: Option<(f32, String)> = None;
        for v in &self.vocab {
            let vl = v.chars().count();
            if (vl as i32 - len as i32).abs() > maxd as i32 {
                continue;
            }
            if let Some(d) = levenshtein_bounded(folded_token, v, maxd) {
                if d == 0 {
                    continue;
                }
                let score = self.idf(v) / (d as f32);
                if best.as_ref().map_or(true, |(s, _)| score > *s) {
                    best = Some((score, v.clone()));
                }
            }
        }
        best.map(|(_, v)| v)
    }
}

/// Khoảng cách Levenshtein (theo ký tự) có chặn trên; trả None nếu vượt `maxd`.
fn levenshtein_bounded(a: &str, b: &str, maxd: usize) -> Option<usize> {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    if n.abs_diff(m) > maxd {
        return None;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        let mut row_min = cur[0];
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            row_min = row_min.min(cur[j]);
        }
        if row_min > maxd {
            return None;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let d = prev[m];
    if d <= maxd {
        Some(d)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Bm25 {
        let mut idx = Bm25::new();
        idx.add_doc(&[("thủ đô của việt nam là gì", 1.0), ("Hà Nội là thủ đô của Việt Nam.", 0.35)]);
        idx.add_doc(&[("sông nào dài nhất việt nam", 1.0), ("Sông Đồng Nai dài nhất.", 0.35)]);
        idx.add_doc(&[("con mèo kêu thế nào", 1.0), ("Con mèo kêu meo meo.", 0.35)]);
        idx
    }

    #[test]
    fn truy_van_khop_dung_tai_lieu() {
        let idx = corpus();
        let q: Vec<String> = ["thủ", "đô", "việt", "nam"].iter().map(|s| s.to_string()).collect();
        let hits = idx.search(&q);
        assert_eq!(hits[0].doc, 0);
        // tf = 1.0 (câu hỏi) + 0.35 (câu trả lời) nên norm đạt gần tối đa
        assert!(hits[0].norm > 0.9, "norm = {}", hits[0].norm);
        assert!(hits[0].coverage > 0.99);
    }

    #[test]
    fn thieu_dau_van_tim_duoc_nhung_diem_thap_hon() {
        let idx = corpus();
        let co_dau: Vec<String> = ["thủ", "đô", "việt", "nam"].iter().map(|s| s.to_string()).collect();
        let khong_dau: Vec<String> = ["thu", "do", "viet", "nam"].iter().map(|s| s.to_string()).collect();
        let a = idx.search(&co_dau);
        let b = idx.search(&khong_dau);
        assert_eq!(b[0].doc, 0);
        assert!(a[0].score > b[0].score);
    }

    #[test]
    fn tu_khong_lien_quan_khong_khop() {
        let idx = corpus();
        let q: Vec<String> = ["lập", "trình", "rust"].iter().map(|s| s.to_string()).collect();
        assert!(idx.search(&q).is_empty());
    }

    #[test]
    fn sua_loi_go() {
        let idx = corpus();
        assert_eq!(idx.suggest("viet"), None); // đã có trong từ vựng
        assert_eq!(idx.suggest("vietj"), Some("viet".to_string()));
        assert_eq!(idx.suggest("nhatt"), None); // "nhất" là từ dừng nên không có trong từ vựng
        assert_eq!(idx.suggest("ab"), None); // quá ngắn để sửa
        assert_eq!(idx.suggest("zzzzzz"), None);
    }

    #[test]
    fn levenshtein_co_chan() {
        assert_eq!(levenshtein_bounded("nhat", "nhat", 1), Some(0));
        assert_eq!(levenshtein_bounded("nhatt", "nhat", 1), Some(1));
        assert_eq!(levenshtein_bounded("xyz", "nhat", 1), None);
    }
}
