//! Bộ sinh ngôn ngữ n-gram (trigram → bigram → bigram đầu câu) có lấy mẫu theo nhiệt độ.
//! Đây là mô hình Markov bậc 2: không mạng nơ-ron, chỉ là bảng đếm tần suất cặp/triple từ.

use std::collections::HashMap;

use crate::rng::Rng;
use crate::text::tokenize;

const BOS: &str = "<s>";
const EOS: &str = "</s>";

pub struct Ngram {
    uni: HashMap<String, u32>,
    bi: HashMap<String, HashMap<String, u32>>,
    tri: HashMap<String, HashMap<String, u32>>,
    total: u64,
}

impl Ngram {
    pub fn new() -> Self {
        Ngram {
            uni: HashMap::new(),
            bi: HashMap::new(),
            tri: HashMap::new(),
            total: 0,
        }
    }

    /// Học từ một đoạn văn: tách câu theo . ! ? ; xuống dòng, rồi đếm n-gram.
    pub fn train_text(&mut self, text: &str) {
        for sentence in split_sentences(text) {
            let toks = tokenize(&sentence);
            if toks.is_empty() {
                continue;
            }
            let mut seq: Vec<&str> = Vec::with_capacity(toks.len() + 3);
            seq.push(BOS);
            seq.push(BOS);
            for t in &toks {
                seq.push(t.as_str());
            }
            seq.push(EOS);
            for i in 2..seq.len() {
                let w = seq[i];
                let p1 = seq[i - 1];
                let p2 = seq[i - 2];
                *self.uni.entry(w.to_string()).or_insert(0) += 1;
                *self.bi.entry(p1.to_string()).or_default().entry(w.to_string()).or_insert(0) += 1;
                *self
                    .tri
                    .entry(format!("{} {}", p2, p1))
                    .or_default()
                    .entry(w.to_string())
                    .or_insert(0) += 1;
                self.total += 1;
            }
        }
    }

    /// (số unigram, số cặp bigram, số cặp trigram, tổng số lượt đếm)
    pub fn stats(&self) -> (usize, usize, usize, u64) {
        let bi: usize = self.bi.values().map(|m| m.len()).sum();
        let tri: usize = self.tri.values().map(|m| m.len()).sum();
        (self.uni.len(), bi, tri, self.total)
    }

    fn sample(&self, m: &HashMap<String, u32>, temp: f32, rng: &mut Rng) -> Option<String> {
        // Sắp xếp theo khóa để việc lấy mẫu tất định (HashMap có thứ tự ngẫu nhiên).
        let mut items: Vec<(&String, &u32)> = m.iter().collect();
        items.sort_by(|a, b| a.0.cmp(b.0));
        let inv = 1.0 / temp.max(0.05);
        let mut weights: Vec<f32> = Vec::with_capacity(items.len());
        let mut total = 0.0f32;
        for (_, &c) in &items {
            let w = (c as f32).powf(inv);
            weights.push(w);
            total += w;
        }
        if total <= 0.0 {
            return None;
        }
        let mut r = rng.next_f32() * total;
        for (i, w) in weights.iter().enumerate() {
            if r < *w {
                return Some(items[i].0.clone());
            }
            r -= *w;
        }
        items.last().map(|(k, _)| (*k).clone())
    }

    /// Sinh tiếp văn bản từ các token `seed` (đã tách từ, chữ thường).
    /// Chỉ nối tiếp theo trigram đã học; khi không còn trigram nào thì dừng câu
    /// thay vì nhảy sang câu khác. Nếu seed hoàn toàn lạ (không có mẫu nối tiếp)
    /// thì bắt đầu một câu mới từ đầu.
    pub fn generate(&self, seed: &[String], max_len: usize, temp: f32, rng: &mut Rng) -> String {
        let mut out: Vec<String> = Vec::new();
        let mut p2 = BOS.to_string();
        let mut p1 = BOS.to_string();
        for t in seed {
            if out.len() >= max_len {
                break;
            }
            out.push(t.clone());
            p2 = std::mem::replace(&mut p1, t.clone());
        }
        let seed_len = out.len();
        let mut restarted = false;
        let mut guard = 0usize;
        while out.len() < max_len && guard < max_len * 4 {
            guard += 1;
            let key = format!("{} {}", p2, p1);
            let mut cands = self.tri.get(&key);
            if cands.map_or(true, |m| m.is_empty()) {
                if out.len() == seed_len && !restarted {
                    restarted = true;
                    out.clear();
                    p1 = BOS.to_string();
                    cands = self.tri.get(&format!("{} {}", BOS, BOS));
                    if cands.map_or(true, |m| m.is_empty()) {
                        cands = self.bi.get(BOS);
                    }
                } else {
                    break;
                }
            }
            let Some(m) = cands else { break };
            let Some(next) = self.sample(m, temp, rng) else { break };
            if next == EOS {
                break;
            }
            // chặn lặp cùng một từ 3 lần liền
            if out.len() >= 2 && out[out.len() - 1] == next && out[out.len() - 2] == next {
                break;
            }
            out.push(next.clone());
            p2 = std::mem::replace(&mut p1, next);
        }
        if out.is_empty() {
            return String::new();
        }
        let mut s = out.join(" ");
        let mut chars = s.chars();
        if let Some(first) = chars.next() {
            let mut r = first.to_uppercase().to_string();
            r.push_str(chars.as_str());
            s = r;
        }
        s.push('.');
        s
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if matches!(c, '.' | '!' | '?' | ';' | '\n' | '\r') {
            if !cur.trim().is_empty() {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Ngram {
        let mut n = Ngram::new();
        n.train_text("Hôm nay trời đẹp. Hôm nay trời xanh. Ngày mai trời mưa. Mùa thu Hà Nội đẹp.");
        n
    }

    #[test]
    fn hoc_duoc_ngram() {
        let n = model();
        let (uni, bi, tri, total) = n.stats();
        assert!(uni > 5 && bi > 5 && tri > 5);
        assert!(total > 15);
        // "Hôm nay" luôn đi với "trời" trong kho dữ liệu
        let cands = n.tri.get("hôm nay").expect("phải có trigram 'hôm nay'");
        assert_eq!(cands.get("trời"), Some(&2));
    }

    #[test]
    fn sinh_van_ban_tat_dinh_va_hop_le() {
        let n = model();
        let seed: Vec<String> = vec!["hôm".into(), "nay".into()];
        let a = n.generate(&seed, 12, 0.8, &mut Rng::new(7));
        let b = n.generate(&seed, 12, 0.8, &mut Rng::new(7));
        assert_eq!(a, b);
        assert!(a.starts_with("Hôm nay"), "got: {}", a);
        assert!(a.ends_with('.'));
        assert!(a.split_whitespace().count() <= 13);
        // mọi từ sinh ra đều thuộc từ vựng đã học
        for w in a.trim_end_matches('.').split_whitespace() {
            assert!(n.uni.contains_key(&w.to_lowercase()), "từ lạ: {}", w);
        }
    }

    #[test]
    fn seed_la_khong_lam_panic() {
        let n = model();
        let out = n.generate(&["zzz".into()], 8, 0.8, &mut Rng::new(1));
        assert!(out.ends_with('.'));
        let empty = n.generate(&[], 8, 0.8, &mut Rng::new(1));
        assert!(!empty.is_empty());
    }
}
