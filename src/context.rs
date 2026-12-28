//! Bộ nhớ ngữ cảnh hội thoại: lưu các lượt hỏi–đáp trong phiên, sức chứa **1.000.000 token**
//! (CONTEXT_TOKENS). Khi đầy, lượt cũ nhất bị loại trước (FIFO). Ngoài việc nhớ câu ngay trước,
//! bộ nhớ còn tra cứu được theo từ khoá ("lúc nãy tôi nói gì về ...").
//!
//! Đây là bộ nhớ *lưu trữ và tra cứu từ khoá*, không phải cơ chế attention của transformer:
//! mô hình không suy luận trên toàn bộ 1 triệu token cùng lúc, mà tìm lại các lượt liên quan.

use std::collections::VecDeque;

use crate::lang::Lang;
use crate::text::{fold_token, is_content, tokenize};

/// Sức chứa ngữ cảnh mặc định của mô hình: 1 triệu token.
pub const CONTEXT_TOKENS: usize = 1_000_000;

#[derive(Clone, Debug)]
pub struct Turn {
    pub q: String,
    pub a: String,
    #[allow(dead_code)]
    pub lang: Lang,
    pub tokens: usize,
}

pub struct ContextMemory {
    capacity: usize,
    turns: VecDeque<Turn>,
    tokens: usize,
    evicted: usize,
}

/// Đếm token gần đúng: mỗi từ (dải ký tự không phải chữ Hán, ngăn bởi khoảng trắng/dấu câu) là 1 token;
/// mỗi chữ Hán là 1 token. Đủ ổn định để quản lý sức chứa bộ nhớ.
pub fn count_tokens(s: &str) -> usize {
    let mut n = 0usize;
    let mut in_word = false;
    for c in s.chars() {
        if crate::lang::is_cjk(c) {
            n += 1;
            in_word = false;
        } else if c.is_alphanumeric() {
            if !in_word {
                n += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    n
}

impl ContextMemory {
    pub fn new() -> Self {
        Self::with_capacity(CONTEXT_TOKENS)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        ContextMemory { capacity, turns: VecDeque::new(), tokens: 0, evicted: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn tokens_used(&self) -> usize {
        self.tokens
    }

    pub fn len(&self) -> usize {
        self.turns.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    pub fn evicted(&self) -> usize {
        self.evicted
    }

    #[allow(dead_code)]
    pub fn last(&self) -> Option<&Turn> {
        self.turns.back()
    }

    /// Ghi thêm một lượt hỏi–đáp; nếu vượt sức chứa thì loại lượt cũ nhất cho đến khi đủ chỗ.
    pub fn push(&mut self, q: &str, a: &str, lang: Lang) -> usize {
        let tokens = count_tokens(q) + count_tokens(a);
        if tokens > self.capacity {
            // Lượt dài hơn cả bộ nhớ: cắt bớt cho vừa để không bao giờ vượt sức chứa.
            let q_keep = truncate_tokens(q, self.capacity / 2);
            let a_keep = truncate_tokens(a, self.capacity - count_tokens(&q_keep));
            return self.push(&q_keep, &a_keep, lang);
        }
        while self.tokens + tokens > self.capacity {
            match self.turns.pop_front() {
                Some(old) => {
                    self.tokens -= old.tokens;
                    self.evicted += 1;
                }
                None => break,
            }
        }
        self.tokens += tokens;
        self.turns.push_back(Turn { q: q.to_string(), a: a.to_string(), lang, tokens });
        tokens
    }

    /// Tìm lượt cũ gần nhất có nhiều từ khoá nội dung trùng với truy vấn (không tính lượt cuối cùng
    /// nếu `skip_last`). Trả về (lượt, số từ khoá trùng).
    ///
    /// Ngoài khớp từng từ, còn khớp tên ghép viết liền: "Vietnam" khớp với "Việt Nam" (viet + nam).
    pub fn search(&self, query: &str, min_hits: usize) -> Option<(&Turn, usize)> {
        let keys: Vec<String> = tokenize(query).iter().map(|t| fold_token(t)).filter(|t| is_content(t)).collect();
        if keys.is_empty() {
            return None;
        }
        let turn_words = |t: &Turn| -> (Vec<String>, Vec<String>) {
            let hay = format!("{} {}", t.q, t.a);
            let words: Vec<String> = tokenize(&hay).iter().map(|x| fold_token(x)).collect();
            let joined = joined_pairs(&words);
            (words, joined)
        };
        let mut best: Option<(&Turn, usize, f64)> = None;
        for turn in self.turns.iter().rev() {
            let (hay_folded, hay_joined) = turn_words(turn);
            let has = |words: &[String], joined: &[String], k: &str| {
                words.iter().any(|h| h == k) || joined.iter().any(|j| j == k)
            };
            let matched: Vec<&String> = keys.iter().filter(|k| has(&hay_folded, &hay_joined, k)).collect();
            if matched.len() < min_hits {
                continue;
            }
            // Từ khoá càng hiếm trong lịch sử hội thoại càng quan trọng (giống IDF):
            // "Pháp" chỉ xuất hiện ở một lượt sẽ thắng "nước" xuất hiện ở nhiều lượt.
            let mut score = 0.0f64;
            for k in &matched {
                let df = self
                    .turns
                    .iter()
                    .filter(|t| {
                        let (w, j) = turn_words(t);
                        has(&w, &j, k)
                    })
                    .count()
                    .max(1) as f64;
                let tf = hay_folded.iter().filter(|x| *x == *k).count().max(
                    hay_joined.iter().filter(|x| *x == *k).count(),
                ).min(3) as f64;
                score += tf / df;
            }
            if best.map_or(true, |(_, _, b)| score > b + 1e-9) {
                best = Some((turn, matched.len(), score));
            }
        }
        best.map(|(t, hits, _)| (t, hits))
    }

    /// Lấy `n` lượt hỏi–đáp gần nhất (cũ → mới) để làm ngữ cảnh cho AI local.
    pub fn recent(&self, n: usize) -> Vec<(String, String)> {
        let skip = self.turns.len().saturating_sub(n);
        self.turns.iter().skip(skip).map(|t| (t.q.clone(), t.a.clone())).collect()
    }
}

/// Các cặp từ đứng cạnh nhau viết liền (dùng để khớp "Vietnam" với "Việt Nam").
fn joined_pairs(words: &[String]) -> Vec<String> {
    words
        .windows(2)
        .filter(|w| w[0].len() >= 2 && w[1].len() >= 2)
        .map(|w| format!("{}{}", w[0], w[1]))
        .collect()
}

fn truncate_tokens(s: &str, max_tokens: usize) -> String {
    let mut n = 0usize;
    let mut in_word = false;
    let mut out = String::new();
    for c in s.chars() {
        let is_cjk = crate::lang::is_cjk(c);
        let alnum = c.is_alphanumeric();
        let starts = if is_cjk { true } else { alnum && !in_word };
        if starts {
            if n >= max_tokens {
                break;
            }
            n += 1;
        }
        in_word = alnum && !is_cjk;
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suc_chua_mac_dinh_la_mot_trieu_token() {
        let ctx = ContextMemory::new();
        assert_eq!(ctx.capacity(), 1_000_000);
        assert_eq!(CONTEXT_TOKENS, 1_000_000);
        assert!(ctx.is_empty());
    }

    #[test]
    fn dem_token_ba_ngon_ngu() {
        assert_eq!(count_tokens("xin chào bạn"), 3);
        assert_eq!(count_tokens("hello world"), 2);
        assert_eq!(count_tokens("法国的首都是哪里"), 8);
        assert_eq!(count_tokens(""), 0);
    }

    #[test]
    fn loai_luot_cu_khi_vuot_suc_chua() {
        let mut ctx = ContextMemory::with_capacity(20);
        for i in 0..10 {
            ctx.push(&format!("câu hỏi số {}", i), "câu trả lời ngắn", Lang::Vi);
        }
        assert!(ctx.tokens_used() <= 20);
        assert!(ctx.evicted() > 0);
        let last = ctx.last().unwrap();
        assert!(last.q.contains("số 9"));
        assert!(ctx.len() < 10);
    }

    #[test]
    fn luot_qua_dai_bi_cat_cho_vua() {
        let mut ctx = ContextMemory::with_capacity(10);
        let long_q: String = std::iter::repeat("từ").take(50).collect::<Vec<_>>().join(" ");
        let long_a: String = std::iter::repeat("đáp").take(50).collect::<Vec<_>>().join(" ");
        ctx.push(&long_q, &long_a, Lang::Vi);
        assert!(ctx.tokens_used() <= 10);
        assert_eq!(ctx.len(), 1);
    }

    #[test]
    fn tra_cuu_theo_tu_khoa_tim_lai_luot_cu() {
        let mut ctx = ContextMemory::new();
        ctx.push("thủ đô của Pháp là gì", "Paris là thủ đô của Pháp.", Lang::Vi);
        ctx.push("thủ đô của Việt Nam là gì", "Hà Nội là thủ đô của Việt Nam.", Lang::Vi);
        ctx.push("cách nấu phở bò", "Nước dùng ninh xương bò nhiều giờ.", Lang::Vi);
        ctx.push("chào bạn", "Chào bạn!", Lang::Vi);
        let (turn, hits) = ctx.search("lúc nãy tôi nói gì về nước Pháp", 1).expect("phải tìm lại được");
        assert!(turn.q.contains("Pháp"));
        assert!(hits >= 1);
        // Tên ghép tiếng Việt viết liền kiểu tiếng Anh vẫn khớp: "Vietnam" ↔ "Việt Nam".
        let (turn2, _) = ctx.search("What did I say about Vietnam?", 1).expect("phải khớp tên viết liền");
        assert!(turn2.q.contains("Việt Nam"));
        assert!(ctx.search("xyzabc không khớp gì", 1).is_none());
    }
}
