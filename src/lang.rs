//! Nhận diện ngôn ngữ của câu hỏi: tiếng Việt (vi), tiếng Anh (en), tiếng Trung (zh).
//! Không dùng thư viện ngoài — chỉ dựa trên ký tự đặc trưng và các từ cửa ngõ phổ biến.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Lang {
    Vi,
    En,
    Zh,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::Vi => "vi",
            Lang::En => "en",
            Lang::Zh => "zh",
        }
    }

}

/// Ký tự Hán (CJK Unified Ideographs + mở rộng A + dấu câu toàn phần).
pub fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF)
}

/// Ký tự chỉ có trong tiếng Việt (dấu mũ, móc, gạch ngang hoặc dấu thanh):
/// bỏ dấu mà ký tự thay đổi thì đó là dấu riêng của tiếng Việt.
pub fn is_vi_mark(c: char) -> bool {
    crate::text::fold_char(c) != c
}

const VI_HINTS: &[&str] = &[
    "khong", "cua", "la", "gi", "toi", "ban", "cho", "nao", "bao", "nhieu", "duoc", "nguoi", "nuoc",
    "viet", "nam", "xin", "chao", "cam", "on", "the", "hay", "muon", "biet", "lam", "sao", "the",
    "co", "khong", "day", "nhe", "nha", "vay", "roi", "chua", "nua", "dau", "ai", "thu", "do",
    "vua", "hoi", "ngay", "hom", "nay", "mai", "gio", "phut", "tinh", "viet", "ham", "bang",
];

const EN_HINTS: &[&str] = &[
    "the", "is", "are", "was", "were", "what", "which", "who", "how", "when", "where", "why", "of",
    "to", "and", "or", "do", "does", "did", "can", "could", "you", "your", "i", "my", "me", "we",
    "it", "this", "that", "be", "with", "by", "from", "as", "please", "tell", "about", "have",
    "has", "will", "would", "should", "there", "they", "he", "she", "his", "her", "its", "not",
    "hello", "hi", "thanks", "thank", "name", "mean", "means", "say", "capital", "write", "code",
    "past", "tense", "participle", "equal", "times", "plus", "minus", "squared", "cubed",
];

/// Nhận diện ngôn ngữ của một câu. Câu có chữ Hán → tiếng Trung; có dấu riêng tiếng Việt → tiếng Việt;
/// còn lại đếm từ cửa ngõ tiếng Việt (đã bỏ dấu) so với tiếng Anh.
pub fn detect(raw: &str) -> Lang {
    let mut cjk = 0usize;
    let mut vi_marks = 0usize;
    let mut latin = 0usize;
    for c in raw.chars() {
        if is_cjk(c) {
            cjk += 1;
        } else if c.is_alphabetic() {
            latin += 1;
            if is_vi_mark(c) {
                vi_marks += 1;
            }
        }
    }
    if cjk > 0 && cjk * 4 >= (cjk + latin) / 3 {
        return Lang::Zh;
    }
    if vi_marks > 0 {
        return Lang::Vi;
    }
    let words: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| crate::text::fold(w))
        .collect();
    let mut vi_hits = 0usize;
    let mut en_hits = 0usize;
    for w in &words {
        if VI_HINTS.contains(&w.as_str()) {
            vi_hits += 1;
        }
        if EN_HINTS.contains(&w.as_str()) {
            en_hits += 1;
        }
    }
    if vi_hits > en_hits {
        Lang::Vi
    } else if en_hits > 0 {
        Lang::En
    } else if words.is_empty() {
        Lang::Vi
    } else {
        // Câu không dấu, không từ cửa ngõ (ví dụ chỉ có số hoặc tên riêng): mặc định tiếng Việt.
        Lang::Vi
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nhan_dien_ba_ngon_ngu() {
        assert_eq!(detect("Thủ đô của Việt Nam là gì?"), Lang::Vi);
        assert_eq!(detect("thu do cua viet nam la gi"), Lang::Vi);
        assert_eq!(detect("What is the capital of France?"), Lang::En);
        assert_eq!(detect("what does apple mean in vietnamese"), Lang::En);
        assert_eq!(detect("法国的首都是哪里？"), Lang::Zh);
        assert_eq!(detect("apple 用中文怎么说"), Lang::Zh);
        assert_eq!(detect("3 + 4"), Lang::Vi);
    }

    #[test]
    fn cjk_va_dau_tieng_viet() {
        assert!(is_cjk('中'));
        assert!(!is_cjk('a'));
        assert!(is_vi_mark('đ') && is_vi_mark('ẩ') && is_vi_mark('ư'));
        assert!(!is_vi_mark('a'));
    }
}
