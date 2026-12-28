//! Từ điển vốn từ 3 ngôn ngữ (Việt, Anh, Trung) — 231.832 từ, nhúng thẳng vào tệp thực thi.
//! Dùng để thống kê vốn từ, kiểm tra một từ có thuộc ngôn ngữ hay không và gợi ý sửa lỗi gõ
//! (khoảng cách sửa 1 ký tự) khi từ đó không có trong từ vựng của kho tri thức.
//!
//! Lưu ý: đây là danh sách *từ*, không phải tri thức — mô hình không suy ra nghĩa của từ chỉ vì
//! từ đó nằm trong từ điển.

use crate::lang::Lang;
use crate::text::fold;

const LEX_EN: &str = include_str!("../data/lexicon/en.txt");
const LEX_ZH: &str = include_str!("../data/lexicon/zh.txt");
const LEX_VI: &str = include_str!("../data/lexicon/vi.txt");

pub struct Lexicon {
    en: Vec<&'static str>,
    zh: Vec<&'static str>,
    vi: Vec<&'static str>,
    /// Dạng bỏ dấu của từ tiếng Việt, đã sắp xếp, để tra cứu / gợi ý sửa lỗi.
    vi_folded: Vec<String>,
}

fn lines_sorted(text: &'static str) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    v.sort_unstable();
    v.dedup();
    v
}

impl Lexicon {
    /// Từ điển dùng chung cho cả tiến trình (nạp một lần, đọc không cần khoá).
    pub fn shared() -> &'static Lexicon {
        static SHARED: std::sync::OnceLock<Lexicon> = std::sync::OnceLock::new();
        SHARED.get_or_init(Lexicon::load)
    }

    pub fn load() -> Self {
        let en = lines_sorted(LEX_EN);
        let zh = lines_sorted(LEX_ZH);
        let vi = lines_sorted(LEX_VI);
        let mut vi_folded: Vec<String> = vi.iter().map(|w| fold(w)).collect();
        vi_folded.sort_unstable();
        vi_folded.dedup();
        Lexicon { en, zh, vi, vi_folded }
    }

    pub fn count(&self, lang: Lang) -> usize {
        match lang {
            Lang::En => self.en.len(),
            Lang::Zh => self.zh.len(),
            Lang::Vi => self.vi.len(),
        }
    }

    pub fn total(&self) -> usize {
        self.en.len() + self.zh.len() + self.vi.len()
    }

    /// Từ (đã viết thường) có nằm trong từ điển của ngôn ngữ không.
    pub fn contains(&self, lang: Lang, word: &str) -> bool {
        let w = word.to_lowercase();
        match lang {
            Lang::En => self.en.binary_search(&w.as_str()).is_ok(),
            Lang::Zh => self.zh.binary_search(&w.as_str()).is_ok(),
            Lang::Vi => {
                if self.vi.binary_search(&w.as_str()).is_ok() {
                    return true;
                }
                let f = fold(&w);
                self.vi_folded.binary_search(&f).is_ok()
            }
        }
    }

    /// Gợi ý sửa lỗi gõ: tìm từ trong từ điển (tiếng Anh hoặc tiếng Việt) cách từ đã bỏ dấu
    /// đúng một phép sửa (xóa / thêm / thay / đảo ký tự). Trả về từ gốc (có dấu với tiếng Việt).
    pub fn suggest(&self, lang: Lang, folded_word: &str) -> Option<String> {
        let w = folded_word;
        if w.chars().count() < 3 || !w.is_ascii() {
            return None;
        }
        let (dict, folded): (&[&'static str], Option<&[String]>) = match lang {
            Lang::En => (&self.en, None),
            Lang::Vi => (&self.vi, Some(&self.vi_folded)),
            Lang::Zh => return None,
        };
        let find = |cand: &str| -> Option<String> {
            if let Some(f) = folded {
                if let Ok(i) = f.binary_search(&cand.to_string()) {
                    return Some(self.vi[i].to_string());
                }
                None
            } else if let Ok(i) = dict.binary_search(&cand) {
                Some(dict[i].to_string())
            } else {
                None
            }
        };
        let chars: Vec<char> = w.chars().collect();
        let n = chars.len();
        let letters: Vec<char> = ('a'..='z').collect();

        // 1. Xóa một ký tự
        for i in 0..n {
            let mut s: String = chars[..i].iter().collect();
            s.extend(&chars[i + 1..]);
            if let Some(hit) = find(&s) {
                return Some(hit);
            }
        }
        // 2. Thay một ký tự
        for i in 0..n {
            for &c in &letters {
                if c == chars[i] {
                    continue;
                }
                let mut s: String = chars[..i].iter().collect();
                s.push(c);
                s.extend(&chars[i + 1..]);
                if let Some(hit) = find(&s) {
                    return Some(hit);
                }
            }
        }
        // 3. Thêm một ký tự
        for i in 0..=n {
            for &c in &letters {
                let mut s: String = chars[..i].iter().collect();
                s.push(c);
                s.extend(&chars[i..]);
                if let Some(hit) = find(&s) {
                    return Some(hit);
                }
            }
        }
        // 4. Đảo hai ký tự kề nhau
        for i in 0..n.saturating_sub(1) {
            let mut s: String = chars[..i].iter().collect();
            s.push(chars[i + 1]);
            s.push(chars[i]);
            s.extend(&chars[i + 2..]);
            if let Some(hit) = find(&s) {
                return Some(hit);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tu_dien_du_lon_va_tra_cuu_dung() {
        let lex = Lexicon::load();
        assert!(lex.total() > 100_000, "tổng từ = {}", lex.total());
        assert!(lex.count(Lang::En) >= 90_000);
        assert!(lex.count(Lang::Zh) >= 50_000);
        assert!(lex.count(Lang::Vi) >= 50_000);
        assert!(lex.contains(Lang::En, "apple"));
        assert!(lex.contains(Lang::Zh, "苹果"));
        assert!(lex.contains(Lang::Vi, "việt"));
        assert!(!lex.contains(Lang::Vi, "xyzabc"));
        assert!(!lex.contains(Lang::En, "zzzzzz"));
    }

    #[test]
    fn goi_y_sua_loi_go() {
        let lex = Lexicon::load();
        let en = lex.suggest(Lang::En, "aple").expect("phải gợi ý được từ tiếng Anh");
        assert!(["ale", "able", "axle", "apple", "ape"].contains(&en.as_str()), "gợi ý = {}", en);
        let en2 = lex.suggest(Lang::En, "beautifull").expect("phải gợi ý được beautiful");
        assert_eq!(en2, "beautiful");
        let vi = lex.suggest(Lang::Vi, "vietj").or_else(|| lex.suggest(Lang::Vi, "vietn"));
        assert!(vi.is_some());
        assert!(lex.suggest(Lang::En, "zzzzzzzz").is_none());
        assert!(lex.suggest(Lang::En, "ab").is_none());
    }
}
