//! Tiền xử lý văn bản tiếng Việt: chuẩn hóa, bỏ dấu, tách từ, danh sách từ dừng.
//! Không dùng thư viện ngoài — mọi bảng ký tự được viết tay.

/// Bỏ dấu một ký tự tiếng Việt (đã viết thường) về chữ cái gốc.
pub fn fold_char(c: char) -> char {
    match c {
        'à' | 'á' | 'ạ' | 'ả' | 'ã' | 'â' | 'ầ' | 'ấ' | 'ậ' | 'ẩ' | 'ẫ' | 'ă' | 'ằ' | 'ắ' | 'ặ' | 'ẳ' | 'ẵ' => 'a',
        'è' | 'é' | 'ẹ' | 'ẻ' | 'ẽ' | 'ê' | 'ề' | 'ế' | 'ệ' | 'ể' | 'ễ' => 'e',
        'ì' | 'í' | 'ị' | 'ỉ' | 'ĩ' => 'i',
        'ò' | 'ó' | 'ọ' | 'ỏ' | 'õ' | 'ô' | 'ồ' | 'ố' | 'ộ' | 'ổ' | 'ỗ' | 'ơ' | 'ờ' | 'ớ' | 'ợ' | 'ở' | 'ỡ' => 'o',
        'ù' | 'ú' | 'ụ' | 'ủ' | 'ũ' | 'ư' | 'ừ' | 'ứ' | 'ự' | 'ử' | 'ữ' => 'u',
        'ỳ' | 'ý' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
        'đ' => 'd',
        // Viết hoa (phòng khi gọi trực tiếp, không qua to_lowercase)
        'À' | 'Á' | 'Ạ' | 'Ả' | 'Ã' | 'Â' | 'Ầ' | 'Ấ' | 'Ậ' | 'Ẩ' | 'Ẫ' | 'Ă' | 'Ằ' | 'Ắ' | 'Ặ' | 'Ẳ' | 'Ẵ' => 'a',
        'È' | 'É' | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ê' | 'Ề' | 'Ế' | 'Ệ' | 'Ể' | 'Ễ' => 'e',
        'Ì' | 'Í' | 'Ị' | 'Ỉ' | 'Ĩ' => 'i',
        'Ò' | 'Ó' | 'Ọ' | 'Ỏ' | 'Õ' | 'Ô' | 'Ồ' | 'Ố' | 'Ộ' | 'Ổ' | 'Ỗ' | 'Ơ' | 'Ờ' | 'Ớ' | 'Ợ' | 'Ở' | 'Ỡ' => 'o',
        'Ù' | 'Ú' | 'Ụ' | 'Ủ' | 'Ũ' | 'Ư' | 'Ừ' | 'Ứ' | 'Ự' | 'Ử' | 'Ữ' => 'u',
        'Ỳ' | 'Ý' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'y',
        'Đ' => 'd',
        other => other,
    }
}

/// Chuỗi viết thường, đã bỏ dấu.
pub fn fold(s: &str) -> String {
    s.to_lowercase().chars().map(fold_char).collect()
}

/// Tách văn bản thành các token chữ/số (giữ nguyên dấu), viết thường.
/// Chữ Hán không có khoảng trắng nên được tách thành từng chữ (unigram) và từng cặp chữ liền nhau
/// (bigram) để BM25 và siêu vector vẫn so khớp được cụm từ tiếng Trung.
pub fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cjk_run: Vec<char> = Vec::new();
    fn flush_cjk(run: &mut Vec<char>, out: &mut Vec<String>) {
        for c in run.iter() {
            out.push(c.to_string());
        }
        for w in run.windows(2) {
            let mut bg = String::new();
            bg.push(w[0]);
            bg.push(w[1]);
            out.push(bg);
        }
        run.clear();
    }
    for c in s.to_lowercase().chars() {
        if crate::lang::is_cjk(c) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cjk_run.push(c);
        } else if c.is_alphanumeric() {
            if !cjk_run.is_empty() {
                flush_cjk(&mut cjk_run, &mut out);
            }
            cur.push(c);
        } else {
            if !cjk_run.is_empty() {
                flush_cjk(&mut cjk_run, &mut out);
            }
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        }
    }
    if !cjk_run.is_empty() {
        flush_cjk(&mut cjk_run, &mut out);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Bỏ dấu một token đã viết thường.
pub fn fold_token(t: &str) -> String {
    t.chars().map(fold_char).collect()
}

/// Dạng chuẩn để so khớp luật: chữ thường, bỏ dấu, các token nối bằng một dấu cách.
pub fn fold_norm(s: &str) -> String {
    tokenize(&fold(s)).join(" ")
}

/// Từ dừng tiếng Việt (đã bỏ dấu). Danh sách cố ý ngắn và tránh các từ mà dạng
/// bỏ dấu trùng với từ mang nghĩa: "đô" (do), "sao" (ngôi sao), "máy" (may),
/// "chó" (cho), "lá" (la), "quả" (qua), "hồ" (ho), "chị" (chi)...
const STOPWORDS: &[&str] = &[
    "la", "cua", "va", "co", "khong", "duoc", "nhung", "cac", "mot", "o", "tai", "trong", "voi",
    "de", "ma", "thi", "nay", "kia", "ay", "gi", "nao", "the", "a", "nhe", "nha", "vay",
    "bao", "nhieu", "lam", "ra", "vao", "len", "xuong", "cung", "da", "dang", "se", "bi",
    "boi", "vi", "nen", "neu", "khi", "luc", "tu", "den", "toi", "ban", "minh", "chung", "ta",
    "no", "cai", "chiec", "hay", "hoac", "nhu", "deu", "rat", "hon", "nhat", "moi", "tung",
    "chinh", "bang", "theo", "ve", "roi", "nua", "di", "day", "hoi", "biet", "muon", "can",
    "phai", "giup", "gium", "xin", "ai", "dau", "u", "oi", "nhi", "ha", "nhung", "ok", "oke", "uk", "uh", "vang",
    // Tiếng Anh — cố ý tránh các từ mà dạng bỏ dấu trùng từ tiếng Việt có nghĩa:
    // "the" (thể/thế), "do" (đó/độ), "can" (căn/cân/cần), "so" (số), "my" (Mỹ),
    // "an" (ăn), "me" (mẹ), "be" (bé), "it" (ít), "he" (hè), "to" (tô)...
    "is", "are", "was", "were", "what", "which", "who", "whom", "how", "when", "where", "why",
    "of", "and", "or", "does", "did", "could", "would", "should", "will", "you", "your", "i",
    "we", "our", "its", "this", "that", "these", "those", "been", "with", "by", "from", "as",
    "please", "tell", "about", "have", "has", "had", "there", "they", "their", "she", "his", "her",
    "not", "no", "yes", "at", "for", "on", "if",
    // Tiếng Trung (từ để hỏi / trợ từ thường gặp)
    "的", "是", "吗", "呢", "了", "什么", "哪", "哪里", "哪个", "多少", "几", "怎么", "怎样", "请",
    "问", "我", "你", "您", "他", "她", "它", "在", "有", "和", "用", "说", "叫做", "叫做", "等于",
];

pub fn is_stopword(folded: &str) -> bool {
    STOPWORDS.iter().any(|s| *s == folded)
}

/// Token có mang nội dung: không phải từ dừng, dài từ 2 ký tự trở lên hoặc là số.
/// Chữ Hán đơn được tính là token nội dung (trừ từ để hỏi trong danh sách dừng).
pub fn is_content(canonical_token: &str) -> bool {
    let ft = fold_token(canonical_token);
    if is_stopword(&ft) {
        return false;
    }
    if ft.chars().any(crate::lang::is_cjk) {
        return true;
    }
    ft.chars().count() >= 2 || ft.chars().all(|c| c.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_giu_nguyen_do_dai() {
        assert_eq!(fold("Thủ đô của Việt Nam là gì?"), "thu do cua viet nam la gi?");
        assert_eq!(fold("Đường bờ biển"), "duong bo bien");
        assert_eq!(fold("Ăn cơm chưa"), "an com chua");
    }

    #[test]
    fn tokenize_tach_dung() {
        assert_eq!(tokenize("Xin chào, bạn khỏe không?"), vec!["xin", "chào", "bạn", "khỏe", "không"]);
        assert_eq!(tokenize("2 + 3 * 4"), vec!["2", "3", "4"]);
        assert!(tokenize("   ").is_empty());
    }

    #[test]
    fn fold_norm_on_dinh() {
        assert_eq!(fold_norm("  Bạn   KHỎE không?? "), "ban khoe khong");
    }

    #[test]
    fn stopword_va_noi_dung() {
        assert!(is_stopword("cua"));
        assert!(!is_stopword("may")); // "máy" không bị coi là từ dừng
        assert!(is_content("thủ"));
        assert!(is_content("2026"));
        assert!(!is_content("là"));
        assert!(!is_content("a"));
    }
}
