//! Kho tri thức: định dạng văn bản `id :: câu hỏi 1 | câu hỏi 2 => câu trả lời`.
//! Kho gốc được nhúng thẳng vào tệp thực thi bằng include_str! (không cần tệp rời).

pub const SEED_KB: &str = include_str!("../data/kb_vi.txt");
pub const SEED_CORPUS: &str = include_str!("../data/corpus_vi.txt");

#[derive(Clone, Debug)]
pub struct Entry {
    pub id: String,
    pub questions: Vec<String>,
    pub answer: String,
    pub learned: bool,
    /// Ngôn ngữ của câu trả lời (câu hỏi trong kho gốc là tiếng Việt).
    pub lang: crate::lang::Lang,
    /// Mục sinh tự động từ bảng dữ liệu (ưu tiên thấp hơn kho biên soạn tay khi cùng khớp).
    pub world: bool,
}

/// Đọc các dòng tri thức; bỏ qua dòng trống, dòng chú thích (#) và dòng sai định dạng.
pub fn parse_entries(text: &str) -> Vec<Entry> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((head, ans)) = line.split_once("=>") else { continue };
        let Some((id, qs)) = head.split_once("::") else { continue };
        let id = id.trim();
        let answer = ans.trim();
        let questions: Vec<String> = qs
            .split('|')
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty())
            .collect();
        if id.is_empty() || questions.is_empty() || answer.is_empty() {
            continue;
        }
        out.push(Entry {
            id: id.to_string(),
            questions,
            answer: answer.to_string(),
            learned: false,
            lang: crate::lang::Lang::Vi,
            world: false,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dung_dinh_dang() {
        let txt = "# chú thích\n\ngeo-01 :: thủ đô là gì | thủ đô nước nào => Hà Nội.\ndòng rác không có mũi tên\nbad :: thiếu mũi tên\nx :: câu hỏi => \n";
        let es = parse_entries(txt);
        assert_eq!(es.len(), 1);
        assert_eq!(es[0].id, "geo-01");
        assert_eq!(es[0].questions, vec!["thủ đô là gì", "thủ đô nước nào"]);
        assert_eq!(es[0].answer, "Hà Nội.");
    }

    #[test]
    fn kho_goc_hop_le_va_du_lon() {
        let es = parse_entries(SEED_KB);
        assert!(es.len() >= 150, "kho gốc chỉ có {} mục", es.len());
        let mut ids = std::collections::HashSet::new();
        for e in &es {
            assert!(ids.insert(e.id.clone()), "trùng id {}", e.id);
            assert!(!e.questions.is_empty() && !e.answer.is_empty());
            assert!(!e.answer.contains('|'), "câu trả lời {} chứa ký tự |", e.id);
        }
        // mỗi mục phải có ít nhất một câu hỏi chứa token nội dung
        // (câu hỏi toàn từ dừng như "bạn là ai" được bộ luật đảm nhiệm)
        for e in &es {
            let has_content = e.questions.iter().any(|q| {
                crate::text::tokenize(q)
                    .iter()
                    .any(|t| crate::text::is_content(t))
            });
            assert!(has_content, "mục {} không có câu hỏi nào chứa token nội dung", e.id);
        }
    }
}
