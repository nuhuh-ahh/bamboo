//! Kỹ năng (skill) cho phần trả lời thay thế: mỗi kỹ năng là một tệp Markdown trong thư mục
//! `skills/` (hoặc `BAMBOO_SKILLS_DIR`) với phần đầu dạng frontmatter:
//!
//! ```text
//! ---
//! name: tom-tat
//! description: Tóm tắt văn bản dài thành các ý chính
//! triggers: tóm tắt, tom tat, summarize, summary, ý chính
//! ---
//! Hướng dẫn chi tiết cho model khi dùng kỹ năng này...
//! ```
//!
//! Khi câu hỏi khớp `triggers` (so khớp không dấu, không phân biệt hoa thường), hướng dẫn của
//! kỹ năng khớp nhất được ghép vào lời nhắn hệ thống của LLM. Không cần crate nào.

use std::fs;
use std::path::PathBuf;

use crate::text::fold_norm;

#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub instructions: String,
    pub file: String,
}

/// Thư mục kỹ năng: `BAMBOO_SKILLS_DIR` nếu có, ngược lại là `./skills` cạnh thư mục chạy.
pub fn dir() -> PathBuf {
    if let Ok(p) = std::env::var("BAMBOO_SKILLS_DIR") {
        if !p.trim().is_empty() {
            return PathBuf::from(p.trim());
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join("skills")
}

/// Đọc một kỹ năng từ nội dung Markdown có frontmatter `--- ... ---`. Trả `None` nếu thiếu
/// frontmatter, thiếu `name` hoặc thiếu phần hướng dẫn.
pub fn parse_skill(text: &str, file: &str) -> Option<Skill> {
    let t = text.trim_start_matches('\u{feff}').trim();
    let rest = t.strip_prefix("---")?;
    let end = rest.find("\n---")?;
    let head = &rest[..end];
    let body = rest[end + 4..].trim();
    if body.is_empty() {
        return None;
    }
    let mut name = String::new();
    let mut description = String::new();
    let mut triggers: Vec<String> = Vec::new();
    for line in head.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "name" => name = val.to_string(),
            "description" => description = val.to_string(),
            "triggers" | "trigger" => {
                triggers = val.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            }
            _ => {}
        }
    }
    if name.is_empty() {
        return None;
    }
    if triggers.is_empty() {
        triggers.push(name.clone());
    }
    Some(Skill { name, description, triggers, instructions: body.to_string(), file: file.to_string() })
}

/// Nạp tất cả kỹ năng trong thư mục kỹ năng (sắp xếp theo tên tệp). Thư mục không tồn tại → rỗng.
pub fn load_all() -> Vec<Skill> {
    let d = dir();
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(&d) else { return out };
    let mut paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("md")).unwrap_or(false))
        .collect();
    paths.sort();
    for p in paths {
        let file = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if let Ok(text) = fs::read_to_string(&p) {
            if let Some(s) = parse_skill(&text, &file) {
                out.push(s);
            }
        }
    }
    out
}

/// Chọn kỹ năng khớp nhất với câu hỏi: mỗi trigger (hoặc tên kỹ năng) xuất hiện trọn cụm trong
/// câu hỏi đã bỏ dấu thì được cộng điểm theo độ dài cụm; trả về kỹ năng có điểm cao nhất.
pub fn match_skill<'a>(skills: &'a [Skill], question: &str) -> Option<&'a Skill> {
    let q = format!(" {} ", fold_norm(question));
    let mut best: Option<(&Skill, usize)> = None;
    for s in skills {
        let mut score = 0usize;
        let mut candidates: Vec<&str> = s.triggers.iter().map(|t| t.as_str()).collect();
        candidates.push(s.name.as_str());
        for t in candidates {
            let ft = fold_norm(t);
            if ft.chars().count() < 2 {
                continue;
            }
            if q.contains(&format!(" {} ", ft)) {
                score += 2 + ft.split_whitespace().count() * 2 + ft.chars().count().min(20);
            }
        }
        if score > 0 && best.map(|(_, b)| score > b).unwrap_or(true) {
            best = Some((s, score));
        }
    }
    best.map(|(s, _)| s)
}

/// Danh sách kỹ năng dạng văn bản ngắn (cho `/skills` và `--skills`).
pub fn format_list(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return format!("Chưa có kỹ năng nào trong {}. Thêm tệp .md (xem README) để tạo kỹ năng.", dir().display());
    }
    let mut out = format!("{} kỹ năng trong {}:", skills.len(), dir().display());
    for s in skills {
        out.push_str(&format!("\n  • {} — {} (khớp: {})", s.name, s.description, s.triggers.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<Skill> {
        let a = parse_skill(
            "---\nname: tom-tat\ndescription: Tóm tắt văn bản\ntriggers: tóm tắt, tom tat, summarize, ý chính\n---\nTóm tắt thành 3 gạch đầu dòng.\n",
            "tom-tat.md",
        )
        .unwrap();
        let b = parse_skill(
            "---\nname: viet-email\ndescription: Soạn email\ntriggers: viết email, soạn email, viết thư\n---\nViết email lịch sự, có tiêu đề và lời chào.\n",
            "viet-email.md",
        )
        .unwrap();
        vec![a, b]
    }

    #[test]
    fn doc_ky_nang_tu_frontmatter() {
        let skills = sample();
        assert_eq!(skills[0].name, "tom-tat");
        assert_eq!(skills[0].description, "Tóm tắt văn bản");
        assert_eq!(skills[0].triggers, vec!["tóm tắt", "tom tat", "summarize", "ý chính"]);
        assert_eq!(skills[0].instructions, "Tóm tắt thành 3 gạch đầu dòng.");
        assert_eq!(skills[0].file, "tom-tat.md");

        // Thiếu frontmatter / thiếu tên / thiếu nội dung → bỏ qua, không panic.
        assert!(parse_skill("# Chỉ có markdown", "x.md").is_none());
        assert!(parse_skill("---\ndescription: không tên\n---\nNội dung", "x.md").is_none());
        assert!(parse_skill("---\nname: rong\n---\n   ", "x.md").is_none());
        // Không có triggers → lấy tên làm trigger.
        let s = parse_skill("---\nname: dich-thuat\n---\nDịch sát nghĩa.", "d.md").unwrap();
        assert_eq!(s.triggers, vec!["dich-thuat"]);
    }

    #[test]
    fn chon_dung_ky_nang_theo_cau_hoi_khong_dau() {
        let skills = sample();
        let m = match_skill(&skills, "Hãy tóm tắt đoạn văn sau giúp tôi").unwrap();
        assert_eq!(m.name, "tom-tat");
        let m2 = match_skill(&skills, "tom tat doan van nay").unwrap();
        assert_eq!(m2.name, "tom-tat");
        let m3 = match_skill(&skills, "Giúp tôi soạn email xin nghỉ phép").unwrap();
        assert_eq!(m3.name, "viet-email");
        assert!(match_skill(&skills, "thủ đô của Pháp là gì?").is_none());
        // "viết" một mình không khớp trigger "viết email"/"viết thư".
        assert!(match_skill(&skills, "viết một hàm fibonacci bằng python").is_none());
    }

    #[test]
    fn danh_sach_ky_nang_va_thu_muc_mac_dinh() {
        let skills = sample();
        let text = format_list(&skills);
        assert!(text.contains("2 kỹ năng") && text.contains("tom-tat") && text.contains("viet-email"));
        assert!(format_list(&[]).contains("Chưa có kỹ năng"));
        assert!(dir().ends_with("skills"));
    }
}
