//! Sinh kho tri thức đa ngôn ngữ (Việt – Anh – Trung) từ dữ liệu hạt giống `data/world_seed.txt`:
//! từ vựng cơ bản, quốc gia – thủ đô, động từ bất quy tắc, nguyên tố hoá học và các bảng số học
//! (cửa nhân, cộng, trừ, bình phương, lập phương, luỹ thừa 2) được tính tự động để luôn đúng.
//!
//! Mỗi mục có `lang` riêng để câu trả lời đúng ngôn ngữ người hỏi, và `world = true` để
//! engine ưu tiên kho gốc biên soạn tay khi hai bên cùng khớp.

use crate::kb::Entry;
use crate::lang::Lang;

pub const SEED_WORLD: &str = include_str!("../data/world_seed.txt");

fn field(line: &str, idx: usize) -> String {
    line.split('|').nth(idx).map(str::trim).unwrap_or("").to_string()
}

fn entry(id: String, questions: Vec<String>, answer: String, lang: Lang) -> Entry {
    Entry {
        id,
        questions: questions.into_iter().map(|q| q.replace("  ", " ").trim().to_string()).collect(),
        answer,
        learned: false,
        lang,
        world: true,
    }
}

struct Seed {
    words: Vec<(String, String, String)>,
    countries: Vec<(String, String, String, String, String, String)>,
    verbs: Vec<(String, String, String)>,
    elements: Vec<(String, String, String, String, String)>,
}

fn parse_seed(text: &str) -> Seed {
    let mut seed = Seed { words: Vec::new(), countries: Vec::new(), verbs: Vec::new(), elements: Vec::new() };
    let mut section = "";
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("#WORDS") {
            section = "words";
            continue;
        }
        if line.starts_with("#COUNTRIES") {
            section = "countries";
            continue;
        }
        if line.starts_with("#VERBS") {
            section = "verbs";
            continue;
        }
        if line.starts_with("#ELEMENTS") {
            section = "elements";
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        match section {
            "words" => {
                let (a, b, c) = (field(line, 0), field(line, 1), field(line, 2));
                if !a.is_empty() && !b.is_empty() && !c.is_empty() {
                    seed.words.push((a, b, c));
                }
            }
            "countries" => {
                let f: Vec<String> = (0..6).map(|i| field(line, i)).collect();
                if f.iter().all(|s| !s.is_empty()) {
                    seed.countries.push((f[0].clone(), f[1].clone(), f[2].clone(), f[3].clone(), f[4].clone(), f[5].clone()));
                }
            }
            "verbs" => {
                let (a, b, c) = (field(line, 0), field(line, 1), field(line, 2));
                if !a.is_empty() && !b.is_empty() && !c.is_empty() {
                    seed.verbs.push((a, b, c));
                }
            }
            "elements" => {
                let f: Vec<String> = (0..5).map(|i| field(line, i)).collect();
                if f.iter().all(|s| !s.is_empty()) {
                    seed.elements.push((f[0].clone(), f[1].clone(), f[2].clone(), f[3].clone(), f[4].clone()));
                }
            }
            _ => {}
        }
    }
    seed
}

/// Dựng toàn bộ mục tri thức đa ngôn ngữ (hàng nghìn mục, hàng nghìn câu hỏi).
pub fn build_entries() -> Vec<Entry> {
    let seed = parse_seed(SEED_WORLD);
    let mut out: Vec<Entry> = Vec::new();

    // ---------- Từ vựng cơ bản ----------
    for (i, (en, vi, zh)) in seed.words.iter().enumerate() {
        let n = i + 1;
        // Việt: Anh → Việt
        out.push(entry(
            format!("w-{:03}-vi", n),
            vec![format!("{} tiếng việt là gì", en), format!("{} nghĩa là gì", en)],
            format!("{}: {}", en, vi),
            Lang::Vi,
        ));
        // Việt: Việt → Anh
        out.push(entry(
            format!("w-{:03}-vi2", n),
            vec![format!("{} tiếng anh là gì", vi)],
            format!("{} trong tiếng Anh là {}.", vi, en),
            Lang::Vi,
        ));
        // Anh: Anh → Việt
        out.push(entry(
            format!("w-{:03}-en", n),
            vec![format!("what does {} mean in vietnamese", en), format!("how do you say {} in vietnamese", en)],
            format!("{} in Vietnamese is \"{}\".", en, vi),
            Lang::En,
        ));
        // Trung: Anh → Trung
        out.push(entry(
            format!("w-{:03}-zh", n),
            vec![format!("{} 用中文怎么说", en), format!("{} 中文是什么意思", en)],
            format!("{} 的中文意思是：{}。", en, zh),
            Lang::Zh,
        ));
        // Trung: Trung → Anh
        out.push(entry(
            format!("w-{:03}-zh2", n),
            vec![format!("{}用英语怎么说", zh), format!("{}的英文是什么", zh)],
            format!("{} 的英文是 {}。", zh, en),
            Lang::Zh,
        ));
    }

    // ---------- Quốc gia – thủ đô ----------
    for (i, (vi, en, zh, cap_vi, cap_en, cap_zh)) in seed.countries.iter().enumerate() {
        let n = i + 1;
        out.push(entry(
            format!("c-{:03}-vi", n),
            vec![format!("thủ đô của {} là gì", vi), format!("{} có thủ đô là gì", vi)],
            format!("Thủ đô của {} là {}.", vi, cap_vi),
            Lang::Vi,
        ));
        out.push(entry(
            format!("c-{:03}-en", n),
            vec![format!("what is the capital of {}", en), format!("capital of {}", en)],
            format!("The capital of {} is {}.", en, cap_en),
            Lang::En,
        ));
        out.push(entry(
            format!("c-{:03}-zh", n),
            vec![format!("{}的首都是哪里", zh), format!("{}首都是什么", zh)],
            format!("{}的首都是{}。", zh, cap_zh),
            Lang::Zh,
        ));
    }

    // ---------- Động từ bất quy tắc ----------
    for (i, (base, past, pp)) in seed.verbs.iter().enumerate() {
        let n = i + 1;
        out.push(entry(
            format!("v-{:03}-vi", n),
            vec![format!("quá khứ của {} là gì", base), format!("động từ {} ở quá khứ là gì", base)],
            format!("{} – {} – {} (hiện tại – quá khứ – quá khứ phân từ).", base, past, pp),
            Lang::Vi,
        ));
        out.push(entry(
            format!("v-{:03}-en", n),
            vec![format!("what is the past tense of {}", base), format!("past participle of {}", base)],
            format!("{} – {} – {} (base – past – past participle).", base, past, pp),
            Lang::En,
        ));
        out.push(entry(
            format!("v-{:03}-zh", n),
            vec![format!("{} 的过去式是什么", base), format!("{} 的过去分词是什么", base)],
            format!("{} – {} – {}（原形 – 过去式 – 过去分词）。", base, past, pp),
            Lang::Zh,
        ));
    }

    // ---------- Nguyên tố hoá học ----------
    for (z, sym, vi, en, zh) in &seed.elements {
        let id = format!("e-{}", z);
        out.push(entry(
            format!("{}-vi", id),
            vec![format!("nguyên tố {} là gì", z), format!("kí hiệu hoá học {} là gì", z)],
            format!("Nguyên tố {} là {} ({}), tiếng Anh: {}.", z, vi, sym, en),
            Lang::Vi,
        ));
        out.push(entry(
            format!("{}-en", id),
            vec![format!("what element has atomic number {}", z), format!("which element is number {}", z)],
            format!("Element {} is {} ({}).", z, en, sym),
            Lang::En,
        ));
        out.push(entry(
            format!("{}-zh", id),
            vec![format!("原子序数{}是什么元素", z), format!("{}号元素是什么", z)],
            format!("{}号元素是{}（{}）。", z, zh, sym),
            Lang::Zh,
        ));
    }

    // ---------- Bảng số học (tính tự động, luôn chính xác) ----------
    // Cửa nhân 1..20
    for a in 1..=20i64 {
        for b in 1..=20i64 {
            let c = a * b;
            let id = format!("m-{}-{}", a, b);
            out.push(entry(
                format!("{}-vi", id),
                vec![format!("{} nhân {} bằng mấy", a, b), format!("{} x {} bằng bao nhiêu", a, b)],
                format!("{} × {} = {}", a, b, c),
                Lang::Vi,
            ));
            out.push(entry(
                format!("{}-en", id),
                vec![format!("what is {} times {}", a, b), format!("{} multiplied by {}", a, b)],
                format!("{} × {} = {}", a, b, c),
                Lang::En,
            ));
            out.push(entry(
                format!("{}-zh", id),
                vec![format!("{}乘{}等于多少", a, b), format!("{}乘以{}等于几", a, b)],
                format!("{}×{}={}", a, b, c),
                Lang::Zh,
            ));
        }
    }
    // Cửa cộng 1..15
    for a in 1..=15i64 {
        for b in 1..=15i64 {
            let c = a + b;
            let id = format!("a-{}-{}", a, b);
            out.push(entry(
                format!("{}-vi", id),
                vec![format!("{} cộng {} bằng mấy", a, b), format!("{} + {} bằng bao nhiêu", a, b)],
                format!("{} + {} = {}", a, b, c),
                Lang::Vi,
            ));
            out.push(entry(
                format!("{}-en", id),
                vec![format!("what is {} plus {}", a, b), format!("{} plus {}", a, b)],
                format!("{} + {} = {}", a, b, c),
                Lang::En,
            ));
            out.push(entry(
                format!("{}-zh", id),
                vec![format!("{}加{}等于多少", a, b), format!("{}加{}等于几", a, b)],
                format!("{}+{}={}", a, b, c),
                Lang::Zh,
            ));
        }
    }
    // Cửa trừ (a 1..15, b 1..a)
    for a in 1..=15i64 {
        for b in 1..=a {
            let c = a - b;
            let id = format!("s-{}-{}", a, b);
            out.push(entry(
                format!("{}-vi", id),
                vec![format!("{} trừ {} bằng mấy", a, b), format!("{} - {} bằng bao nhiêu", a, b)],
                format!("{} - {} = {}", a, b, c),
                Lang::Vi,
            ));
            out.push(entry(
                format!("{}-en", id),
                vec![format!("what is {} minus {}", a, b), format!("{} minus {}", a, b)],
                format!("{} - {} = {}", a, b, c),
                Lang::En,
            ));
            out.push(entry(
                format!("{}-zh", id),
                vec![format!("{}减{}等于多少", a, b), format!("{}减{}等于几", a, b)],
                format!("{}-{}={}", a, b, c),
                Lang::Zh,
            ));
        }
    }
    // Bình phương 1..30
    for n in 1..=30i64 {
        let c = n * n;
        let id = format!("q-{}", n);
        out.push(entry(
            format!("{}-vi", id),
            vec![format!("{} bình phương bằng bao nhiêu", n), format!("{} mũ 2 bằng mấy", n)],
            format!("{}² = {}", n, c),
            Lang::Vi,
        ));
        out.push(entry(
            format!("{}-en", id),
            vec![format!("what is {} squared", n), format!("{} squared", n)],
            format!("{}² = {}", n, c),
            Lang::En,
        ));
        out.push(entry(
            format!("{}-zh", id),
            vec![format!("{}的平方是多少", n), format!("{}的平方", n)],
            format!("{}²={}", n, c),
            Lang::Zh,
        ));
    }
    // Lập phương 1..20
    for n in 1..=20i64 {
        let c = n * n * n;
        let id = format!("k-{}", n);
        out.push(entry(
            format!("{}-vi", id),
            vec![format!("{} lập phương bằng bao nhiêu", n), format!("{} mũ 3 bằng mấy", n)],
            format!("{}³ = {}", n, c),
            Lang::Vi,
        ));
        out.push(entry(
            format!("{}-en", id),
            vec![format!("what is {} cubed", n), format!("{} cubed", n)],
            format!("{}³ = {}", n, c),
            Lang::En,
        ));
        out.push(entry(
            format!("{}-zh", id),
            vec![format!("{}的立方是多少", n), format!("{}的立方", n)],
            format!("{}³={}", n, c),
            Lang::Zh,
        ));
    }
    // Luỹ thừa 2: 2^0..2^20
    for n in 0..=20u32 {
        let c = 1i64 << n;
        let id = format!("p-{}", n);
        out.push(entry(
            format!("{}-vi", id),
            vec![format!("2 mũ {} bằng bao nhiêu", n), format!("2 luỹ thừa {} bằng mấy", n)],
            format!("2^{} = {}", n, c),
            Lang::Vi,
        ));
        out.push(entry(
            format!("{}-en", id),
            vec![format!("what is 2 to the power of {}", n), format!("2 to the power of {}", n)],
            format!("2^{} = {}", n, c),
            Lang::En,
        ));
        out.push(entry(
            format!("{}-zh", id),
            vec![format!("2的{}次方是多少", n), format!("2的{}次方", n)],
            format!("2^{}={}", n, c),
            Lang::Zh,
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn du_lieu_hat_giong_du_va_dung_dinh_dang() {
        let seed = parse_seed(SEED_WORLD);
        assert!(seed.words.len() >= 150, "từ vựng = {}", seed.words.len());
        assert!(seed.countries.len() >= 50);
        assert!(seed.verbs.len() >= 100);
        assert!(seed.elements.len() == 36);
        for w in &seed.words {
            assert!(!w.0.is_empty() && !w.1.is_empty() && !w.2.is_empty());
        }
    }

    #[test]
    fn sinh_du_cau_hoi_va_khong_trung_id() {
        let es = build_entries();
        let qs: usize = es.iter().map(|e| e.questions.len()).sum();
        assert!(qs >= 6300, "chỉ có {} câu hỏi", qs);
        assert!(es.len() >= 3000, "chỉ có {} mục", es.len());
        let mut ids = HashSet::new();
        for e in &es {
            assert!(ids.insert(e.id.clone()), "trùng id {}", e.id);
            assert!(!e.answer.contains('|'), "đáp án {} chứa |", e.id);
            assert!(e.world);
            assert!(!e.questions.is_empty());
        }
        let langs: HashSet<Lang> = es.iter().map(|e| e.lang).collect();
        assert_eq!(langs.len(), 3);
    }

    #[test]
    fn bang_so_hoc_tinh_dung() {
        let es = build_entries();
        let get = |id: &str| es.iter().find(|e| e.id == id).unwrap();
        assert_eq!(get("m-7-8-en").answer, "7 × 8 = 56");
        assert_eq!(get("m-12-12-zh").answer, "12×12=144");
        assert_eq!(get("a-9-6-vi").answer, "9 + 6 = 15");
        assert_eq!(get("s-15-9-en").answer, "15 - 9 = 6");
        assert_eq!(get("q-13-vi").answer, "13² = 169");
        assert_eq!(get("k-5-en").answer, "5³ = 125");
        assert_eq!(get("p-10-zh").answer, "2^10=1024");
    }
}
