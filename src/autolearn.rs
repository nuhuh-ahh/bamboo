//! Tự học từ web — viết hoàn toàn bằng Rust thuần (không crate ngoài):
//!   1. Tìm nguồn: DuckDuckGo HTML (hoặc nhận URL trực tiếp).
//!   2. Tải trang: gọi `curl` có sẵn của hệ điều hành (Windows 10+ có sẵn `curl.exe`).
//!   3. Bóc văn bản từ HTML/JSON, tách câu, tóm tắt trích xuất theo tần suất từ nội dung.
//!   4. Sinh câu hỏi–đáp từ tiêu đề và các câu định nghĩa ("X là ...", "X is ...", "X是...").
//!   5. Tự kiểm tra với kho hiện có (`Engine::assess_candidate`): trùng thì bỏ, cùng chủ đề
//!      nhưng khác hẳn nội dung thì nghi mâu thuẫn và không tự ghi đè; chỉ nhận kiến thức mới,
//!      lưu kèm URL nguồn để người dùng đối chiếu.

use std::collections::{HashMap, HashSet};
use std::process::Command;

use crate::engine::{Engine, Verdict};
use crate::lang::{detect, is_cjk, Lang};
use crate::text::{fold_norm, fold_token, is_content, tokenize};

const USER_AGENT: &str = "Mozilla/5.0 (compatible; BambooLearn/0.4; local)";
/// Giới hạn kích thước trang để một trang quá lớn không làm chậm/ngốn RAM.
const MAX_BYTES: usize = 3_000_000;

/// Chỉ cho phép URL http(s) công khai; chặn localhost và dải mạng nội bộ để máy chủ web
/// cục bộ không bị dùng làm công cụ quét mạng nội bộ (SSRF).
pub fn is_safe_url(url: &str) -> bool {
    let u = url.trim();
    let Some(rest) = u.strip_prefix("https://").or_else(|| u.strip_prefix("http://")) else {
        return false;
    };
    if u.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let host = if authority.starts_with('[') {
        authority.trim_start_matches('[').split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host = host.to_ascii_lowercase();
    if host.is_empty() || host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return false;
    }
    if host == "::1" || host == "0.0.0.0" {
        return false;
    }
    let ip: Vec<u8> = host.split('.').filter_map(|p| p.parse::<u8>().ok()).collect();
    if ip.len() == 4 {
        let private = ip[0] == 127
            || ip[0] == 10
            || ip[0] == 0
            || (ip[0] == 169 && ip[1] == 254)
            || (ip[0] == 192 && ip[1] == 168)
            || (ip[0] == 172 && (16..=31).contains(&ip[1]));
        if private {
            return false;
        }
    }
    true
}

/// Tải nội dung một trang bằng `curl`. Trả về lỗi rõ ràng thay vì panic khi mất mạng.
pub fn fetch(url: &str) -> Result<String, String> {
    if !is_safe_url(url) {
        return Err(format!("URL không hợp lệ hoặc bị chặn (chỉ nhận http/https công khai): {}", url));
    }
    let args = ["-sS", "-L", "--max-time", "15", "--max-filesize", "3000000", "-A", USER_AGENT, url];
    let output = Command::new("curl")
        .args(args)
        .output()
        .or_else(|_| Command::new("curl.exe").args(args).output())
        .map_err(|e| format!("Không chạy được curl để tải trang: {}", e))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        let short: String = err.trim().chars().take(160).collect();
        return Err(format!("Tải {} thất bại: {}", url, short));
    }
    let bytes = &output.stdout[..output.stdout.len().min(MAX_BYTES)];
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

pub fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

pub fn percent_decode(s: &str) -> String {
    fn hex(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Tìm kiếm trên DuckDuckGo (giao diện HTML) và lấy tối đa `max` liên kết kết quả thật.
pub fn search_links(topic: &str, max: usize) -> Result<Vec<String>, String> {
    let url = format!("https://html.duckduckgo.com/html/?q={}", percent_encode(topic));
    let html = fetch(&url)?;
    let links = extract_result_links(&html, max);
    if links.is_empty() {
        return Err(format!("Không tìm thấy kết quả tìm kiếm cho \"{}\".", topic));
    }
    Ok(links)
}

/// Bóc các liên kết `uddg=<url>` trong trang kết quả DuckDuckGo, bỏ quảng cáo cùng liên kết trùng.
pub fn extract_result_links(html: &str, max: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find("uddg=") {
        rest = &rest[pos + 5..];
        let end = rest.find(|c| c == '&' || c == '"' || c == '\'' || c == ' ').unwrap_or(rest.len());
        let target = percent_decode(&rest[..end]);
        let host = target.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("");
        let is_ad = host.contains("duckduckgo.com");
        if (target.starts_with("http://") || target.starts_with("https://"))
            && is_safe_url(&target)
            && !is_ad
            && !out.contains(&target)
        {
            out.push(target);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

/// Bỏ hẳn các khối không phải nội dung (script, style, noscript, svg) và chú thích HTML.
fn strip_non_content(html: &str) -> String {
    let mut s = html.to_string();
    for tag in ["script", "style", "noscript", "svg"] {
        let open = format!("<{}", tag);
        let close = format!("</{}", tag);
        let mut from = 0usize;
        loop {
            let lower = s[from..].to_ascii_lowercase();
            let Some(rel) = lower.find(&open) else { break };
            let start = from + rel;
            let after = start + open.len();
            let boundary = s[after..].chars().next().map_or(true, |c| c == '>' || c.is_whitespace());
            if !boundary {
                from = after;
                continue;
            }
            let lower_all = s.to_ascii_lowercase();
            let end = lower_all[after..]
                .find(&close)
                .and_then(|p| {
                    let cstart = after + p;
                    lower_all[cstart..].find('>').map(|g| cstart + g + 1)
                })
                .unwrap_or(s.len());
            s.replace_range(start..end.min(s.len()), " ");
            from = start;
        }
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(pos) = rest.find("<!--") {
        out.push_str(&rest[..pos]);
        match rest[pos..].find("-->") {
            Some(end) => rest = &rest[pos + end + 3..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos..];
        let Some(semi) = rest.find(';').filter(|&i| i <= 10) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..semi];
        let decoded = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
            }
            _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &rest[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn is_block_tag(name: &str) -> bool {
    matches!(
        name,
        "p" | "div" | "br" | "li" | "tr" | "td" | "th" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
            | "section" | "article" | "header" | "footer" | "nav" | "aside" | "ul" | "ol" | "table"
            | "blockquote" | "pre" | "main" | "figure" | "figcaption" | "hr" | "dt" | "dd"
    )
}

/// Bóc toàn bộ thẻ HTML, giữ xuống dòng giữa các khối, giải mã thực thể, gộp khoảng trắng.
pub fn html_to_text(html: &str) -> String {
    let cleaned = strip_non_content(html);
    let mut marked = String::with_capacity(cleaned.len());
    let mut rest = cleaned.as_str();
    while let Some(lt) = rest.find('<') {
        marked.push_str(&rest[..lt]);
        let after = &rest[lt + 1..];
        let Some(gt) = after.find('>') else {
            marked.push_str(&rest[lt..]);
            rest = "";
            break;
        };
        let tag = &after[..gt];
        let name_part = tag.trim_start_matches('/').trim_start();
        let name: String = name_part
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase();
        if is_block_tag(&name) {
            marked.push('\n');
        } else {
            marked.push(' ');
        }
        rest = &after[gt + 1..];
    }
    marked.push_str(rest);

    let decoded = decode_entities(&marked);
    let mut lines: Vec<String> = Vec::new();
    for line in decoded.lines() {
        let joined = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !joined.is_empty() {
            lines.push(joined);
        }
    }
    lines.join("\n")
}

/// Lấy tiêu đề trang, bỏ hậu tố tên website kiểu "Rust - Wikipedia" hay "X | Trang chủ".
pub fn extract_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open_end = lower[start..].find('>')? + start + 1;
    let end = lower[open_end..].find("</title>")? + open_end;
    let raw = decode_entities(&html[open_end..end]);
    let title = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if title.is_empty() {
        return None;
    }
    let short = title
        .split(" | ")
        .next()
        .unwrap_or(&title)
        .split(" – ")
        .next()
        .unwrap_or(&title)
        .split(" - ")
        .next()
        .unwrap_or(&title)
        .trim();
    let chosen = if short.chars().count() >= 3 { short } else { title.as_str() };
    Some(chosen.chars().take(120).collect())
}

/// Lấy giá trị chuỗi của một trường trong JSON (đủ dùng cho API tóm tắt của Wikipedia).
pub fn extract_json_string_field(json: &str, field: &str) -> Option<String> {
    let key = format!("\"{}\"", field);
    let mut from = 0usize;
    while let Some(rel) = json[from..].find(&key) {
        let after = from + rel + key.len();
        from = after;
        let rest = json[after..].trim_start();
        let Some(rest) = rest.strip_prefix(':') else { continue };
        let Some(rest) = rest.trim_start().strip_prefix('"') else { continue };
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Some(out),
                '\\' => match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                            out.push(ch);
                        }
                    }
                    Some(other) => out.push(other),
                    None => break,
                },
                c => out.push(c),
            }
        }
    }
    None
}

/// Tách câu cho cả ba ngôn ngữ: dấu kết câu Latin (`. ! ?`) cần khoảng trắng/kết thúc phía sau,
/// dấu kết câu chữ Hán (`。！？`) kết thúc câu ngay. Bỏ qua dấu chấm giữa số (3.14).
pub fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if matches!(c, '.' | '!' | '?' | '。' | '！' | '？') {
            let digit_dot = c == '.'
                && i > 0
                && i + 1 < chars.len()
                && chars[i - 1].is_ascii_digit()
                && chars[i + 1].is_ascii_digit();
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], '.' | '!' | '?' | '。' | '！' | '？' | '"' | '”' | ')' | '）') {
                j += 1;
            }
            let next_ok = is_cjk(c) || j >= chars.len() || chars[j].is_whitespace() || is_cjk(chars[j]);
            if !digit_dot && next_ok {
                let s: String = chars[start..j].iter().collect::<String>().trim().to_string();
                // Câu chữ Hán ngắn hơn nhiều so với câu Latin (mỗi chữ là một từ), nên hạ ngưỡng.
                let min_len = if s.chars().any(is_cjk) { 4 } else { 12 };
                if s.chars().count() >= min_len {
                    out.push(s);
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    let tail: String = chars[start..].iter().collect::<String>().trim().to_string();
    let min_len = if tail.chars().any(is_cjk) { 4 } else { 12 };
    if tail.chars().count() >= min_len {
        out.push(tail);
    }
    out
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut cut: String = s.chars().take(max.saturating_sub(1)).collect();
    if let Some(p) = cut.rfind(|c: char| c == ' ' || c == '.' || c == '。' || c == '!' || c == '?') {
        if p >= cut.len() / 2 {
            cut.truncate(p + 1);
        }
    }
    format!("{}…", cut.trim_end())
}

/// Tóm tắt trích xuất: chấm điểm từng câu theo tổng tần suất từ nội dung (chuẩn hoá theo độ dài)
/// cộng ưu tiên nhẹ cho câu đầu, rồi giữ các câu điểm cao nhất theo đúng thứ tự xuất hiện.
pub fn summarize(text: &str, max_sentences: usize, max_chars: usize) -> String {
    let sentences = split_sentences(text);
    if sentences.is_empty() {
        return String::new();
    }
    let mut freq: HashMap<String, u32> = HashMap::new();
    for s in &sentences {
        for t in tokenize(s) {
            if is_content(&t) {
                *freq.entry(fold_token(&t)).or_insert(0) += 1;
            }
        }
    }
    let mut scored: Vec<(usize, f32)> = sentences
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let toks: Vec<String> = tokenize(s).iter().filter(|t| is_content(t)).map(|t| fold_token(t)).collect();
            let uniq: HashSet<&String> = toks.iter().collect();
            let weight: u32 = uniq.iter().map(|t| freq.get(*t).copied().unwrap_or(0)).sum();
            let score = weight as f32 / (toks.len().max(1) as f32).sqrt() + 1.5 / (i as f32 + 1.0);
            (i, score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut picked: Vec<usize> = scored.into_iter().take(max_sentences.max(1)).map(|(i, _)| i).collect();
    picked.sort_unstable();

    let mut out = String::new();
    let mut used = 0usize;
    for i in picked {
        let s = &sentences[i];
        let len = s.chars().count();
        let extra = if out.is_empty() { 0 } else { 1 };
        if !out.is_empty() && used + extra + len > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
            used += 1;
        }
        out.push_str(s);
        used += len;
    }
    truncate_chars(&out, max_chars)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub question: String,
    pub answer: String,
    pub lang: Lang,
}

pub fn title_question(title: &str, lang: Lang) -> String {
    let t = title.trim();
    match lang {
        Lang::Vi => format!("{} là gì?", t),
        Lang::En => format!("What is {}?", t),
        Lang::Zh => format!("{}是什么？", t),
    }
}

fn clean_title(title: &str) -> String {
    title.trim().trim_matches(['"', '\'', '“', '”']).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Tìm chủ ngữ của một câu định nghĩa ("X là ...", "X is ...", "X是...") và trả về (chủ ngữ, câu đầy đủ).
fn definition_subject(sentence: &str, lang: Lang) -> Option<(String, String)> {
    let s = sentence.trim();
    let bad_vi = [
        "đây", "đó", "nó", "điều này", "việc này", "cái này", "họ", "chúng", "bạn", "tôi", "có", "khi", "nếu", "vì", "để",
        "mà", "nhưng", "nay", "sau", "trước", "hiện", "ông", "bà", "anh", "chị", "em", "còn", "và", "hoặc", "do", "bởi",
        "tại", "theo", "với", "cho", "từ", "đến", "trong", "ngoài", "trên", "dưới", "lúc", "nơi", "đâu", "ai", "gì", "sao",
        "thế", "vậy", "rất", "khá", "cũng", "đã", "đang", "sẽ", "vừa", "mới", "thì", "là",
    ];
    let bad_en = ["it", "this", "that", "there", "here", "which", "what", "he", "she", "they", "one", "the", "a", "an", "we", "you", "now", "then", "also"];
    let (subject, bad): (&str, &[&str]) = match lang {
        Lang::Vi => {
            let pos = s.find(" là ")?;
            (s[..pos].trim(), &bad_vi)
        }
        Lang::En => {
            let pos = s.find(" is ")?;
            (s[..pos].trim(), &bad_en)
        }
        Lang::Zh => {
            let pos = s.find('是')?;
            (s[..pos].trim(), &["这", "那", "它", "他", "她", "我", "你", "其", "此"])
        }
    };
    let lower = subject.to_lowercase();
    if subject.is_empty() || subject.contains(',') || subject.contains(';') || subject.contains(':') {
        return None;
    }
    if bad.iter().any(|b| lower == *b || lower.starts_with(&format!("{} ", b)) || lower.ends_with(&format!(" {}", b))) {
        return None;
    }
    let words = subject.split_whitespace().count();
    let max_chars = match lang {
        Lang::Zh => 14,
        _ => 48,
    };
    let (min_words, max_words) = match lang {
        Lang::Zh => (1, 1),
        _ => (1, 5),
    };
    if subject.chars().count() > max_chars || words < min_words || words > max_words {
        return None;
    }
    if lang != Lang::Zh {
        let first = subject.chars().next()?;
        if !first.is_uppercase() && !first.is_ascii_digit() {
            return None;
        }
    }
    Some((subject.to_string(), s.to_string()))
}

/// Sinh tối đa 3 câu hỏi–đáp từ một trang: một câu theo tiêu đề trang (trả lời bằng tóm tắt)
/// và tối đa hai câu từ các câu định nghĩa rõ ràng.
pub fn candidates_from_page(title: Option<&str>, text: &str, lang: Lang) -> Vec<Candidate> {
    let summary = summarize(text, 3, 700);
    let content_tokens = tokenize(&summary).iter().filter(|t| is_content(t)).count();
    if summary.chars().count() < 40 || content_tokens < 5 {
        return Vec::new();
    }
    let mut out: Vec<Candidate> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let push = |out: &mut Vec<Candidate>, seen: &mut HashSet<String>, question: String, answer: String| {
        let key = fold_norm(&question);
        if key.split_whitespace().count() >= 2 && seen.insert(key) {
            out.push(Candidate { question, answer, lang });
        }
    };
    if let Some(t) = title {
        let t = clean_title(t);
        let lower = t.to_lowercase();
        let junk = lower.is_empty()
            || t.chars().count() < 3
            || t.chars().count() > 80
            || lower.contains("404")
            || lower == "wikipedia"
            || lower.contains("just a moment");
        if !junk {
            push(&mut out, &mut seen, title_question(&t, lang), summary);
        }
    }
    for s in split_sentences(text) {
        if out.len() >= 3 {
            break;
        }
        if s.chars().count() < 30 {
            continue;
        }
        if let Some((subject, definition)) = definition_subject(&s, lang) {
            push(&mut out, &mut seen, title_question(&subject, lang), definition);
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct LearnedItem {
    pub id: String,
    pub question: String,
    pub answer: String,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct RejectedItem {
    pub question: String,
    pub source: String,
    pub reason: String,
}

#[derive(Debug, Default)]
pub struct LearnReport {
    /// Số trang tải được và bóc ra nội dung.
    pub pages: usize,
    /// Lỗi mạng/tìm kiếm (không chặn các trang khác).
    pub errors: Vec<String>,
    pub accepted: Vec<LearnedItem>,
    pub rejected: Vec<RejectedItem>,
}

/// Một trang đã tải và bóc xong (chưa đụng tới kho tri thức — tách khỏi `apply_gathered`
/// để máy chủ web không phải giữ khoá engine trong lúc chờ mạng).
#[derive(Debug, Clone)]
pub struct GatheredPage {
    pub url: String,
    pub candidates: Vec<Candidate>,
}

#[derive(Debug, Default)]
pub struct Gathered {
    pub pages: Vec<GatheredPage>,
    pub page_rejects: Vec<RejectedItem>,
    pub errors: Vec<String>,
}

/// Bước chỉ dùng mạng: tìm nguồn (nếu là chủ đề) → tải → bóc văn bản → tóm tắt → sinh ứng viên.
pub fn gather(input: &str, max_pages: usize) -> Gathered {
    let input = input.trim();
    let mut out = Gathered::default();
    if input.is_empty() {
        out.errors.push("Chưa nhập URL hoặc chủ đề cần học.".to_string());
        return out;
    }
    let max_pages = max_pages.clamp(1, 5);
    let urls: Vec<String> = if input.starts_with("http://") || input.starts_with("https://") {
        vec![input.to_string()]
    } else {
        match search_links(input, max_pages) {
            Ok(u) => u,
            Err(e) => {
                out.errors.push(e);
                return out;
            }
        }
    };
    for url in urls {
        let raw = match fetch(&url) {
            Ok(r) => r,
            Err(e) => {
                out.errors.push(e);
                continue;
            }
        };
        let (title, text) = if raw.trim_start().starts_with('{') {
            match extract_json_string_field(&raw, "extract") {
                Some(extract) => (extract_json_string_field(&raw, "title"), extract),
                None => (extract_title(&raw), html_to_text(&raw)),
            }
        } else {
            (extract_title(&raw), html_to_text(&raw))
        };
        let head: String = text.chars().take(600).collect();
        let lang = detect(&format!("{} {}", title.clone().unwrap_or_default(), head));
        let candidates = candidates_from_page(title.as_deref(), &text, lang);
        if candidates.is_empty() {
            out.page_rejects.push(RejectedItem {
                question: title.unwrap_or_else(|| url.clone()),
                source: url,
                reason: "trang quá ngắn hoặc không bóc được nội dung đủ dài".to_string(),
            });
            continue;
        }
        out.pages.push(GatheredPage { url, candidates });
    }
    out
}

/// Bước chỉ dùng kho tri thức: tự kiểm tra từng ứng viên (trùng / mâu thuẫn / quá ngắn)
/// rồi chỉ dạy những mục thật sự mới, kèm URL nguồn.
pub fn apply_gathered(engine: &mut Engine, gathered: Gathered) -> LearnReport {
    let mut report = LearnReport {
        pages: gathered.pages.len(),
        errors: gathered.errors,
        accepted: Vec::new(),
        rejected: gathered.page_rejects,
    };
    for page in gathered.pages {
        for cand in page.candidates {
            let verdict = engine.assess_candidate(&cand.question, &cand.answer);
            let result: Result<Option<LearnedItem>, String> = match verdict.verdict {
                Verdict::Accept => engine.teach_web(&cand.question, &cand.answer, &page.url).map(|(id, _)| {
                    Some(LearnedItem {
                        id,
                        question: cand.question.clone(),
                        answer: cand.answer.clone(),
                        source: page.url.clone(),
                    })
                }),
                Verdict::Duplicate(existing, sim) => {
                    Err(format!("đã có mục {} tương tự (trùng {:.0}%)", existing, sim * 100.0))
                }
                Verdict::Conflict(existing, sim) => Err(format!(
                    "đã có mục {} cho cùng chủ đề nhưng nội dung khác (chỉ trùng {:.0}%) — không tự ghi đè, cần bạn xác nhận",
                    existing,
                    sim * 100.0
                )),
                Verdict::LowQuality(reason) => Err(reason),
            };
            match result {
                Ok(Some(item)) => report.accepted.push(item),
                Ok(None) => {}
                Err(reason) => report.rejected.push(RejectedItem {
                    question: cand.question,
                    source: page.url.clone(),
                    reason,
                }),
            }
        }
    }
    report
}

/// Vòng tự học đầy đủ cho CLI/REPL: tìm nguồn → tải → tóm tắt → tự kiểm tra → lưu.
pub fn self_learn(engine: &mut Engine, input: &str, max_pages: usize) -> LearnReport {
    let gathered = gather(input, max_pages);
    apply_gathered(engine, gathered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chan_url_khong_an_toan() {
        assert!(is_safe_url("https://vi.wikipedia.org/wiki/Rust"));
        assert!(is_safe_url("http://example.org/a?b=1"));
        assert!(!is_safe_url("file:///C:/Windows/win.ini"));
        assert!(!is_safe_url("ftp://example.org/x"));
        assert!(!is_safe_url("http://localhost:8787/api/ask"));
        assert!(!is_safe_url("http://127.0.0.1:8787/"));
        assert!(!is_safe_url("http://192.168.1.1/admin"));
        assert!(!is_safe_url("http://10.0.0.5/"));
        assert!(!is_safe_url("https://example.org/a b"));
    }

    #[test]
    fn ma_hoa_va_giai_ma_url() {
        let enc = percent_encode("Rust (ngôn ngữ lập trình)");
        assert!(enc.contains("%28") && enc.contains("%C3%B4"));
        assert_eq!(percent_decode(&enc), "Rust (ngôn ngữ lập trình)");
        assert_eq!(percent_decode("https%3A%2F%2Frust-lang.org%2F"), "https://rust-lang.org/");
    }

    #[test]
    fn boc_lien_ket_ket_qua_duckduckgo() {
        let html = r#"<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad_domain%3Dx&amp;rut=1">Ad</a>
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F&amp;rut=2">Rust</a>
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FRust_(programming_language)&amp;rut=3">Wiki</a>
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F&amp;rut=4">Rust again</a>"#;
        let links = extract_result_links(html, 5);
        assert_eq!(links, vec!["https://rust-lang.org/".to_string(), "https://en.wikipedia.org/wiki/Rust_(programming_language)".to_string()]);
        assert_eq!(extract_result_links(html, 1).len(), 1);
    }

    #[test]
    fn boc_van_ban_tu_html() {
        let html = r#"<html><head><title>Rust (ngôn ngữ lập trình) - Wikipedia</title>
            <style>.x{color:red}</style><script>var a = "<p>không phải nội dung</p>";</script></head>
            <body><!-- ghi chú --><h1>Rust</h1><p>Rust là một ngôn ngữ lập trình &amp; hệ thống.</p>
            <div>An toàn bộ nhớ &lt;quan trọng&gt;.</div></body></html>"#;
        assert_eq!(extract_title(html).as_deref(), Some("Rust (ngôn ngữ lập trình)"));
        let text = html_to_text(html);
        assert!(text.contains("Rust là một ngôn ngữ lập trình & hệ thống."), "text = {}", text);
        assert!(text.contains("An toàn bộ nhớ <quan trọng>."), "text = {}", text);
        assert!(!text.contains("không phải nội dung") && !text.contains("color:red"), "text = {}", text);
    }

    #[test]
    fn doc_truong_json_co_dau_thoat() {
        let json = r#"{"title":"Rust","extract":"Rust là ngôn ngữ \"hệ thống\".\nAn toàn."}"#;
        assert_eq!(extract_json_string_field(json, "title").as_deref(), Some("Rust"));
        assert_eq!(extract_json_string_field(json, "extract").as_deref(), Some("Rust là ngôn ngữ \"hệ thống\".\nAn toàn."));
    }

    #[test]
    fn tach_cau_ba_ngon_ngu() {
        let vi = "Rust là ngôn ngữ lập trình hệ thống. Nó tập trung vào an toàn bộ nhớ! Bạn có biết không?";
        assert_eq!(split_sentences(vi).len(), 3);
        let en = "Rust is a systems programming language. It focuses on memory safety. Version 3.14 shipped later.";
        let s = split_sentences(en);
        assert_eq!(s.len(), 3, "s = {:?}", s);
        assert!(s[2].contains("3.14"));
        let zh = "Rust 是一种系统编程语言。它注重内存安全！你知道吗？";
        assert_eq!(split_sentences(zh).len(), 3);
    }

    #[test]
    fn tom_tat_chon_dung_cau_trong_tam() {
        let text = "Trời hôm nay mát mẻ và có gió nhẹ. Rust là ngôn ngữ lập trình hệ thống tập trung vào an toàn bộ nhớ và tốc độ. Rust được Mozilla phát triển từ năm 2010 và ngày càng phổ biến. Cuối tuần tôi thường đi dạo quanh hồ.";
        let sum = summarize(text, 2, 220);
        assert!(sum.contains("Rust"), "sum = {}", sum);
        assert!(sum.chars().count() <= 220, "sum = {}", sum);
        assert!(sum.chars().count() >= 40, "sum = {}", sum);
    }

    #[test]
    fn sinh_cau_hoi_dap_tu_trang() {
        let text = "Rust là một ngôn ngữ lập trình hệ thống tập trung vào an toàn bộ nhớ và tốc độ xử lý. Rust được Mozilla phát triển từ năm 2010 và ngày càng được dùng nhiều trong các dự án hệ thống.";
        let c = candidates_from_page(Some("Rust (ngôn ngữ lập trình)"), text, Lang::Vi);
        assert!(!c.is_empty());
        assert_eq!(c[0].question, "Rust (ngôn ngữ lập trình) là gì?");
        assert!(c.iter().any(|x| x.question == "Rust là gì?" && x.answer.contains("hệ thống")), "c = {:?}", c);
        assert!(c.len() <= 3);
        // Trang quá ngắn thì không sinh gì.
        assert!(candidates_from_page(Some("X"), "Quá ngắn.", Lang::Vi).is_empty());
    }
}
