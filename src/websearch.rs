//! Tìm kiếm web cho phần trả lời thay thế: tìm bằng DuckDuckGo (giao diện HTML), lấy tiêu đề +
//! trích đoạn, rồi đọc nhanh trang đầu tiên và tóm tắt trích xuất để đưa vào ngữ cảnh của LLM.
//!
//! Dùng lại `autolearn::fetch` (curl hệ điều hành, chặn địa chỉ nội bộ, giới hạn 3 MB) và
//! `autolearn::html_to_text` / `summarize`. Tắt bằng biến môi trường `BAMBOO_SEARCH=0`.

use crate::autolearn;

#[derive(Debug, Clone, PartialEq)]
pub struct WebResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Tìm kiếm web có bật không (mặc định bật; `BAMBOO_SEARCH=0|off|false|no` để tắt).
pub fn enabled() -> bool {
    !std::env::var("BAMBOO_SEARCH")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(false)
}

/// Có nên tìm kiếm cho câu này không: cần ít nhất 2 từ có chữ/số và tổng ≥ 8 ký tự chữ/số.
/// Câu một từ vô nghĩa kiểu "sdudncusdncunc" sẽ bỏ qua tìm kiếm cho nhanh.
pub fn should_search(question: &str) -> bool {
    let words = question.split_whitespace().filter(|w| w.chars().any(|c| c.is_alphanumeric())).count();
    let alnum = question.chars().filter(|c| c.is_alphanumeric()).count();
    words >= 2 && alnum >= 8
}

/// Rút URL thật từ href của DuckDuckGo (`//duckduckgo.com/l/?uddg=<mã hoá>&rut=...`) hoặc href trực tiếp.
pub fn target_url(href: &str) -> Option<String> {
    let href = href.trim();
    if let Some(pos) = href.find("uddg=") {
        let rest = &href[pos + 5..];
        let end = rest.find(|c| c == '&' || c == '"' || c == '\'' || c == ' ').unwrap_or(rest.len());
        let target = autolearn::percent_decode(&rest[..end]);
        if target.starts_with("http://") || target.starts_with("https://") {
            return Some(target);
        }
        return None;
    }
    if href.starts_with("http://") || href.starts_with("https://") {
        Some(href.to_string())
    } else {
        None
    }
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{}=\"", name);
    let pos = tag.find(&needle)?;
    let rest = &tag[pos + needle.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn clean_fragment(fragment: &str) -> String {
    autolearn::html_to_text(fragment).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Bóc kết quả từ trang HTML của DuckDuckGo: tiêu đề, URL thật, trích đoạn (đã bỏ thẻ HTML).
pub fn parse_results(html: &str, max: usize) -> Vec<WebResult> {
    let mut out: Vec<WebResult> = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find("class=\"result__a\"") {
        let after = &rest[pos..];
        let Some(open_end) = after.find('>') else { break };
        let open_tag = &after[..open_end];
        let href = attr(open_tag, "href").unwrap_or_default();
        let body_and_rest = &after[open_end + 1..];
        let Some(close) = body_and_rest.find("</a>") else { break };
        let title = clean_fragment(&body_and_rest[..close]);
        let after_title = &body_and_rest[close + 4..];
        // Trích đoạn nằm trong khối giữa tiêu đề này và tiêu đề kết quả kế tiếp.
        let next = after_title.find("class=\"result__a\"").unwrap_or(after_title.len());
        let block = &after_title[..next];
        let mut snippet = String::new();
        if let Some(sp) = block.find("class=\"result__snippet\"") {
            let s_after = &block[sp..];
            if let Some(gt) = s_after.find('>') {
                let inner = &s_after[gt + 1..];
                let end = inner
                    .find("</a>")
                    .or_else(|| inner.find("</td>"))
                    .or_else(|| inner.find("</div>"))
                    .unwrap_or(inner.len());
                snippet = clean_fragment(&inner[..end]);
            }
        }
        if let Some(url) = target_url(&href) {
            let host = url.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("");
            if autolearn::is_safe_url(&url) && !host.contains("duckduckgo.com") && !out.iter().any(|r| r.url == url) && !title.is_empty() {
                out.push(WebResult { title, url, snippet });
                if out.len() >= max {
                    break;
                }
            }
        }
        rest = after_title;
    }
    out
}

/// Tìm kiếm DuckDuckGo, trả về tối đa `max` kết quả.
pub fn search(query: &str, max: usize) -> Result<Vec<WebResult>, String> {
    let url = format!("https://html.duckduckgo.com/html/?q={}", autolearn::percent_encode(query));
    let html = autolearn::fetch(&url)?;
    let results = parse_results(&html, max);
    if results.is_empty() {
        return Err(format!("Không tìm thấy kết quả tìm kiếm cho \"{}\".", query));
    }
    Ok(results)
}

/// Tìm kiếm rồi đọc nhanh `fetch_pages` trang đầu để có nội dung chi tiết. Trả về danh sách
/// (tiêu đề + nguồn, trích đoạn/tóm tắt) — tối đa 4 mục, bỏ qua lỗi mạng lẻ tẻ.
pub fn search_and_read(query: &str, max_results: usize, fetch_pages: usize) -> Vec<(String, String)> {
    let mut items: Vec<(String, String)> = Vec::new();
    let results = match search(query, max_results) {
        Ok(r) => r,
        Err(_) => return items,
    };
    for r in results.iter().take(fetch_pages) {
        if let Ok(html) = autolearn::fetch(&r.url) {
            let text = autolearn::html_to_text(&html);
            let summary = autolearn::summarize(&text, 3, 600);
            if summary.chars().count() >= 60 {
                items.push((format!("{} — {}", r.title, r.url), summary));
            }
        }
    }
    for r in results.iter() {
        if items.len() >= 4 {
            break;
        }
        if r.snippet.chars().count() >= 20 && !items.iter().any(|(t, _)| t.contains(&r.url)) {
            items.push((format!("{} — {}", r.title, r.url), r.snippet.clone()));
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<div class="results">
      <div class="result results_links">
        <div class="result__body">
          <h2 class="result__title">
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fvi.wikipedia.org%2Fwiki%2F%C4%90a_v%C5%A9_tr%E1%BB%A5&amp;rut=abc">Đa vũ trụ - Wikipedia tiếng Việt</a>
          </h2>
          <div class="result__extras"><div class="result__extras__url">https://vi.wikipedia.org</div></div>
          <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fvi.wikipedia.org%2Fwiki%2F%C4%90a_v%C5%A9_tr%E1%BB%A5">Đa <b>vũ trụ</b> là giả thuyết về các <b>vũ trụ</b> song song.</a>
        </div>
      </div>
      <div class="result results_links">
        <div class="result__body">
          <h2 class="result__title">
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fmultiverse&amp;rut=def">Multiverse &amp; You</a>
          </h2>
          <a class="result__snippet" href="x">A short &quot;explainer&quot; on parallel universes.</a>
        </div>
      </div>
      <div class="result results_links result--ad">
        <a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=ads.example">Quảng cáo</a>
        <a class="result__snippet" href="x">Mua ngay</a>
      </div>
    </div>"#;

    #[test]
    fn boc_ket_qua_ddg_va_bo_quang_cao() {
        let r = parse_results(SAMPLE, 5);
        assert_eq!(r.len(), 2, "{:?}", r);
        assert_eq!(r[0].title, "Đa vũ trụ - Wikipedia tiếng Việt");
        assert_eq!(r[0].url, "https://vi.wikipedia.org/wiki/Đa_vũ_trụ");
        assert_eq!(r[0].snippet, "Đa vũ trụ là giả thuyết về các vũ trụ song song.");
        assert_eq!(r[1].title, "Multiverse & You");
        assert_eq!(r[1].url, "https://example.org/multiverse");
        assert_eq!(r[1].snippet, "A short \"explainer\" on parallel universes.");
        // Giới hạn số kết quả.
        assert_eq!(parse_results(SAMPLE, 1).len(), 1);
        // Trang không có kết quả.
        assert!(parse_results("<html><body>Không có gì</body></html>", 5).is_empty());
    }

    #[test]
    fn nhan_dien_url_va_khi_nao_can_tim_kiem() {
        assert_eq!(
            target_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=z").as_deref(),
            Some("https://example.com/a?b=1")
        );
        assert_eq!(target_url("https://example.com/direct").as_deref(), Some("https://example.com/direct"));
        assert_eq!(target_url("javascript:alert(1)"), None);
        assert_eq!(target_url("/relative/link"), None);

        assert!(should_search("vì sao trời có màu xanh?"));
        assert!(should_search("who won the 2022 world cup"));
        assert!(!should_search("sdudncusdncunc"));
        assert!(!should_search("chào bạn"));
        assert!(!should_search(""));
    }

    #[test]
    fn bat_tat_bang_bien_moi_truong() {
        // Không đặt biến môi trường trong test (để không ảnh hưởng test khác chạy song song);
        // chỉ kiểm tra mặc định là bật khi biến chưa được đặt.
        if std::env::var("BAMBOO_SEARCH").is_err() {
            assert!(enabled());
        }
    }
}
