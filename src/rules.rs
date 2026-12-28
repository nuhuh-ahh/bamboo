//! Bộ luật thời gian: giờ, ngày, thứ trong tuần theo giờ Việt Nam (UTC+7).
//! Các câu trò chuyện xã giao nằm ở `chat.rs`; kỹ năng lập trình nằm ở `code/`.

use std::time::{SystemTime, UNIX_EPOCH};

pub const WD: [&str; 7] = ["Chủ nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"];

pub const HELP_TEXT: &str = "\
Tôi là BAMBOO-1 — mô hình ngôn ngữ nhỏ gọn tự chế, chạy ngoại tuyến trên máy bạn (Rust thuần, không mạng nơ-ron).

Những gì tôi làm được:
  • Trả lời bằng tiếng Việt, tiếng Anh (English) và tiếng Trung (中文) — tự nhận diện ngôn ngữ câu hỏi.
  • Kho tri thức hơn 4.200 mục / 8.600 câu hỏi: địa lý, lịch sử, văn hóa, khoa học, toán, công nghệ,
    lập trình, đời sống, thể thao, văn học, kinh tế; từ vựng Việt–Anh–Trung, thủ đô các nước,
    động từ bất quy tắc, nguyên tố hoá học, bảng nhân/cộng/trừ/bình phương/lập phương/luỹ thừa.
  • Trò chuyện tự nhiên: chào hỏi, kể chuyện cười, động viên khi bạn buồn, nhớ tên bạn,
    nhắc lại câu trước, nhắc lại điều đã nói theo chủ đề, tóm tắt câu trả lời...
  • Viết code mẫu bằng Rust, Python, JavaScript, C++, C, Java, Go. Ví dụ:
    \"viết hàm kiểm tra số nguyên tố bằng Python\", \"write a fibonacci function in python\", \"用python写斐波那契函数\".
  • Tính toán: 2 + 3 * 4, 10% của 200, căn bậc hai của 16, 5 giai thừa, \"what is 7 times 8\", \"12乘以12等于多少\".
  • Xem giờ, ngày, thứ trong tuần (giờ Việt Nam, UTC+7) bằng cả ba ngôn ngữ.
  • Bộ nhớ ngữ cảnh hội thoại sức chứa 1.000.000 token; từ điển vốn từ hơn 231.000 từ.
  • Viết tiếp văn bản theo mẫu câu đã học.
  • Học kiến thức mới do bạn dạy và ghi nhớ sang lần chạy sau.
  • Tự học từ web: tìm nguồn, tải trang, tóm tắt, tự kiểm tra trùng/mâu thuẫn rồi lưu kèm nguồn;
    bạn có thể phán \"đúng/sai\" để mô hình ẩn mục sai đi.
  • Hai model: BAMBOO-1 (miễn phí) và BAMBOO-2 (bản test thông minh hơn, khuyến nghị dùng) — cả hai
    đều được huấn luyện từ AI, BAMBOO-2 là bản fork của BAMBOO-1 nhưng trả lời tự nhiên hơn.
  • Khi kho tri thức chưa đủ tự tin: tự tìm kiếm web, dùng kỹ năng trong thư mục skills/ và
    công cụ MCP (mcp.json) để trả lời.

Lệnh:
  /model [bamboo-1|bamboo-2]        Xem hoặc đổi model đang dùng
  /ky-nang                          Liệt kê kỹ năng đang có
  /hoc <câu hỏi> => <câu trả lời>   Dạy tôi một kiến thức mới (hoặc gõ /hoc rồi nhập từng dòng)
  /hocweb <URL hoặc chủ đề>         Tự học từ web (ví dụ: /hocweb https://vi.wikipedia.org/wiki/Rust)
  /dung <id> · /sai <id>            Ghi phiếu đúng/sai cho một mục (mục bị sai sẽ bị ẩn)
  /viet <cụm từ>                    Viết tiếp văn bản từ cụm từ bạn đưa
  /thongke                          Xem thống kê bộ nhớ mô hình
  /nguon                            Bật/tắt hiển thị nguồn tri thức và điểm số
  /luu                              Xem nơi lưu kiến thức đã học
  /thoat                            Thoát

Ví dụ: thủ đô của Việt Nam là gì?  |  What is the capital of France?  |  法国的首都是哪里？  |  viết hàm fibonacci bằng Python  |  kể chuyện cười đi";

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Ngày dương lịch từ số ngày kể từ 1970-01-01 (thuật toán của Howard Hinnant).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// (giờ, phút, ngày, tháng, năm, thứ trong tuần 0=CN) theo giờ Việt Nam UTC+7.
pub fn vn_now() -> (u32, u32, u32, u32, i64, usize) {
    let t = now_unix() + 7 * 3600;
    let days = t.div_euclid(86_400);
    let secs = t.rem_euclid(86_400);
    let (y, mo, d) = civil_from_days(days);
    let wd = ((days.rem_euclid(7) + 4) % 7) as usize; // 1970-01-01 là Thứ Năm
    ((secs / 3600) as u32, ((secs % 3600) / 60) as u32, d, mo, y, wd)
}

pub fn try_rule(fnorm: &str) -> Option<String> {
    let s = fnorm;
    if matches!(
        s,
        "may gio" | "bay gio la may gio" | "gio la may gio" | "bay gio may gio" | "may gio roi"
            | "bay gio la gio may" | "may gio vay" | "gio hien tai" | "bay gio la may gio roi"
    ) {
        let (h, m, _, _, _, _) = vn_now();
        return Some(format!("Bây giờ là {} giờ {:02} phút (giờ Việt Nam, UTC+7).", h, m));
    }
    if matches!(
        s,
        "hom nay la thu may" | "hom nay thu may" | "hom nay la ngay may" | "hom nay ngay may"
            | "hom nay la thu may ngay may" | "hom nay" | "ngay hom nay" | "hom nay la ngay bao nhieu"
            | "hom nay thu bao nhieu" | "bay gio la ngay may" | "hom nay la ngay gi"
    ) {
        let (_, _, d, mo, y, wd) = vn_now();
        return Some(format!("Hôm nay là {} ngày {} tháng {} năm {}.", WD[wd], d, mo, y));
    }
    None
}

const EN_WD: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const EN_MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
];
const ZH_WD: [&str; 7] = ["星期日", "星期一", "星期二", "星期三", "星期四", "星期五", "星期六"];

/// Luật thời gian cho cả ba ngôn ngữ (giờ Việt Nam, UTC+7).
pub fn try_rule_lang(raw: &str, lang: crate::lang::Lang) -> Option<String> {
    match lang {
        crate::lang::Lang::Vi => try_rule(&crate::text::fold_norm(raw)),
        crate::lang::Lang::En => {
            let t: String = raw
                .trim()
                .to_lowercase()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '\'')
                .collect();
            let s = t.split_whitespace().collect::<Vec<_>>().join(" ");
            if matches!(
                s.as_str(),
                "what time is it" | "what is the time" | "what time is it now" | "what s the time" | "current time" | "time now" | "tell me the time" | "what is the current time"
            ) {
                let (h, m, _, _, _, _) = vn_now();
                return Some(format!("It is {:02}:{:02} (Vietnam time, UTC+7).", h, m));
            }
            if matches!(
                s.as_str(),
                "what day is it today" | "what day is today" | "what is today s date" | "what is today's date" | "what date is it" | "what is the date today" | "today s date" | "what is the date" | "what day is it"
            ) {
                let (_, _, d, mo, y, wd) = vn_now();
                return Some(format!("Today is {}, {} {}, {}.", EN_WD[wd], EN_MONTHS[(mo - 1) as usize], d, y));
            }
            None
        }
        crate::lang::Lang::Zh => {
            let s: String = raw
                .trim()
                .chars()
                .filter(|c| !c.is_whitespace() && !matches!(c, '？' | '?' | '。' | '.' | '！' | '!'))
                .collect();
            if matches!(s.as_str(), "现在几点" | "现在几点了" | "现在是什么时间" | "现在什么时间" | "几点了" | "现在几点钟" | "现在几点钟了") {
                let (h, m, _, _, _, _) = vn_now();
                return Some(format!("现在是 {:02}:{:02}（越南时间，UTC+7）。", h, m));
            }
            if matches!(s.as_str(), "今天几号" | "今天是什么日子" | "今天星期几" | "今天是几月几号" | "今天日期" | "今天是星期几" | "今天几月几号") {
                let (_, _, d, mo, y, wd) = vn_now();
                return Some(format!("今天是{}年{}月{}日，{}。", y, mo, d, ZH_WD[wd]));
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doi_ngay_dung_moc() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
        assert_eq!(civil_from_days(20_812), (2026, 12, 25));
    }

    #[test]
    fn gio_viet_nam_hop_le() {
        let (h, m, d, mo, y, wd) = vn_now();
        assert!(h < 24 && m < 60 && (1..=31).contains(&d) && (1..=12).contains(&mo) && y >= 2026 && wd < 7);
    }

    #[test]
    fn luat_thoi_gian() {
        assert!(try_rule("thu do cua viet nam").is_none());
        let d = try_rule("hom nay la thu may").unwrap();
        assert!(d.starts_with("Hôm nay là Thứ") || d.starts_with("Hôm nay là Chủ nhật"));
        assert!(try_rule("may gio").unwrap().contains("giờ"));
    }

    #[test]
    fn luat_thoi_gian_tieng_anh_va_tieng_trung() {
        use crate::lang::Lang;
        let en = try_rule_lang("What time is it?", Lang::En).unwrap();
        assert!(en.starts_with("It is ") && en.contains("UTC+7"), "en = {}", en);
        let en_d = try_rule_lang("What day is it today?", Lang::En).unwrap();
        assert!(en_d.starts_with("Today is "), "en_d = {}", en_d);
        let zh = try_rule_lang("现在几点？", Lang::Zh).unwrap();
        assert!(zh.starts_with("现在是 ") && zh.contains("UTC+7"), "zh = {}", zh);
        let zh_d = try_rule_lang("今天星期几", Lang::Zh).unwrap();
        assert!(zh_d.starts_with("今天是") && zh_d.contains("星期"), "zh_d = {}", zh_d);
        assert!(try_rule_lang("what is the capital of france", Lang::En).is_none());
    }
}
