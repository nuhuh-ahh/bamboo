//! Chuẩn hoá tiếng Việt về dạng dựng sẵn (NFC) — viết tay, không dùng bảng Unicode ngoài.
//!
//! Tiếng Việt có thể được gõ ở dạng tổ hợp (NFD): `e` + `◌̂` (U+0302) + `◌́` (U+0301) thay vì `ế`
//! (U+1EBF). Tokenizer cần cùng một dạng để không tách một chữ thành nhiều mảnh khác nhau.
//! Hàm [`normalize_vi`] gộp nguyên âm + dấu biến âm (mũ/trăng/móc) + dấu thanh (sắc/huyền/hỏi/ngã/nặng)
//! thành ký tự dựng sẵn tương ứng; ký tự khác giữ nguyên.

/// Thứ tự dấu thanh: không dấu, sắc, huyền, hỏi, ngã, nặng.
const TONE_ACUTE: char = '\u{0301}';
const TONE_GRAVE: char = '\u{0300}';
const TONE_HOOK: char = '\u{0309}';
const TONE_TILDE: char = '\u{0303}';
const TONE_DOT: char = '\u{0323}';

const MOD_CIRCUMFLEX: char = '\u{0302}'; // dấu mũ: a→â, e→ê, o→ô
const MOD_BREVE: char = '\u{0306}'; // dấu trăng: a→ă
const MOD_HORN: char = '\u{031B}'; // dấu móc: o→ơ, u→ư

// Bảng ký tự dựng sẵn: 12 nguyên âm × 6 thanh (không, sắc, huyền, hỏi, ngã, nặng).
// Thứ tự nguyên âm: a, ă, â, e, ê, i, o, ô, ơ, u, ư, y.
const VI_LOWER: [[char; 6]; 12] = [
    ['\u{0061}', '\u{00E1}', '\u{00E0}', '\u{1EA3}', '\u{00E3}', '\u{1EA1}'], // a á à ả ã ạ
    ['\u{0103}', '\u{1EAF}', '\u{1EB1}', '\u{1EB3}', '\u{1EB5}', '\u{1EB7}'], // ă ắ ằ ẳ ẵ ặ
    ['\u{00E2}', '\u{1EA5}', '\u{1EA7}', '\u{1EA9}', '\u{1EAB}', '\u{1EAD}'], // â ấ ầ ẩ ẫ ậ
    ['\u{0065}', '\u{00E9}', '\u{00E8}', '\u{1EBB}', '\u{1EBD}', '\u{1EB9}'], // e é è ẻ ẽ ẹ
    ['\u{00EA}', '\u{1EBF}', '\u{1EC1}', '\u{1EC3}', '\u{1EC5}', '\u{1EC7}'], // ê ế ề ể ễ ệ
    ['\u{0069}', '\u{00ED}', '\u{00EC}', '\u{1EC9}', '\u{0129}', '\u{1ECB}'], // i í ì ỉ ĩ ị
    ['\u{006F}', '\u{00F3}', '\u{00F2}', '\u{1ECF}', '\u{00F5}', '\u{1ECD}'], // o ó ò ỏ õ ọ
    ['\u{00F4}', '\u{1ED1}', '\u{1ED3}', '\u{1ED5}', '\u{1ED7}', '\u{1ED9}'], // ô ố ồ ổ ỗ ộ
    ['\u{01A1}', '\u{1EDB}', '\u{1EDD}', '\u{1EDF}', '\u{1EE1}', '\u{1EE3}'], // ơ ớ ờ ở ỡ ợ
    ['\u{0075}', '\u{00FA}', '\u{00F9}', '\u{1EE7}', '\u{0169}', '\u{1EE5}'], // u ú ù ủ ũ ụ
    ['\u{01B0}', '\u{1EE9}', '\u{1EEB}', '\u{1EED}', '\u{1EEF}', '\u{1EF1}'], // ư ứ ừ ử ữ ự
    ['\u{0079}', '\u{00FD}', '\u{1EF3}', '\u{1EF7}', '\u{1EF9}', '\u{1EF5}'], // y ý ỳ ỷ ỹ ỵ
];

const VI_UPPER: [[char; 6]; 12] = [
    ['\u{0041}', '\u{00C1}', '\u{00C0}', '\u{1EA2}', '\u{00C3}', '\u{1EA0}'], // A Á À Ả Ã Ạ
    ['\u{0102}', '\u{1EAE}', '\u{1EB0}', '\u{1EB2}', '\u{1EB4}', '\u{1EB6}'], // Ă Ắ Ằ Ẳ Ẵ Ặ
    ['\u{00C2}', '\u{1EA4}', '\u{1EA6}', '\u{1EA8}', '\u{1EAA}', '\u{1EAC}'], // Â Ấ Ầ Ẩ Ẫ Ậ
    ['\u{0045}', '\u{00C9}', '\u{00C8}', '\u{1EBA}', '\u{1EBC}', '\u{1EB8}'], // E É È Ẻ Ẽ Ẹ
    ['\u{00CA}', '\u{1EBE}', '\u{1EC0}', '\u{1EC2}', '\u{1EC4}', '\u{1EC6}'], // Ê Ế Ề Ể Ễ Ệ
    ['\u{0049}', '\u{00CD}', '\u{00CC}', '\u{1EC8}', '\u{0128}', '\u{1ECA}'], // I Í Ì Ỉ Ĩ Ị
    ['\u{004F}', '\u{00D3}', '\u{00D2}', '\u{1ECE}', '\u{00D5}', '\u{1ECC}'], // O Ó Ò Ỏ Õ Ọ
    ['\u{00D4}', '\u{1ED0}', '\u{1ED2}', '\u{1ED4}', '\u{1ED6}', '\u{1ED8}'], // Ô Ố Ồ Ổ Ỗ Ộ
    ['\u{01A0}', '\u{1EDA}', '\u{1EDC}', '\u{1EDE}', '\u{1EE0}', '\u{1EE2}'], // Ơ Ớ Ờ Ở Ỡ Ợ
    ['\u{0055}', '\u{00DA}', '\u{00D9}', '\u{1EE6}', '\u{0168}', '\u{1EE4}'], // U Ú Ù Ủ Ũ Ụ
    ['\u{01AF}', '\u{1EE8}', '\u{1EEA}', '\u{1EEC}', '\u{1EEE}', '\u{1EF0}'], // Ư Ứ Ừ Ử Ữ Ự
    ['\u{0059}', '\u{00DD}', '\u{1EF2}', '\u{1EF6}', '\u{1EF8}', '\u{1EF4}'], // Y Ý Ỳ Ỷ Ỹ Ỵ
];

/// Trả về `(chỉ số nguyên âm 0..12, có phải chữ hoa không)` nếu `c` là một trong 12 nguyên âm
/// (kể cả dạng đã mang dấu biến âm như ă, â, ê, ô, ơ, ư).
fn vowel_index(c: char) -> Option<(usize, bool)> {
    Some(match c {
        'a' => (0, false),
        'ă' => (1, false),
        'â' => (2, false),
        'e' => (3, false),
        'ê' => (4, false),
        'i' => (5, false),
        'o' => (6, false),
        'ô' => (7, false),
        'ơ' => (8, false),
        'u' => (9, false),
        'ư' => (10, false),
        'y' => (11, false),
        'A' => (0, true),
        'Ă' => (1, true),
        'Â' => (2, true),
        'E' => (3, true),
        'Ê' => (4, true),
        'I' => (5, true),
        'O' => (6, true),
        'Ô' => (7, true),
        'Ơ' => (8, true),
        'U' => (9, true),
        'Ư' => (10, true),
        'Y' => (11, true),
        _ => return None,
    })
}

fn tone_index(c: char) -> Option<usize> {
    Some(match c {
        TONE_ACUTE => 1,
        TONE_GRAVE => 2,
        TONE_HOOK => 3,
        TONE_TILDE => 4,
        TONE_DOT => 5,
        _ => return None,
    })
}

fn modifier_kind(c: char) -> Option<u8> {
    Some(match c {
        MOD_CIRCUMFLEX => 0,
        MOD_BREVE => 1,
        MOD_HORN => 2,
        _ => return None,
    })
}

/// Ghép dấu biến âm vào nguyên âm gốc: trả về chỉ số nguyên âm mới, hoặc `None` nếu tổ hợp không hợp lệ.
fn apply_modifier(idx: usize, modifier: Option<u8>) -> Option<usize> {
    match modifier {
        None => Some(idx),
        Some(0) => match idx {
            0 => Some(2), // a + ^ → â
            3 => Some(4), // e + ^ → ê
            6 => Some(7), // o + ^ → ô
            _ => None,
        },
        Some(1) => match idx {
            0 => Some(1), // a + ă → ă
            _ => None,
        },
        Some(2) => match idx {
            6 => Some(8), // o + ơ → ơ
            9 => Some(10), // u + ư → ư
            _ => None,
        },
        Some(_) => None,
    }
}

/// Dấu tổ hợp Unicode (combining mark) thường gặp — dùng để giữ dấu dính với chữ khi tách từ.
pub fn is_combining_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Gộp nguyên âm tiếng Việt + dấu thành ký tự dựng sẵn (NFC cho vùng tiếng Việt).
///
/// Ví dụ: `"Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t"` → `"Tiếng Việt"`.
pub fn normalize_vi(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let Some((idx, upper)) = vowel_index(c) {
            let mut j = i + 1;
            let mut modifier: Option<u8> = None;
            let mut tone: Option<usize> = None;
            while j < chars.len() {
                let m = chars[j];
                if let Some(k) = modifier_kind(m) {
                    if modifier.is_some() {
                        break;
                    }
                    modifier = Some(k);
                    j += 1;
                    continue;
                }
                if let Some(t) = tone_index(m) {
                    if tone.is_some() {
                        break;
                    }
                    tone = Some(t);
                    j += 1;
                    continue;
                }
                break;
            }
            if j > i + 1 {
                if let Some(final_idx) = apply_modifier(idx, modifier) {
                    let t = tone.unwrap_or(0);
                    out.push(if upper { VI_UPPER[final_idx][t] } else { VI_LOWER[final_idx][t] });
                    i = j;
                    continue;
                }
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gop_dau_tieng_viet_nfd_thanh_nfc() {
        let nfd = "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t";
        assert_eq!(normalize_vi(nfd), "Tiếng Việt");
        let nfd2 = "Ho\u{0323}c sinh cha\u{0309}i kho\u{0309}e, ho\u{0323}c gio\u{0309}i.";
        assert_eq!(normalize_vi(nfd2), "Học sinh chải khỏe, học giỏi.");
        // Thứ tự dấu khác nhau (thanh trước, biến âm sau) vẫn gộp đúng.
        let alt = "Vie\u{0323}\u{0302}t";
        assert_eq!(normalize_vi(alt), "Việt");
        let alt2 = "cha\u{0309}i";
        assert_eq!(normalize_vi(alt2), "chải");
    }

    #[test]
    fn du_12_nguyen_am_du_6_thanh_hoa_thuong() {
        for row in VI_LOWER.iter().chain(VI_UPPER.iter()) {
            for &c in row {
                let s = c.to_string();
                assert_eq!(normalize_vi(&s), s, "ký tự dựng sẵn phải giữ nguyên: {:?}", c);
            }
        }
        assert_eq!(normalize_vi("A\u{0302}\u{0300}"), "Ầ");
        assert_eq!(normalize_vi("u\u{031B}\u{0303}"), "ữ");
        assert_eq!(normalize_vi("O\u{031B}\u{0323}"), "Ợ");
        assert_eq!(normalize_vi("a\u{0306}\u{0301}"), "ắ");
    }

    #[test]
    fn giu_nguyen_chu_khac_va_to_hop_la() {
        assert_eq!(normalize_vi("xin chào 中文 🎉"), "xin chào 中文 🎉");
        // Tổ hợp không hợp lệ (i + dấu mũ) giữ nguyên từng ký tự.
        assert_eq!(normalize_vi("i\u{0302}"), "i\u{0302}");
        // "đ" là ký tự dựng sẵn, không có dấu tổ hợp.
        assert_eq!(normalize_vi("đi học"), "đi học");
    }
}
