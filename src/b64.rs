//! Mã hoá / giải mã Base64 chuẩn RFC 4648 (bảng chữ A–Z a–z 0–9 + /, đệm =) — 0 crate.
//! Dùng để đóng gói ảnh người dùng gửi kèm (data URL cho model xem ảnh) và kiểm tra dữ liệu ảnh
//! từ web API.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Mã hoá `bytes` thành chuỗi Base64 (có đệm `=` cho đủ bội số 4).
pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { ALPHABET[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { ALPHABET[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn value_of(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Giải mã chuỗi Base64 (bỏ qua khoảng trắng/xuống dòng). Từ chối ký tự lạ, độ dài sai và đệm
/// không hợp lệ. Không cấp phát theo kích thước khai báo — chỉ theo độ dài chuỗi thật.
pub fn decode(s: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("dữ liệu Base64 có độ dài không chia hết cho 4".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let chunks = bytes.len() / 4;
    for (ci, chunk) in bytes.chunks(4).enumerate() {
        let last = ci + 1 == chunks;
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err("đệm '=' trong Base64 không hợp lệ".to_string());
        }
        let mut n = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            let v = if b == b'=' {
                if i < 4 - pad {
                    return Err("ký tự '=' đặt sai vị trí trong Base64".to_string());
                }
                0
            } else {
                value_of(b).ok_or_else(|| format!("ký tự không hợp lệ trong Base64: {:?}", b as char))?
            };
            n = (n << 6) | v;
        }
        out.push(((n >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if pad < 1 {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ma_hoa_va_giai_ma_khop_vectors_chuan() {
        assert_eq!(encode(b""), "");
        assert_eq!(encode(b"f"), "Zg==");
        assert_eq!(encode(b"fo"), "Zm8=");
        assert_eq!(encode(b"foo"), "Zm9v");
        assert_eq!(encode(b"foob"), "Zm9vYg==");
        assert_eq!(encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode(&[0u8, 255, 128, 1]), "AP+AAQ==");
        for len in [0usize, 1, 2, 3, 4, 5, 6, 7, 100, 1023] {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let enc = encode(&data);
            assert_eq!(enc.len() % 4, 0);
            assert_eq!(decode(&enc).unwrap(), data, "len = {}", len);
        }
        // Bỏ qua xuống dòng/khoảng trắng khi giải mã.
        assert_eq!(decode("Zm9v\nYmFy").unwrap(), b"foobar");
    }

    #[test]
    fn giai_ma_tu_choi_du_lieu_hong() {
        assert!(decode("abc").is_err());
        assert!(decode("ab!d").is_err());
        assert!(decode("====").is_err());
        assert!(decode("Zg==Zg==").is_err());
        assert!(decode("Z===").is_err());
        assert!(decode("Zm9v YmFy").is_ok());
        assert!(decode("").unwrap().is_empty());
    }
}
