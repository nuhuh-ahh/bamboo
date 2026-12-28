//! BAM — Bộ nhớ Kết hợp Nhị phân (Binary Associative Memory).
//!
//! Mỗi token được ánh xạ thành một siêu vector nhị phân 2048 bit cố định (sinh từ hash).
//! Một câu được mã hóa thành tổng đại số của các vector token (unigram) cộng với
//! các cặp bigram đã "trộn thứ tự" bằng phép XOR với vector xoay vòng — kỹ thuật
//! permutation binding của điện toán siêu chiều (hyperdimensional computing).
//! Độ tương đồng = tương đồng Hamming, không cần lan truyền ngược, không trọng số học được.
//!
//! Thêm tri thức mới = chỉ thêm một vector vào bộ nhớ. Không huấn luyện lại.

use crate::rng::hash_bytes;

pub const DIM: usize = 2048;
pub const WORDS: usize = DIM / 64;
pub type Hv = [u64; WORDS];

const ROT: u32 = 13; // bước xoay khi trộn bigram
const BIGRAM_W: f32 = 0.5;

/// Vector nhị phân cố định của một token (đã bỏ dấu, viết thường).
pub fn token_vec(token: &str) -> Hv {
    let mut seed = hash_bytes(token.as_bytes(), 0x5EED_BEEF_1234_5678);
    let mut v = [0u64; WORDS];
    for slot in v.iter_mut() {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *slot = z ^ (z >> 31);
    }
    v
}

/// Xoay vòng toàn bộ 2048 bit sang trái `k` vị trí.
pub fn rotl(v: &Hv, k: u32) -> Hv {
    let k = k % DIM as u32;
    let ws = (k / 64) as usize;
    let bs = k % 64;
    let mut out = [0u64; WORDS];
    if bs == 0 {
        for i in 0..WORDS {
            out[i] = v[(i + WORDS - ws) % WORDS];
        }
    } else {
        for i in 0..WORDS {
            let a = v[(i + WORDS - ws) % WORDS];
            let b = v[(i + WORDS * 2 - ws - 1) % WORDS];
            out[i] = (a << bs) | (b >> (64 - bs));
        }
    }
    out
}

fn accumulate(sum: &mut [f32; DIM], v: &Hv, weight: f32) {
    for (wi, &word) in v.iter().enumerate() {
        let base = wi * 64;
        for b in 0..64 {
            if (word >> b) & 1 == 1 {
                sum[base + b] += weight;
            } else {
                sum[base + b] -= weight;
            }
        }
    }
}

/// Mã hóa một chuỗi token (đã bỏ dấu) kèm trọng số thành siêu vector nhị phân.
/// Thứ tự token được giữ nhờ thành phần bigram.
pub fn encode(tokens: &[(&str, f32)]) -> Hv {
    if tokens.is_empty() {
        return [0u64; WORDS];
    }
    let mut sum = [0f32; DIM];
    let mut vecs: Vec<Hv> = Vec::with_capacity(tokens.len());
    for (t, w) in tokens {
        let v = token_vec(t);
        accumulate(&mut sum, &v, *w);
        vecs.push(v);
    }
    for i in 0..tokens.len().saturating_sub(1) {
        let mut bound = [0u64; WORDS];
        let r = rotl(&vecs[i + 1], ROT);
        for j in 0..WORDS {
            bound[j] = vecs[i][j] ^ r[j];
        }
        let w = BIGRAM_W * tokens[i].1.min(tokens[i + 1].1);
        accumulate(&mut sum, &bound, w);
    }
    let mut out = [0u64; WORDS];
    for (wi, slot) in out.iter_mut().enumerate() {
        let mut word = 0u64;
        for b in 0..64 {
            if sum[wi * 64 + b] > 0.0 {
                word |= 1u64 << b;
            }
        }
        *slot = word;
    }
    out
}

/// Khoảng cách Hamming giữa hai siêu vector (số bit khác nhau).
pub fn hamming(a: &Hv, b: &Hv) -> u32 {
    let mut h = 0u32;
    for i in 0..WORDS {
        h += (a[i] ^ b[i]).count_ones();
    }
    h
}

/// Tương đồng đã chuẩn hóa trong [-1, 1]: 1 - 2*Hamming/DIM.
pub fn similarity(a: &Hv, b: &Hv) -> f32 {
    1.0 - 2.0 * (hamming(a, b) as f32) / (DIM as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotl_la_phep_xoay_vong() {
        let mut v = [0u64; WORDS];
        v[0] = 1; // bit 0
        let r = rotl(&v, 1);
        assert_eq!(r[0], 2);
        assert_eq!(rotl(&v, 64), {
            let mut e = [0u64; WORDS];
            e[1] = 1;
            e
        });
        assert_eq!(rotl(&v, 2048), v);
        // xoay 2 lần 13 bước = xoay 26 bước
        assert_eq!(rotl(&rotl(&v, 13), 13), rotl(&v, 26));
    }

    #[test]
    fn vector_cung_token_on_dinh() {
        assert_eq!(token_vec("viet"), token_vec("viet"));
        assert_ne!(token_vec("viet"), token_vec("nam"));
    }

    #[test]
    fn cau_giong_nhau_thi_tuong_dong_cao() {
        let a = encode(&[("thu", 1.0), ("do", 1.0), ("viet", 1.0), ("nam", 1.0)]);
        let b = encode(&[("thu", 1.0), ("do", 1.0), ("viet", 1.0), ("nam", 1.0)]);
        let c = encode(&[("song", 1.0), ("dai", 1.0), ("nhat", 1.0), ("chay", 1.0), ("qua", 1.0)]);
        assert_eq!(similarity(&a, &b), 1.0);
        assert!(similarity(&a, &c) < 0.3, "câu khác chủ đề phải khác xa: {}", similarity(&a, &c));
    }

    #[test]
    fn giong_mot_phan_thi_tuong_dong_cao_hon_ngau_nhien() {
        let a = encode(&[("thu", 1.0), ("do", 1.0), ("viet", 1.0), ("nam", 1.0)]);
        let b = encode(&[("thu", 1.0), ("do", 1.0), ("nuoc", 1.0), ("viet", 1.0), ("nam", 1.0)]);
        let rnd = encode(&[("meo", 1.0), ("cho", 1.0), ("chim", 1.0), ("ca", 1.0)]);
        assert!(similarity(&a, &b) > similarity(&a, &rnd) + 0.15);
        assert!(similarity(&a, &b) > 0.35);
    }

    #[test]
    fn rong_khong_panic() {
        let v = encode(&[]);
        assert_eq!(v, [0u64; WORDS]);
    }
}
