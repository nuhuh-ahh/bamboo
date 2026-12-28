//! Lượng tử hoá trọng số theo khối 32 giá trị (không crate ngoài):
//! - **Q8**: mỗi khối 32 số `f32` → 1 scale `f32` + 32 `i8` (≈ 1,125 byte/tham số, giảm ~3,6× so với f32)
//! - **Q4**: mỗi khối 32 số `f32` → 1 scale `f32` + 16 byte (32 nibble 4-bit, giá trị −8..7, ≈ 0,625 byte/tham số, giảm ~6,4×)
//!
//! Ma trận [`QuantMatrix`] lưu trọng số đã chuyển vị `[out, in]` (mỗi hàng = một đơn vị đầu ra) để
//! phép nhân `x [T, in] × W [in, out]` chỉ cần dot từng hàng liên tiếp — cache-friendly.

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantKind {
    Q8,
    Q4,
}

#[derive(Clone, Debug)]
enum QData {
    Q8(Vec<i8>),
    Q4(Vec<u8>),
}

/// Ma trận trọng số đã lượng tử hoá, lưu logic `[rows = out, cols = in]`.
#[derive(Clone, Debug)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub kind: QuantKind,
    pub blocks_per_row: usize,
    scales: Vec<f32>,
    data: QData,
}

pub fn blocks_for(len: usize) -> usize {
    (len + BLOCK - 1) / BLOCK
}

fn block_scale(data: &[f32], start: usize, end: usize, qmax: f32) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in &data[start..end] {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs > 0.0 {
        max_abs / qmax
    } else {
        1.0
    }
}

/// Lượng tử hoá một dãy `f32` sang Q8 (khối 32): trả về `(i8 đã đệm 0 cho khối cuối, scale từng khối)`.
pub fn quantize_q8(data: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let nb = blocks_for(data.len());
    let mut scales = vec![0.0f32; nb];
    let mut q = vec![0i8; nb * BLOCK];
    for b in 0..nb {
        let start = b * BLOCK;
        let end = (start + BLOCK).min(data.len());
        let scale = block_scale(data, start, end, 127.0);
        scales[b] = scale;
        for i in start..end {
            q[b * BLOCK + (i - start)] = (data[i] / scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

/// Giải lượng tử Q8 → `f32` (chỉ lấy `len` giá trị đầu).
pub fn dequantize_q8(q: &[i8], scales: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    for i in 0..len {
        let b = i / BLOCK;
        out[i] = q[b * BLOCK + (i % BLOCK)] as f32 * scales[b];
    }
    out
}

/// Lượng tử hoá một dãy `f32` sang Q4 (khối 32, nibble lưu `q + 8` ∈ 0..15).
pub fn quantize_q4(data: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let nb = blocks_for(data.len());
    let mut scales = vec![0.0f32; nb];
    let mut q = vec![0u8; nb * (BLOCK / 2)];
    for b in 0..nb {
        let start = b * BLOCK;
        let end = (start + BLOCK).min(data.len());
        let scale = block_scale(data, start, end, 7.0);
        scales[b] = scale;
        for i in start..end {
            let idx = i - start;
            let v = ((data[i] / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8; // 0..15
            let byte = b * (BLOCK / 2) + idx / 2;
            if idx % 2 == 0 {
                q[byte] |= v;
            } else {
                q[byte] |= v << 4;
            }
        }
    }
    (q, scales)
}

/// Giải lượng tử Q4 → `f32` (chỉ lấy `len` giá trị đầu).
pub fn dequantize_q4(q: &[u8], scales: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    for i in 0..len {
        let b = i / BLOCK;
        let idx = i % BLOCK;
        let byte = q[b * (BLOCK / 2) + idx / 2];
        let nib = if idx % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        out[i] = (nib as f32 - 8.0) * scales[b];
    }
    out
}

/// Lượng tử hoá một khối hàng liên tiếp `w [rows, cols]` → `(dữ liệu nén, scale từng khối)`.
fn quantize_rows(cols: usize, bpr: usize, w: &[f32], kind: QuantKind) -> (QData, Vec<f32>) {
    let rows = if cols == 0 { 0 } else { w.len() / cols };
    let mut scales = Vec::with_capacity(rows * bpr);
    match kind {
        QuantKind::Q8 => {
            let mut q = Vec::with_capacity(rows * bpr * BLOCK);
            for r in 0..rows {
                let (qr, sr) = quantize_q8(&w[r * cols..(r + 1) * cols]);
                q.extend_from_slice(&qr);
                scales.extend_from_slice(&sr);
            }
            (QData::Q8(q), scales)
        }
        QuantKind::Q4 => {
            let mut q = Vec::with_capacity(rows * bpr * (BLOCK / 2));
            for r in 0..rows {
                let (qr, sr) = quantize_q4(&w[r * cols..(r + 1) * cols]);
                q.extend_from_slice(&qr);
                scales.extend_from_slice(&sr);
            }
            (QData::Q4(q), scales)
        }
    }
}

impl QuantMatrix {
    /// Lượng tử hoá ma trận trọng số `w` shape `[rows, cols]` (hàng ưu tiên, mỗi hàng liên tiếp).
    /// Ma trận lớn được chia hàng cho nhiều luồng (`std::thread::scope`) cho nhanh.
    pub fn from_rows(rows: usize, cols: usize, w: &[f32], kind: QuantKind) -> QuantMatrix {
        assert_eq!(w.len(), rows * cols, "QuantMatrix: dữ liệu {} không khớp {}×{}", w.len(), rows, cols);
        let bpr = blocks_for(cols);
        let work = rows.saturating_mul(cols);
        let avail = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
        let threads = if work >= 200_000 { avail.min(4).min(rows.max(1)) } else { 1 };
        if threads <= 1 {
            let (data, scales) = quantize_rows(cols, bpr, w, kind);
            return QuantMatrix { rows, cols, kind, blocks_per_row: bpr, scales, data };
        }
        let chunk = (rows + threads - 1) / threads;
        let mut parts: Vec<(QData, Vec<f32>)> = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for w_chunk in w.chunks(chunk * cols) {
                let kind = kind;
                handles.push(s.spawn(move || quantize_rows(cols, bpr, w_chunk, kind)));
            }
            for h in handles {
                parts.push(h.join().expect("luồng lượng tử hoá lỗi"));
            }
        });
        let mut scales = Vec::with_capacity(rows * bpr);
        match kind {
            QuantKind::Q8 => {
                let mut q = Vec::with_capacity(rows * bpr * BLOCK);
                for (d, sc) in parts {
                    if let QData::Q8(v) = d {
                        q.extend_from_slice(&v);
                    }
                    scales.extend_from_slice(&sc);
                }
                QuantMatrix { rows, cols, kind, blocks_per_row: bpr, scales, data: QData::Q8(q) }
            }
            QuantKind::Q4 => {
                let mut q = Vec::with_capacity(rows * bpr * (BLOCK / 2));
                for (d, sc) in parts {
                    if let QData::Q4(v) = d {
                        q.extend_from_slice(&v);
                    }
                    scales.extend_from_slice(&sc);
                }
                QuantMatrix { rows, cols, kind, blocks_per_row: bpr, scales, data: QData::Q4(q) }
            }
        }
    }

    /// Lượng tử hoá trực tiếp từ trọng số tuyến tính `w` shape `[in, out]` (như `bamboo-gpt` lưu):
    /// tự chuyển vị thành `[out, in]` rồi lượng tử hoá.
    pub fn from_linear(w: &[f32], in_dim: usize, out_dim: usize, kind: QuantKind) -> QuantMatrix {
        assert_eq!(w.len(), in_dim * out_dim, "from_linear: dữ liệu {} không khớp {}×{}", w.len(), in_dim, out_dim);
        let mut t = vec![0.0f32; out_dim * in_dim];
        for i in 0..in_dim {
            for j in 0..out_dim {
                t[j * in_dim + i] = w[i * out_dim + j];
            }
        }
        QuantMatrix::from_rows(out_dim, in_dim, &t, kind)
    }

    pub fn bytes(&self) -> usize {
        let qbytes = match &self.data {
            QData::Q8(q) => q.len(),
            QData::Q4(q) => q.len(),
        };
        qbytes + self.scales.len() * 4
    }

    /// Giải lượng tử cả hàng `row` → `f32` (dài `cols`).
    pub fn dequant_row(&self, row: usize) -> Vec<f32> {
        let bpr = self.blocks_per_row;
        let sc = &self.scales[row * bpr..(row + 1) * bpr];
        match &self.data {
            QData::Q8(q) => dequantize_q8(&q[row * bpr * BLOCK..(row + 1) * bpr * BLOCK], sc, self.cols),
            QData::Q4(q) => dequantize_q4(&q[row * bpr * (BLOCK / 2)..(row + 1) * bpr * (BLOCK / 2)], sc, self.cols),
        }
    }

    /// Nhân `x [t, cols] × Wᵀ [cols, rows] → [t, rows]` trực tiếp trên trọng số đã lượng tử hoá.
    /// - `t == 1` (decode): tự chia hàng cho các luồng (`std::thread::scope`) khi ma trận đủ lớn.
    /// - `t > 1` (prefill): chạy từng token qua cùng kernel.
    pub fn matmul(&self, x: &[f32], t: usize) -> Vec<f32> {
        assert_eq!(x.len(), t * self.cols, "QuantMatrix::matmul: x có {} phần tử, cần {}", x.len(), t * self.cols);
        if t == 0 || self.rows == 0 || self.cols == 0 {
            return vec![0.0f32; t * self.rows];
        }
        if t == 1 {
            let work = self.rows as u64 * self.cols as u64;
            let avail = std::thread::available_parallelism().map(|z| z.get()).unwrap_or(1);
            let threads = if work >= 1_500_000 { avail.min(4).min(self.rows) } else { 1 };
            if threads <= 1 {
                return self.dot_rows(&x[..self.cols], 0, self.rows);
            }
            let chunk = (self.rows + threads - 1) / threads;
            let mut out = vec![0.0f32; self.rows];
            std::thread::scope(|scope| {
                for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                    let r0 = ci * chunk;
                    let r1 = r0 + out_chunk.len();
                    let xr = &x[..self.cols];
                    scope.spawn(move || {
                        let part = self.dot_rows(xr, r0, r1);
                        out_chunk.copy_from_slice(&part);
                    });
                }
            });
            return out;
        }
        let work = t as u64 * self.rows as u64 * self.cols as u64;
        let avail = std::thread::available_parallelism().map(|z| z.get()).unwrap_or(1);
        let threads = if work >= 1_500_000 && t >= 2 { avail.min(4).min(t) } else { 1 };
        let mut out = vec![0.0f32; t * self.rows];
        if threads <= 1 {
            for ti in 0..t {
                let part = self.dot_rows(&x[ti * self.cols..(ti + 1) * self.cols], 0, self.rows);
                out[ti * self.rows..(ti + 1) * self.rows].copy_from_slice(&part);
            }
            return out;
        }
        let chunk_t = (t + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (ci, out_chunk) in out.chunks_mut(chunk_t * self.rows).enumerate() {
                let t0 = ci * chunk_t;
                let nt = out_chunk.len() / self.rows;
                let x_slice = &x[t0 * self.cols..(t0 + nt) * self.cols];
                scope.spawn(move || {
                    for ti in 0..nt {
                        let part = self.dot_rows(&x_slice[ti * self.cols..(ti + 1) * self.cols], 0, self.rows);
                        out_chunk[ti * self.rows..(ti + 1) * self.rows].copy_from_slice(&part);
                    }
                });
            }
        });
        out
    }

    /// Tính `x [cols] × Wᵀ` cho các hàng `r0..r1` → vec độ dài `r1 - r0` (AVX2+FMA nếu có).
    fn dot_rows(&self, x: &[f32], r0: usize, r1: usize) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { self.dot_rows_avx2(x, r0, r1) };
            }
        }
        self.dot_rows_scalar(x, r0, r1)
    }

    fn dot_rows_scalar(&self, x: &[f32], r0: usize, r1: usize) -> Vec<f32> {
        let cols = self.cols;
        let bpr = self.blocks_per_row;
        let mut out = vec![0.0f32; r1 - r0];
        for j in r0..r1 {
            let sc = &self.scales[j * bpr..(j + 1) * bpr];
            let mut acc = 0.0f32;
            match &self.data {
                QData::Q8(q) => {
                    let qrow = &q[j * bpr * BLOCK..(j + 1) * bpr * BLOCK];
                    for b in 0..bpr {
                        let start = b * BLOCK;
                        let end = (start + BLOCK).min(cols);
                        let qb = &qrow[b * BLOCK..b * BLOCK + BLOCK];
                        let mut dot = 0.0f32;
                        for i in start..end {
                            dot += x[i] * qb[i - start] as f32;
                        }
                        acc += dot * sc[b];
                    }
                }
                QData::Q4(q) => {
                    let qrow = &q[j * bpr * (BLOCK / 2)..(j + 1) * bpr * (BLOCK / 2)];
                    for b in 0..bpr {
                        let start = b * BLOCK;
                        let end = (start + BLOCK).min(cols);
                        let qb = &qrow[b * (BLOCK / 2)..(b + 1) * (BLOCK / 2)];
                        let mut dot = 0.0f32;
                        for i in start..end {
                            let idx = i - start;
                            let byte = qb[idx / 2];
                            let nib = if idx % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                            dot += x[i] * (nib as f32 - 8.0);
                        }
                        acc += dot * sc[b];
                    }
                }
            }
            out[j - r0] = acc;
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_rows_avx2(&self, x: &[f32], r0: usize, r1: usize) -> Vec<f32> {
        use std::arch::x86_64::*;
        let cols = self.cols;
        let bpr = self.blocks_per_row;
        let full_blocks = cols / BLOCK;
        let has_tail = cols % BLOCK != 0;
        let mut out = vec![0.0f32; r1 - r0];
        #[inline(always)]
        unsafe fn hsum(v: __m256) -> f32 {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s128);
            let sums = _mm_add_ps(s128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let s1 = _mm_add_ss(sums, shuf2);
            _mm_cvtss_f32(s1)
        }
        let xr = x.as_ptr();
        match &self.data {
            QData::Q8(q) => {
                let qptr = q.as_ptr();
                for j in r0..r1 {
                    let sc = &self.scales[j * bpr..(j + 1) * bpr];
                    let qrow = qptr.add(j * bpr * BLOCK);
                    let mut sum = _mm256_setzero_ps();
                    for b in 0..full_blocks {
                        let qp = qrow.add(b * BLOCK);
                        let xp = xr.add(b * BLOCK);
                        let sv = _mm256_set1_ps(sc[b]);
                        for g in 0..4 {
                            let q8 = _mm_loadl_epi64(qp.add(g * 8) as *const __m128i);
                            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                            let qf = _mm256_mul_ps(qf, sv);
                            let xv = _mm256_loadu_ps(xp.add(g * 8));
                            sum = _mm256_fmadd_ps(xv, qf, sum);
                        }
                    }
                    let mut acc = hsum(sum);
                    if has_tail {
                        let b = full_blocks;
                        let start = b * BLOCK;
                        let mut dot = 0.0f32;
                        for i in start..cols {
                            dot += *xr.add(i) * *qrow.add(b * BLOCK + (i - start)) as f32;
                        }
                        acc += dot * sc[b];
                    }
                    out[j - r0] = acc;
                }
            }
            QData::Q4(q) => {
                let qptr = q.as_ptr();
                let mask0f = _mm_set1_epi8(0x0f);
                let eight = _mm_set1_epi8(8);
                for j in r0..r1 {
                    let sc = &self.scales[j * bpr..(j + 1) * bpr];
                    let qrow = qptr.add(j * bpr * (BLOCK / 2));
                    let mut sum = _mm256_setzero_ps();
                    for b in 0..full_blocks {
                        let qp = qrow.add(b * (BLOCK / 2));
                        let xp = xr.add(b * BLOCK);
                        let raw = _mm_loadu_si128(qp as *const __m128i);
                        let lo = _mm_and_si128(raw, mask0f);
                        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                        let lo = _mm_sub_epi8(lo, eight);
                        let hi = _mm_sub_epi8(hi, eight);
                        let v0 = _mm_unpacklo_epi8(lo, hi);
                        let v1 = _mm_unpackhi_epi8(lo, hi);
                        let sv = _mm256_set1_ps(sc[b]);
                        let parts = [v0, _mm_srli_si128(v0, 8), v1, _mm_srli_si128(v1, 8)];
                        for (g, part) in parts.iter().enumerate() {
                            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(*part));
                            let qf = _mm256_mul_ps(qf, sv);
                            let xv = _mm256_loadu_ps(xp.add(g * 8));
                            sum = _mm256_fmadd_ps(xv, qf, sum);
                        }
                    }
                    let mut acc = hsum(sum);
                    if has_tail {
                        let b = full_blocks;
                        let start = b * BLOCK;
                        let qb = qrow.add(b * (BLOCK / 2));
                        let mut dot = 0.0f32;
                        for i in start..cols {
                            let idx = i - start;
                            let byte = *qb.add(idx / 2);
                            let nib = if idx % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                            dot += *xr.add(i) * (nib as f32 - 8.0);
                        }
                        acc += dot * sc[b];
                    }
                    out[j - r0] = acc;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut x = self.0;
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn q8_q4_sai_so_trong_nguong_va_tiet_kiem_bo_nho() {
        let mut rng = Lcg(1);
        let data: Vec<f32> = (0..100).map(|_| rng.f32() * 2.0).collect(); // 100 không chia hết 32
        let (q8, s8) = quantize_q8(&data);
        let d8 = dequantize_q8(&q8, &s8, data.len());
        let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (a, b) in data.iter().zip(d8.iter()) {
            assert!((a - b).abs() <= max_abs / 127.0 * 0.51 + 1e-6, "Q8 lệch quá: {} vs {}", a, b);
        }
        let (q4, s4) = quantize_q4(&data);
        let d4 = dequantize_q4(&q4, &s4, data.len());
        for (a, b) in data.iter().zip(d4.iter()) {
            assert!((a - b).abs() <= max_abs / 7.0 * 0.51 + 1e-6, "Q4 lệch quá: {} vs {}", a, b);
        }
        // Kích thước: Q8 ~ 1.125 B/tham số, Q4 ~ 0.625 B/tham số (không tính đệm khối cuối)
        let nb = blocks_for(data.len());
        let bytes_q8 = nb * (32 + 4);
        let bytes_q4 = nb * (16 + 4);
        assert!(bytes_q8 * 2 <= data.len() * 4, "Q8 phải nhỏ hơn ít nhất 2× so với f32 (kể cả đệm khối cuối)");
        assert!(bytes_q4 * 4 <= data.len() * 4, "Q4 phải nhỏ hơn ít nhất 4× so với f32 (kể cả đệm khối cuối)");
    }

    #[test]
    fn quant_matrix_khop_f32_va_nho_hon_nhieu() {
        let mut rng = Lcg(7);
        let (rows, cols, t) = (40usize, 48usize, 3usize); // cols 48 → 2 khối, khối cuối 16 phần tử
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.f32()).collect();
        let x: Vec<f32> = (0..t * cols).map(|_| rng.f32()).collect();
        // tham chiếu f32
        let mut yref = vec![0.0f32; t * rows];
        for ti in 0..t {
            for j in 0..rows {
                let mut s = 0.0f32;
                for i in 0..cols {
                    s += x[ti * cols + i] * w[j * cols + i];
                }
                yref[ti * rows + j] = s;
            }
        }
        let qm8 = QuantMatrix::from_rows(rows, cols, &w, QuantKind::Q8);
        let y8 = qm8.matmul(&x, t);
        let err8 = yref.iter().zip(y8.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mag = yref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
        assert!(err8 / mag < 0.01, "Q8 matmul lệch tương đối {}", err8 / mag);
        assert!(qm8.bytes() * 2 < rows * cols * 4, "Q8 phải nhỏ hơn 2× f32 (kể cả đệm khối)");

        let qm4 = QuantMatrix::from_rows(rows, cols, &w, QuantKind::Q4);
        let y4 = qm4.matmul(&x, t);
        let err4 = yref.iter().zip(y4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err4 / mag < 0.12, "Q4 matmul lệch tương đối {}", err4 / mag);
        assert!(qm4.bytes() * 4 < rows * cols * 4, "Q4 phải nhỏ hơn 4× f32 (kể cả đệm khối)");

        // dequant_row khớp với matmul bằng vector đơn vị
        let row0 = qm8.dequant_row(0);
        for i in 0..cols {
            let mut e = vec![0.0f32; cols];
            e[i] = 1.0;
            let y = qm8.matmul(&e, 1);
            assert!((y[0] - row0[i]).abs() < 1e-5, "dequant_row lệch tại {}", i);
        }
        // from_linear = chuyển vị rồi lượng tử hoá
        let lin: Vec<f32> = (0..cols * rows).map(|i| (i as f32 * 0.013).sin()).collect(); // [in=cols, out=rows]
        let qml = QuantMatrix::from_linear(&lin, cols, rows, QuantKind::Q8);
        assert_eq!((qml.rows, qml.cols), (rows, cols));
        let e0: Vec<f32> = (0..cols).map(|i| if i == 3 { 1.0 } else { 0.0 }).collect();
        let y = qml.matmul(&e0, 1);
        for j in 0..rows {
            let expect = lin[3 * rows + j];
            assert!((y[j] - expect).abs() < 0.02 * (1.0 + expect.abs()), "from_linear sai tại {}: {} vs {}", j, y[j], expect);
        }
    }
}
