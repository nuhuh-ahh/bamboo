//! GEMM thuần Rust cho `f32` (hàng ưu tiên): kernel AVX2+FMA trên x86_64, fallback vô hướng,
//! và chia hàng cho nhiều luồng bằng `std::thread::scope` (chỉ `std`).

/// Tính `C = A × B` với `A: [m, k]`, `B: [k, n]`, `C: [m, n]` (tất cả hàng ưu tiên, `f32`).
/// Tự chọn AVX2+FMA nếu CPU hỗ trợ, tự chia luồng khi đủ lớn.
pub fn matmul_into(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(a.len(), m * k, "matmul: a phải có {} phần tử", m * k);
    assert_eq!(b.len(), k * n, "matmul: b phải có {} phần tử", k * n);
    assert_eq!(c.len(), m * n, "matmul: c phải có {} phần tử", m * n);
    c.fill(0.0);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let work = m as u64 * n as u64 * k as u64;
    let avail = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
    let threads = if work >= 8_000_000 && m >= 2 { avail.min(4).min(m) } else { 1 };
    if threads <= 1 {
        gemm_block(m, n, k, a, b, c);
        return;
    }
    let chunk_rows = (m + threads - 1) / threads;
    std::thread::scope(|scope| {
        for (ti, c_chunk) in c.chunks_mut(chunk_rows * n).enumerate() {
            let i0 = ti * chunk_rows;
            let rows = c_chunk.len() / n;
            let a_chunk = &a[i0 * k..(i0 + rows) * k];
            scope.spawn(move || gemm_block(rows, n, k, a_chunk, b, c_chunk));
        }
    });
}

#[inline]
fn gemm_block(rows: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { gemm_block_avx2(rows, n, k, a, b, c) };
            return;
        }
    }
    gemm_block_scalar(rows, n, k, a, b, c);
}

/// Bản vô hướng (cũng là fallback cho CPU không có AVX2).
fn gemm_block_scalar(rows: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..rows {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut c[i * n..(i + 1) * n];
        for kk in 0..k {
            let av = arow[kk];
            if av == 0.0 {
                continue;
            }
            let brow = &b[kk * n..(kk + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
}

/// Kernel AVX2+FMA: khối 4 hàng × 16 cột (8 thanh ghi tích luỹ) để tái dùng B 4 lần và A 16 lần.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_block_avx2(rows: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    const NB: usize = 256; // khối cột: B[k, jc..jc+NB] vừa L2
    const KB: usize = 128; // khối k
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();

    let mut jc = 0;
    while jc < n {
        let jend = (jc + NB).min(n);
        let mut kc = 0;
        while kc < k {
            let kend = (kc + KB).min(k);
            let mut i = 0;
            // ---- 4 hàng × 16 cột ----
            while i + 4 <= rows {
                let mut jt = jc;
                while jt + 16 <= jend {
                    let p0 = cp.add(i * n + jt);
                    let p1 = cp.add((i + 1) * n + jt);
                    let p2 = cp.add((i + 2) * n + jt);
                    let p3 = cp.add((i + 3) * n + jt);
                    let mut c00 = _mm256_loadu_ps(p0);
                    let mut c01 = _mm256_loadu_ps(p0.add(8));
                    let mut c10 = _mm256_loadu_ps(p1);
                    let mut c11 = _mm256_loadu_ps(p1.add(8));
                    let mut c20 = _mm256_loadu_ps(p2);
                    let mut c21 = _mm256_loadu_ps(p2.add(8));
                    let mut c30 = _mm256_loadu_ps(p3);
                    let mut c31 = _mm256_loadu_ps(p3.add(8));
                    let a0 = ap.add(i * k);
                    let a1 = ap.add((i + 1) * k);
                    let a2 = ap.add((i + 2) * k);
                    let a3 = ap.add((i + 3) * k);
                    let mut kk = kc;
                    while kk < kend {
                        let bq = bp.add(kk * n + jt);
                        let b0 = _mm256_loadu_ps(bq);
                        let b1 = _mm256_loadu_ps(bq.add(8));
                        let v0 = _mm256_set1_ps(*a0.add(kk));
                        c00 = _mm256_fmadd_ps(v0, b0, c00);
                        c01 = _mm256_fmadd_ps(v0, b1, c01);
                        let v1 = _mm256_set1_ps(*a1.add(kk));
                        c10 = _mm256_fmadd_ps(v1, b0, c10);
                        c11 = _mm256_fmadd_ps(v1, b1, c11);
                        let v2 = _mm256_set1_ps(*a2.add(kk));
                        c20 = _mm256_fmadd_ps(v2, b0, c20);
                        c21 = _mm256_fmadd_ps(v2, b1, c21);
                        let v3 = _mm256_set1_ps(*a3.add(kk));
                        c30 = _mm256_fmadd_ps(v3, b0, c30);
                        c31 = _mm256_fmadd_ps(v3, b1, c31);
                        kk += 1;
                    }
                    _mm256_storeu_ps(p0, c00);
                    _mm256_storeu_ps(p0.add(8), c01);
                    _mm256_storeu_ps(p1, c10);
                    _mm256_storeu_ps(p1.add(8), c11);
                    _mm256_storeu_ps(p2, c20);
                    _mm256_storeu_ps(p2.add(8), c21);
                    _mm256_storeu_ps(p3, c30);
                    _mm256_storeu_ps(p3.add(8), c31);
                    jt += 16;
                }
                // đuôi cột (dưới 16 cột) cho 4 hàng
                while jt < jend {
                    let mut s0 = *cp.add(i * n + jt);
                    let mut s1 = *cp.add((i + 1) * n + jt);
                    let mut s2 = *cp.add((i + 2) * n + jt);
                    let mut s3 = *cp.add((i + 3) * n + jt);
                    let mut kk = kc;
                    while kk < kend {
                        let bv = *bp.add(kk * n + jt);
                        s0 += *ap.add(i * k + kk) * bv;
                        s1 += *ap.add((i + 1) * k + kk) * bv;
                        s2 += *ap.add((i + 2) * k + kk) * bv;
                        s3 += *ap.add((i + 3) * k + kk) * bv;
                        kk += 1;
                    }
                    *cp.add(i * n + jt) = s0;
                    *cp.add((i + 1) * n + jt) = s1;
                    *cp.add((i + 2) * n + jt) = s2;
                    *cp.add((i + 3) * n + jt) = s3;
                    jt += 1;
                }
                i += 4;
            }
            // ---- hàng lẻ: 1 hàng × 16 cột ----
            while i < rows {
                let mut jt = jc;
                while jt + 16 <= jend {
                    let p0 = cp.add(i * n + jt);
                    let mut c0 = _mm256_loadu_ps(p0);
                    let mut c1 = _mm256_loadu_ps(p0.add(8));
                    let a0 = ap.add(i * k);
                    let mut kk = kc;
                    while kk < kend {
                        let bq = bp.add(kk * n + jt);
                        let v = _mm256_set1_ps(*a0.add(kk));
                        c0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bq), c0);
                        c1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bq.add(8)), c1);
                        kk += 1;
                    }
                    _mm256_storeu_ps(p0, c0);
                    _mm256_storeu_ps(p0.add(8), c1);
                    jt += 16;
                }
                while jt < jend {
                    let mut s = *cp.add(i * n + jt);
                    let mut kk = kc;
                    while kk < kend {
                        s += *ap.add(i * k + kk) * *bp.add(kk * n + jt);
                        kk += 1;
                    }
                    *cp.add(i * n + jt) = s;
                    jt += 1;
                }
                i += 1;
            }
            kc += KB;
        }
        jc += NB;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        }
    }

    fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for t in 0..k {
                    s += a[i * k + t] * b[t * n + j];
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    #[test]
    fn khop_voi_naive_o_nhieu_kich_thuoc() {
        let shapes = [
            (1, 1, 1),
            (1, 17, 3),
            (3, 5, 7),
            (4, 16, 8),
            (5, 33, 7),
            (17, 31, 9),
            (64, 128, 32),
            (130, 257, 129),
            (3, 300, 5),
            (7, 15, 300),
        ];
        let mut rng = Lcg(12345);
        for &(m, n, k) in &shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.next()).collect();
            let expect = naive(m, n, k, &a, &b);
            let mut c = vec![0.0f32; m * n];
            matmul_into(m, n, k, &a, &b, &mut c);
            for (idx, (&e, &got)) in expect.iter().zip(c.iter()).enumerate() {
                let tol = 1e-3 * (1.0 + e.abs());
                assert!((e - got).abs() <= tol, "sai tại {} shape=({},{},{}): expect {} got {}", idx, m, n, k, e, got);
            }
        }
    }

    #[test]
    fn avx2_khop_scalar_truc_tiep() {
        let (m, n, k) = (37, 101, 53);
        let mut rng = Lcg(777);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next()).collect();
        let mut cs = vec![0.0f32; m * n];
        gemm_block_scalar(m, n, k, &a, &b, &mut cs);
        let mut cv = vec![0.0f32; m * n];
        gemm_block(m, n, k, &a, &b, &mut cv);
        let max_diff = cs.iter().zip(cv.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "AVX2 lệch scalar quá nhiều: {}", max_diff);
    }
}
