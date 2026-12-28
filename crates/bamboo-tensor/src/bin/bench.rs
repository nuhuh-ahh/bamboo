//! Bench GEMM: in thời gian và GFLOPS cho vài kích thước ma trận kiểu transformer.

use std::time::Instant;

use bamboo_tensor::gemm;

fn main() {
    println!("GEMM f32 thuần Rust (tự chọn AVX2+FMA + đa luồng khi đủ lớn)");
    for &(m, n, k) in &[(256usize, 256usize, 256usize), (512, 512, 512), (1024, 1024, 1024)] {
        let a = vec![0.01f32; m * k];
        let b = vec![0.01f32; k * n];
        let mut c = vec![0.0f32; m * n];
        gemm::matmul_into(m, n, k, &a, &b, &mut c); // khởi động
        let reps = if m >= 1024 { 3 } else if m >= 512 { 5 } else { 20 };
        let t0 = Instant::now();
        for _ in 0..reps {
            gemm::matmul_into(m, n, k, &a, &b, &mut c);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        let gflops = 2.0 * (m * n * k) as f64 / dt / 1e9;
        println!("{:5}x{:5}x{:5} : {:9.2} ms  →  {:7.2} GFLOPS", m, n, k, dt * 1000.0, gflops);
    }
}
