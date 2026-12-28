//! Kiểm tra giá trị forward của các phép toán + 2 bài học nhỏ end-to-end (hồi quy tuyến tính, MLP XOR)
//! để chắc chắn autograd + AdamW + broadcasting phối hợp đúng.

use bamboo_tensor::{AdamW, Tape};

#[test]
fn matmul_softmax_gia_tri_dung() {
    let mut t = Tape::new();
    let a = t.leaf(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = t.leaf(&[3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let c = t.matmul(a, b);
    assert_eq!(t.shape(c), &[2, 2]);
    // [1,2,3]·[[1,0],[0,1],[1,1]] = [4, 5]; [4,5,6] → [10, 11]
    assert_eq!(t.data(c), &[4.0, 5.0, 10.0, 11.0]);

    let p = t.softmax_last(c);
    for r in 0..2 {
        let s: f32 = t.data(p)[r * 2..r * 2 + 2].iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "tổng softmax mỗi hàng phải = 1, được {}", s);
    }
    // hàng [4,5] → e^4/(e^4+e^5), e^5/(...) — kiểm tra tỉ lệ
    let p0 = t.data(p)[0];
    let p1 = t.data(p)[1];
    assert!((p0 / p1 - (-1.0f32).exp()).abs() < 1e-5);

    // batch broadcast: [2,2,3] × [1,3,2] → [2,2,2]
    let ab = t.leaf(&[2, 2, 3], vec![1.0; 12]);
    let bb = t.leaf(&[1, 3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let cb = t.matmul(ab, bb);
    assert_eq!(t.shape(cb), &[2, 2, 2]);
    assert_eq!(t.data(cb), &[9.0, 12.0, 9.0, 12.0, 9.0, 12.0, 9.0, 12.0]);
}

#[test]
fn cross_entropy_gia_tri_dung() {
    let mut t = Tape::new();
    // logits hàng 0: [ln 3, ln 1, ln 1] → softmax = [0.6, 0.2, 0.2]; target 0 → -ln 0.6
    let logits = t.leaf(&[2, 3], vec![3.0f32.ln(), 0.0, 0.0, 0.0, 0.0, 0.0]);
    let loss = t.cross_entropy(logits, &[0, 1]);
    // hàng 1: [0,0,0] → target 1 → ln 3
    let expect = (-(0.6f32.ln()) + 3.0f32.ln()) / 2.0;
    assert!((t.scalar_value(loss) - expect).abs() < 1e-5, "loss={} expect={}", t.scalar_value(loss), expect);
}

#[test]
fn rmsnorm_layernorm_embedding_transpose_sum_axis_gia_tri_dung() {
    let mut t = Tape::new();
    // RMSNorm: x=[3,4] (1 hàng), w=[1,1]
    let x = t.leaf(&[1, 2], vec![3.0, 4.0]);
    let w = t.leaf(&[2], vec![1.0, 1.0]);
    let y = t.rmsnorm(x, w, 1e-6);
    // ms = (9+16)/2 = 12.5 → inv = 1/sqrt(12.5)
    let inv = 1.0 / 12.5f32.sqrt();
    assert!((t.data(y)[0] - 3.0 * inv).abs() < 1e-5);
    assert!((t.data(y)[1] - 4.0 * inv).abs() < 1e-5);

    // LayerNorm: x=[1,2,3,4] → mean 2.5, var 1.25
    let xl = t.leaf(&[1, 4], vec![1.0, 2.0, 3.0, 4.0]);
    let wl = t.leaf(&[4], vec![1.0; 4]);
    let bl = t.leaf(&[4], vec![0.5; 4]);
    let yl = t.layernorm(xl, wl, bl, 1e-6);
    let inv = 1.0 / 1.25f32.sqrt();
    for (i, &v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        let expect = (v - 2.5) * inv + 0.5;
        assert!((t.data(yl)[i] - expect).abs() < 1e-5);
    }

    // Embedding + transpose + reshape + sum_axis
    let weight = t.leaf(&[4, 2], vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    let e = t.embedding(weight, &[3, 1]);
    assert_eq!(t.shape(e), &[2, 2]);
    assert_eq!(t.data(e), &[30.0, 31.0, 10.0, 11.0]);
    let tr = t.transpose(e);
    assert_eq!(t.shape(tr), &[2, 2]);
    assert_eq!(t.data(tr), &[30.0, 10.0, 31.0, 11.0]);
    let rs = t.reshape(tr, &[4]);
    assert_eq!(t.data(rs), &[30.0, 10.0, 31.0, 11.0]);
    let m = t.leaf(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let s1 = t.sum_axis(m, 1, false);
    assert_eq!(t.shape(s1), &[2]);
    assert_eq!(t.data(s1), &[6.0, 15.0]);
    let s0 = t.sum_axis(m, 0, true);
    assert_eq!(t.shape(s0), &[1, 3]);
    assert_eq!(t.data(s0), &[5.0, 7.0, 9.0]);
}

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Lcg {
        Lcg(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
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
fn adamw_hoc_hoi_quy_tuyen_tinh() {
    // Học y = 2·x1 − 3·x2 + 1 từ 64 mẫu bằng AdamW.
    let mut rng = Lcg::new(42);
    let n = 64usize;
    let xd: Vec<f32> = (0..n * 2).map(|_| rng.f32() * 2.0).collect();
    let yd: Vec<f32> = (0..n).map(|i| 2.0 * xd[i * 2] - 3.0 * xd[i * 2 + 1] + 1.0).collect();

    let mut tape = Tape::new();
    let x = tape.leaf(&[n, 2], xd);
    let y = tape.leaf(&[n, 1], yd);
    let w = tape.param(&[2, 1], vec![0.1, -0.2]);
    let b = tape.param(&[1], vec![0.0]);
    let mut opt = AdamW::new(&tape, vec![w, b], 0.05);
    opt.weight_decay = 0.0; // bài toán khớp đúng tuyến tính: tắt weight decay để loss về 0

    let base = tape.mark();
    let mut last_loss = f32::NAN;
    for _ in 0..600 {
        opt.zero_grad(&mut tape);
        let pred = tape.matmul(x, w);
        let pred = tape.add(pred, b);
        let diff = tape.sub(pred, y);
        let sq = tape.mul(diff, diff);
        let loss = tape.mean_all(sq);
        last_loss = tape.scalar_value(loss);
        tape.backward(loss);
        opt.step(&mut tape);
        tape.rewind(base);
    }
    assert!(last_loss < 1e-4, "loss cuối quá lớn: {}", last_loss);
    let wv = tape.data(w);
    let bv = tape.data(b);
    assert!((wv[0] - 2.0).abs() < 0.02, "w0={}", wv[0]);
    assert!((wv[1] + 3.0).abs() < 0.02, "w1={}", wv[1]);
    assert!((bv[0] - 1.0).abs() < 0.02, "b={}", bv[0]);
}

#[test]
fn mlp_nho_hoc_xor() {
    // MLP 2 → 8 (tanh) → 1 học XOR: kiểm tra autograd + broadcasting + phi tuyến + AdamW.
    let mut rng = Lcg::new(7);
    let xd = vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let yd = vec![0.0f32, 1.0, 1.0, 0.0];
    let mut tape = Tape::new();
    let x = tape.leaf(&[4, 2], xd);
    let y = tape.leaf(&[4, 1], yd);
    let w1d: Vec<f32> = (0..2 * 8).map(|_| rng.f32() * 1.5).collect();
    let w2d: Vec<f32> = (0..8 * 1).map(|_| rng.f32() * 1.5).collect();
    let w1 = tape.param(&[2, 8], w1d);
    let b1 = tape.param(&[8], vec![0.0; 8]);
    let w2 = tape.param(&[8, 1], w2d);
    let b2 = tape.param(&[1], vec![0.0]);
    let mut opt = AdamW::new(&tape, vec![w1, b1, w2, b2], 0.03);

    let base = tape.mark();
    let mut last_loss = f32::NAN;
    for _ in 0..3000 {
        opt.zero_grad(&mut tape);
        let xw1 = tape.matmul(x, w1);
        let z1 = tape.add(xw1, b1);
        let h = tape.tanh(z1); // [4,8]
        let hw2 = tape.matmul(h, w2);
        let out = tape.add(hw2, b2); // [4,1]
        let diff = tape.sub(out, y);
        let sq = tape.mul(diff, diff);
        let loss = tape.mean_all(sq);
        last_loss = tape.scalar_value(loss);
        tape.backward(loss);
        opt.step(&mut tape);
        tape.rewind(base);
    }
    assert!(last_loss < 0.01, "MLP chưa học được XOR, loss = {}", last_loss);
}
