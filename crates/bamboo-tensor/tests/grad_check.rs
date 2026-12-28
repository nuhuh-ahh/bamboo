//! Kiểm tra gradient (giải tích vs sai phân hữu hạn) cho toàn bộ phép toán của `bamboo-tensor`.

use bamboo_tensor::{grad_check, Tape};

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Lcg {
        Lcg(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32() * scale).collect()
    }
}

const EPS: f32 = 1e-3;
const TOL: f32 = 2e-2;

fn check<F>(inputs: &[(&[usize], Vec<f32>)], build: F, name: &str)
where
    F: Fn(&mut Tape, &[usize]) -> usize,
{
    if let Err(e) = grad_check(inputs, build, EPS, TOL) {
        panic!("{}: {}", name, e);
    }
}

#[test]
fn grad_phan_tu_va_broadcast() {
    let mut rng = Lcg::new(1);
    let a = rng.vec(6, 0.8);
    let b = rng.vec(3, 0.8);
    let c = rng.vec(2, 0.8);
    check(
        &[(&[2, 3], a), (&[3], b), (&[2, 1], c)],
        |t, h| {
            let (a, b, c) = (h[0], h[1], h[2]);
            let ab = t.mul(a, b);
            let s = t.sigmoid(ab);
            let ac = t.add(a, c);
            let th = t.tanh(ac);
            let g = t.gelu(a);
            let si = t.silu(b);
            let sub = t.sub(a, b);
            let r = t.relu(sub);
            let aa = t.mul(a, a);
            let half = t.scalar(0.5);
            let aa05 = t.add(aa, half);
            let sq = t.sqrt(aa05);
            let rs = t.rsqrt(aa05);
            let cc = t.mul(c, c);
            let one = t.scalar(1.0);
            let cc1 = t.add(cc, one);
            let dv = t.div(a, cc1);
            let ea = t.exp(a);
            let ea1 = t.add(ea, one);
            let lg = t.log(ea1);
            let sgb = t.scale(b, 0.7);
            let sg = t.neg(sgb);
            let maa = t.mean_all(aa);
            let s1a = t.add(s, th);
            let s1b = t.add(g, si);
            let s1 = t.add(s1a, s1b);
            let s2a = t.add(r, sq);
            let s2b = t.add(rs, dv);
            let s2 = t.add(s2a, s2b);
            let s3 = t.add(lg, sg);
            let s3 = t.add(s3, maa);
            let s12 = t.add(s1, s2);
            let all = t.add(s12, s3);
            t.sum_all(all)
        },
        "elementwise + broadcast",
    );
}

#[test]
fn grad_matmul_2d_va_batch_broadcast() {
    let mut rng = Lcg::new(2);
    let a = rng.vec(3 * 4, 0.7);
    let b = rng.vec(4 * 2, 0.7);
    check(
        &[(&[3, 4], a), (&[4, 2], b)],
        |t, h| {
            let y = t.matmul(h[0], h[1]);
            let p = t.softmax_last(y);
            let pp = t.mul(p, p);
            t.sum_all(pp)
        },
        "matmul 2D",
    );

    let a3 = rng.vec(2 * 3 * 4, 0.6);
    let b3 = rng.vec(1 * 4 * 5, 0.6);
    check(
        &[(&[2, 3, 4], a3), (&[1, 4, 5], b3)],
        |t, h| {
            let y = t.matmul(h[0], h[1]); // [2,3,5]
            let z = t.tanh(y);
            let zz = t.mul(z, z);
            t.mean_all(zz)
        },
        "matmul batch broadcast",
    );
}

#[test]
fn grad_softmax_logsoftmax_cross_entropy() {
    let mut rng = Lcg::new(3);
    let logits = rng.vec(4 * 5, 1.0);
    let targets = [1u32, 3, 0, 4];
    check(
        &[(&[4, 5], logits.clone())],
        |t, h| t.cross_entropy(h[0], &targets),
        "cross_entropy",
    );
    check(
        &[(&[4, 5], logits)],
        |t, h| {
            let p = t.softmax_last(h[0]);
            let l = t.log_softmax_last(h[0]);
            let wdata: Vec<f32> = (0..20).map(|i| (i as f32 * 0.37).sin()).collect();
            let w = t.leaf(&[4, 5], wdata);
            let pw = t.mul(p, w);
            let lw = t.mul(l, w);
            let a = t.sum_all(pw);
            let b = t.sum_all(lw);
            t.add(a, b)
        },
        "softmax + log_softmax",
    );
}

#[test]
fn grad_sum_axis_reshape_transpose() {
    let mut rng = Lcg::new(4);
    let x = rng.vec(2 * 3 * 4, 0.8);
    check(
        &[(&[2, 3, 4], x)],
        |t, h| {
            let a = t.sum_axis(h[0], 1, true); // [2,1,4]
            let b = t.sum_axis(h[0], 2, false); // [2,3]
            let r = t.reshape(h[0], &[6, 4]);
            let c = t.transpose(r); // [4,6]
            let aa = t.mul(a, a);
            let bb = t.mul(b, b);
            let cc = t.mul(c, c);
            let d = t.mean_all(aa);
            let e = t.sum_all(bb);
            let f = t.sum_all(cc);
            let de = t.add(d, e);
            t.add(de, f)
        },
        "sum_axis/reshape/transpose",
    );
}

#[test]
fn grad_embedding_cong_don_hang_trung() {
    let mut rng = Lcg::new(5);
    let w = rng.vec(6 * 3, 0.9);
    let idx = [0u32, 2, 2, 5, 0];
    let g = rng.vec(5 * 3, 0.7);
    check(
        &[(&[6, 3], w), (&[5, 3], g)],
        |t, h| {
            let e = t.embedding(h[0], &idx);
            let m = t.mul(e, h[1]);
            t.sum_all(m)
        },
        "embedding (index trùng)",
    );
}

#[test]
fn grad_rmsnorm_va_layernorm() {
    let mut rng = Lcg::new(6);
    let x = rng.vec(2 * 3 * 4, 0.9);
    let w = rng.vec(4, 0.8);
    let b = rng.vec(4, 0.5);
    check(
        &[(&[2, 3, 4], x.clone()), (&[4], w.clone())],
        |t, h| {
            let y = t.rmsnorm(h[0], h[1], 1e-5);
            let z = t.silu(y);
            let zz = t.mul(z, z);
            t.mean_all(zz)
        },
        "rmsnorm",
    );
    check(
        &[(&[2, 3, 4], x), (&[4], w), (&[4], b)],
        |t, h| {
            let y = t.layernorm(h[0], h[1], h[2], 1e-5);
            let z = t.gelu(y);
            let zz = t.mul(z, z);
            t.mean_all(zz)
        },
        "layernorm",
    );
}

#[test]
fn grad_permute_repeat_heads_rope() {
    let mut rng = Lcg::new(11);
    let x = rng.vec(2 * 3 * 4, 0.8);
    check(
        &[(&[2, 3, 4], x)],
        |t, h| {
            let p = t.permute(h[0], &[1, 0, 2]); // [3,2,4]
            let pp = t.mul(p, p);
            t.sum_all(pp)
        },
        "permute [1,0,2]",
    );

    let kv = rng.vec(2 * 3 * 4, 0.7);
    check(
        &[(&[2, 3, 4], kv)],
        |t, h| {
            let r = t.repeat_heads(h[0], 3); // [6,3,4]
            let rr = t.mul(r, r);
            t.mean_all(rr)
        },
        "repeat_heads (GQA)",
    );

    // RoPE: x [T=4, H=2, hd=6], cos/sin [4, 3] cố định
    let xr = rng.vec(4 * 2 * 6, 0.9);
    let cosd: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.31).cos()).collect();
    let sind: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.31).sin()).collect();
    check(
        &[(&[4, 2, 6], xr)],
        |t, h| {
            let cos = t.leaf(&[4, 3], cosd.clone());
            let sin = t.leaf(&[4, 3], sind.clone());
            let r = t.rope(h[0], cos, sin);
            let rr = t.mul(r, r);
            t.mean_all(rr)
        },
        "rope",
    );
}

#[test]
fn grad_attention_kieu_transformer() {
    let mut rng = Lcg::new(7);
    let tlen = 4usize;
    let d = 6usize;
    let q = rng.vec(tlen * d, 0.7);
    let k = rng.vec(tlen * d, 0.7);
    let v = rng.vec(tlen * d, 0.7);
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    check(
        &[(&[tlen, d], q), (&[tlen, d], k), (&[tlen, d], v)],
        |t, h| {
            let kt = t.transpose(h[1]);
            let scores = t.matmul(h[0], kt); // [T, T]
            let scaled = t.scale(scores, inv_sqrt_d);
            let probs = t.softmax_last(scaled);
            let out = t.matmul(probs, h[2]); // [T, D]
            let ones = t.ones(&[d]);
            let norm = t.rmsnorm(out, ones, 1e-5);
            let nn = t.mul(norm, norm);
            t.mean_all(nn)
        },
        "attention Q·Kᵀ → softmax → ·V + rmsnorm",
    );
}
