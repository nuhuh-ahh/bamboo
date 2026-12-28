//! `bamboo-vlm` — **ViT nhỏ + projector** viết tay bằng Rust thuần trên `bamboo-tensor` (0 crate ngoài).
//!
//! Kiến trúc (kiểu ViT/SigLIP thu nhỏ, dùng mean-pool thay CLS token để không cần phép nối chuỗi):
//! `ảnh [N,C,H,W] → patchify → [N,P,C·p²] → linear → +pos → depth × [LN → MHA → +residual → LN → GELU-MLP → +residual]`
//! `→ LN → mean-pool → linear phân loại [N, classes]  và  projector → [N, proj_dim] (token ảnh cho LLM)`
//!
//! Đây là phần **thị giác** của lộ trình "BAMBOO tự xem ảnh": encoder + projector có thể train bằng
//! `bamboo-tensor` (grad-check đầy đủ); muốn đọc ảnh thật cần train trên dữ liệu ảnh–chữ (GPU).

use bamboo_tensor::{numel, AdamW, Tape, T};

// ---------------------------------------------------------------- cấu hình

#[derive(Clone, Debug)]
pub struct VitConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp_dim: usize,
    pub num_classes: usize,
    pub proj_dim: usize,
    pub eps: f32,
}

impl VitConfig {
    /// Cấu hình nhỏ mặc định cho demo phân loại ảnh 12×12 (patch 4 → 9 mảnh).
    pub fn small() -> VitConfig {
        VitConfig { image_size: 12, patch_size: 4, channels: 3, dim: 32, depth: 2, heads: 4, mlp_dim: 64, num_classes: 3, proj_dim: 48, eps: 1e-5 }
    }

    pub fn n_patches(&self) -> usize {
        let g = self.image_size / self.patch_size;
        g * g
    }

    pub fn patch_dim(&self) -> usize {
        self.channels * self.patch_size * self.patch_size
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    pub fn validate(&self) {
        assert!(self.image_size % self.patch_size == 0, "image_size phải chia hết cho patch_size");
        assert!(self.dim % self.heads == 0, "dim phải chia hết cho heads");
        assert!(self.head_dim() % 2 == 0, "head_dim phải chẵn");
        assert!(self.depth > 0 && self.num_classes > 0 && self.proj_dim > 0);
    }
}

// ---------------------------------------------------------------- RNG

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

// ---------------------------------------------------------------- trọng số

#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub ln1_w: T,
    pub ln1_b: T,
    pub q_w: T,
    pub q_b: T,
    pub k_w: T,
    pub k_b: T,
    pub v_w: T,
    pub v_b: T,
    pub o_w: T,
    pub o_b: T,
    pub ln2_w: T,
    pub ln2_b: T,
    pub fc1_w: T,
    pub fc1_b: T,
    pub fc2_w: T,
    pub fc2_b: T,
}

#[derive(Clone, Debug)]
pub struct VitWeights {
    pub patch_w: T,
    pub patch_b: T,
    pub pos: T,
    pub blocks: Vec<BlockWeights>,
    pub norm_w: T,
    pub norm_b: T,
    pub head_w: T,
    pub head_b: T,
    pub proj_w: T,
    pub proj_b: T,
}

/// Danh sách tham số theo thứ tự cố định: (tên, shape).
pub fn param_specs(cfg: &VitConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.dim;
    let dp = cfg.patch_dim();
    let p = cfg.n_patches();
    let m = cfg.mlp_dim;
    let mut v: Vec<(String, Vec<usize>)> = Vec::new();
    v.push(("patch_w".into(), vec![dp, d]));
    v.push(("patch_b".into(), vec![d]));
    v.push(("pos".into(), vec![p, d]));
    for i in 0..cfg.depth {
        let t = |n: &str| format!("b{}.{}", i, n);
        v.push((t("ln1_w"), vec![d]));
        v.push((t("ln1_b"), vec![d]));
        v.push((t("q_w"), vec![d, d]));
        v.push((t("q_b"), vec![d]));
        v.push((t("k_w"), vec![d, d]));
        v.push((t("k_b"), vec![d]));
        v.push((t("v_w"), vec![d, d]));
        v.push((t("v_b"), vec![d]));
        v.push((t("o_w"), vec![d, d]));
        v.push((t("o_b"), vec![d]));
        v.push((t("ln2_w"), vec![d]));
        v.push((t("ln2_b"), vec![d]));
        v.push((t("fc1_w"), vec![d, m]));
        v.push((t("fc1_b"), vec![m]));
        v.push((t("fc2_w"), vec![m, d]));
        v.push((t("fc2_b"), vec![d]));
    }
    v.push(("norm_w".into(), vec![d]));
    v.push(("norm_b".into(), vec![d]));
    v.push(("head_w".into(), vec![d, cfg.num_classes]));
    v.push(("head_b".into(), vec![cfg.num_classes]));
    v.push(("proj_w".into(), vec![d, cfg.proj_dim]));
    v.push(("proj_b".into(), vec![cfg.proj_dim]));
    v
}

impl VitWeights {
    pub fn from_handles(cfg: &VitConfig, handles: &[T]) -> VitWeights {
        let mut i = 0usize;
        let mut next = || {
            let h = handles[i];
            i += 1;
            h
        };
        let patch_w = next();
        let patch_b = next();
        let pos = next();
        let mut blocks = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            blocks.push(BlockWeights {
                ln1_w: next(),
                ln1_b: next(),
                q_w: next(),
                q_b: next(),
                k_w: next(),
                k_b: next(),
                v_w: next(),
                v_b: next(),
                o_w: next(),
                o_b: next(),
                ln2_w: next(),
                ln2_b: next(),
                fc1_w: next(),
                fc1_b: next(),
                fc2_w: next(),
                fc2_b: next(),
            });
        }
        let norm_w = next();
        let norm_b = next();
        let head_w = next();
        let head_b = next();
        let proj_w = next();
        let proj_b = next();
        assert_eq!(i, handles.len(), "số handle ({}) không khớp số tham số ({})", handles.len(), i);
        VitWeights { patch_w, patch_b, pos, blocks, norm_w, norm_b, head_w, head_b, proj_w, proj_b }
    }

    pub fn handles(&self) -> Vec<T> {
        let mut v = vec![self.patch_w, self.patch_b, self.pos];
        for b in &self.blocks {
            v.push(b.ln1_w);
            v.push(b.ln1_b);
            v.push(b.q_w);
            v.push(b.q_b);
            v.push(b.k_w);
            v.push(b.k_b);
            v.push(b.v_w);
            v.push(b.v_b);
            v.push(b.o_w);
            v.push(b.o_b);
            v.push(b.ln2_w);
            v.push(b.ln2_b);
            v.push(b.fc1_w);
            v.push(b.fc1_b);
            v.push(b.fc2_w);
            v.push(b.fc2_b);
        }
        v.extend([self.norm_w, self.norm_b, self.head_w, self.head_b, self.proj_w, self.proj_b]);
        v
    }
}

// ---------------------------------------------------------------- patchify

/// Cắt ảnh `[N, C, H, W]` (hàng ưu tiên, giá trị tuỳ ý) thành các mảnh `[N, P, C·p²]`
/// (mỗi mảnh: theo kênh → hàng → cột).
pub fn patchify(images: &[f32], n: usize, c: usize, h: usize, w: usize, p: usize) -> Vec<f32> {
    assert_eq!(images.len(), n * c * h * w, "patchify: số phần tử ảnh không khớp");
    assert!(h % p == 0 && w % p == 0, "kích thước ảnh phải chia hết cho patch_size");
    let gh = h / p;
    let gw = w / p;
    let pd = c * p * p;
    let mut out = vec![0.0f32; n * gh * gw * pd];
    for ni in 0..n {
        for py in 0..gh {
            for px in 0..gw {
                let base = ((ni * gh + py) * gw + px) * pd;
                let mut k = 0usize;
                for ch in 0..c {
                    for dy in 0..p {
                        for dx in 0..p {
                            let idx = ((ni * c + ch) * h + (py * p + dy)) * w + (px * p + dx);
                            out[base + k] = images[idx];
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- model

pub struct VitModel {
    pub cfg: VitConfig,
    pub w: VitWeights,
    pub params: Vec<T>,
}

impl VitModel {
    /// Khởi tạo trọng số: linear N(0, 0.02), bias 0, LayerNorm weight 1 / bias 0, pos N(0, 0.02).
    pub fn new(tape: &mut Tape, cfg: VitConfig, seed: u64) -> VitModel {
        cfg.validate();
        let specs = param_specs(&cfg);
        let mut rng = Rng::new(seed);
        let mut handles = Vec::with_capacity(specs.len());
        for (name, shape) in &specs {
            let n = numel(shape);
            let data: Vec<f32> = if name.ends_with("_b") {
                vec![0.0; n]
            } else if name.ends_with("ln1_w") || name.ends_with("ln2_w") || name == "norm_w" {
                vec![1.0; n]
            } else if name == "pos" || name == "patch_w" {
                (0..n).map(|_| rng.normal() * 0.02).collect()
            } else {
                (0..n).map(|_| rng.normal() * 0.02).collect()
            };
            handles.push(tape.param(shape, data));
        }
        let w = VitWeights::from_handles(&cfg, &handles);
        VitModel { cfg, w, params: handles }
    }

    pub fn param_count(&self, tape: &Tape) -> usize {
        self.params.iter().map(|&p| tape.data(p).len()).sum()
    }

    /// Forward đầy đủ: trả về `(logits [N, classes], projected [N, proj_dim])`.
    pub fn forward(&self, tape: &mut Tape, patches: T, n: usize) -> (T, T) {
        forward(tape, &self.cfg, &self.w, patches, n)
    }

    /// Chỉ lấy embedding ảnh đã chiếu sang không gian văn bản: `[N, proj_dim]`.
    pub fn encode_projected(&self, tape: &mut Tape, patches: T, n: usize) -> T {
        let (_, proj) = self.forward(tape, patches, n);
        proj
    }
}

/// Forward ViT trên `patches [N, P, patch_dim]` → `(logits [N, C], projected [N, proj_dim])`.
pub fn forward(tape: &mut Tape, cfg: &VitConfig, w: &VitWeights, patches: T, n: usize) -> (T, T) {
    cfg.validate();
    let p = cfg.n_patches();
    let d = cfg.dim;
    let dp = cfg.patch_dim();
    let h = cfg.heads;
    let hd = cfg.head_dim();
    let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
    assert_eq!(tape.shape(patches), &[n, p, dp], "patches phải có shape [{}, {}, {}]", n, p, dp);

    // patch embedding: [N,P,Dp]·[Dp,D] + b + pos[P,D]
    let mut x = tape.matmul(patches, w.patch_w);
    x = tape.add(x, w.patch_b);
    x = tape.add(x, w.pos);

    for b in &w.blocks {
        // ---- attention ----
        let ln1 = tape.layernorm(x, b.ln1_w, b.ln1_b, cfg.eps); // [N,P,D]
        let q = tape.matmul(ln1, b.q_w);
        let q = tape.add(q, b.q_b);
        let k = tape.matmul(ln1, b.k_w);
        let k = tape.add(k, b.k_b);
        let v = tape.matmul(ln1, b.v_w);
        let v = tape.add(v, b.v_b);
        // [N,P,H,hd] → [N,H,P,hd]
        let q = tape.reshape(q, &[n, p, h, hd]);
        let q = tape.permute(q, &[0, 2, 1, 3]);
        let k = tape.reshape(k, &[n, p, h, hd]);
        let k = tape.permute(k, &[0, 2, 1, 3]);
        let v = tape.reshape(v, &[n, p, h, hd]);
        let v = tape.permute(v, &[0, 2, 1, 3]);
        let kt = tape.transpose(k); // [N,H,hd,P]
        let scores = tape.matmul(q, kt); // [N,H,P,P]
        let scores = tape.scale(scores, inv_sqrt_hd);
        let probs = tape.softmax_last(scores);
        let attn = tape.matmul(probs, v); // [N,H,P,hd]
        let attn = tape.permute(attn, &[0, 2, 1, 3]); // [N,P,H,hd]
        let attn = tape.reshape(attn, &[n, p, d]);
        let o = tape.matmul(attn, b.o_w);
        let o = tape.add(o, b.o_b);
        x = tape.add(x, o);
        // ---- MLP (GELU) ----
        let ln2 = tape.layernorm(x, b.ln2_w, b.ln2_b, cfg.eps);
        let h1 = tape.matmul(ln2, b.fc1_w);
        let h1 = tape.add(h1, b.fc1_b);
        let h1 = tape.gelu(h1);
        let h2 = tape.matmul(h1, b.fc2_w);
        let h2 = tape.add(h2, b.fc2_b);
        x = tape.add(x, h2);
    }

    let xf = tape.layernorm(x, w.norm_w, w.norm_b, cfg.eps); // [N,P,D]
    // mean-pool theo trục P → [N, D]
    let pooled = tape.sum_axis(xf, 1, false);
    let pooled = tape.scale(pooled, 1.0 / p as f32);
    // đầu phân loại
    let logits = tape.matmul(pooled, w.head_w);
    let logits = tape.add(logits, w.head_b);
    // projector sang không gian văn bản (token ảnh cho LLM): GELU(pooled·W + b)
    let proj = tape.matmul(pooled, w.proj_w);
    let proj = tape.add(proj, w.proj_b);
    let proj = tape.gelu(proj);
    (logits, proj)
}

// ---------------------------------------------------------------- dữ liệu tổng hợp + demo huấn luyện

/// Tạo bộ ảnh tổng hợp `[N, 3, H, W]` 3 lớp: 0 = sọc ngang, 1 = sọc dọc, 2 = bàn cờ 2×2;
/// mỗi ảnh có màu ngẫu nhiên theo kênh + nhiễu nhẹ để model phải nhìn cấu trúc chứ không chỉ màu.
pub fn make_pattern_dataset(n: usize, h: usize, w: usize, seed: u64) -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng::new(seed);
    let mut images = vec![0.0f32; n * 3 * h * w];
    let mut labels = vec![0u32; n];
    for ni in 0..n {
        let cls = rng.below(3) as u32;
        labels[ni] = cls;
        let tint = [0.6 + rng.f32() * 0.8, 0.6 + rng.f32() * 0.8, 0.6 + rng.f32() * 0.8];
        for ch in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let pattern = match cls {
                        0 => {
                            if (y / 2) % 2 == 0 {
                                0.9
                            } else {
                                0.1
                            }
                        }
                        1 => {
                            if (x / 2) % 2 == 0 {
                                0.9
                            } else {
                                0.1
                            }
                        }
                        _ => {
                            if ((y / 2) + (x / 2)) % 2 == 0 {
                                0.9
                            } else {
                                0.1
                            }
                        }
                    };
                    let noise = (rng.f32() - 0.5) * 0.3;
                    let v = (pattern * tint[ch] + noise).clamp(0.0, 1.5);
                    images[(ni * 3 + ch) * h * w + y * w + x] = v;
                }
            }
        }
    }
    (images, labels)
}

/// Kết quả một lần chạy demo phân loại ảnh tổng hợp.
pub struct DemoTrainResult {
    pub steps: usize,
    pub first_loss: f32,
    pub last_loss: f32,
    pub train_acc: f32,
    pub test_acc: f32,
    pub secs: f64,
}

/// Huấn luyện ViT nhỏ phân loại 3 lớp hình tổng hợp (học thật bằng autograd + AdamW trên CPU).
pub fn train_pattern_demo(cfg: VitConfig, steps: usize, batch: usize, lr: f32, seed: u64) -> DemoTrainResult {
    let h = cfg.image_size;
    let w = cfg.image_size;
    let (train_x, train_y) = make_pattern_dataset(120, h, w, seed);
    let (test_x, test_y) = make_pattern_dataset(60, h, w, seed ^ 0xABCD);
    let train_p = patchify(&train_x, 120, 3, h, w, cfg.patch_size);
    let test_p = patchify(&test_x, 60, 3, h, w, cfg.patch_size);
    let p = cfg.n_patches();
    let dp = cfg.patch_dim();

    let mut tape = Tape::new();
    let model = VitModel::new(&mut tape, cfg.clone(), seed);
    let mut opt = AdamW::new(&tape, model.params.clone(), lr);
    let base = tape.mark();
    let mut rng = Rng::new(seed ^ 0x1234);
    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    let t0 = std::time::Instant::now();
    for step in 0..steps {
        // trộn mini-batch
        let mut idxs: Vec<usize> = (0..120).collect();
        for i in (1..idxs.len()).rev() {
            let j = rng.below(i + 1);
            idxs.swap(i, j);
        }
        let idxs = &idxs[..batch.min(120)];
        let mut bx = Vec::with_capacity(idxs.len() * p * dp);
        let mut by = Vec::with_capacity(idxs.len());
        for &ix in idxs {
            bx.extend_from_slice(&train_p[ix * p * dp..(ix + 1) * p * dp]);
            by.push(train_y[ix]);
        }
        opt.zero_grad(&mut tape);
        let bx_t = tape.leaf(&[idxs.len(), p, dp], bx);
        let (logits, _) = model.forward(&mut tape, bx_t, idxs.len());
        let loss = tape.cross_entropy(logits, &by);
        let lv = tape.scalar_value(loss);
        if step == 0 {
            first_loss = lv;
        }
        last_loss = lv;
        tape.backward(loss);
        opt.step(&mut tape);
        tape.rewind(base);
    }
    let secs = t0.elapsed().as_secs_f64();

    let accuracy = |tape: &mut Tape, px: &[f32], py: &[u32], n: usize| -> f32 {
        let base = tape.mark();
        let pt = tape.leaf(&[n, p, dp], px.to_vec());
        let (logits, _) = model.forward(tape, pt, n);
        let data = tape.data(logits).to_vec();
        let c = cfg.num_classes;
        let mut ok = 0usize;
        for i in 0..n {
            let row = &data[i * c..(i + 1) * c];
            let mut best = 0usize;
            for j in 1..c {
                if row[j] > row[best] {
                    best = j;
                }
            }
            if best as u32 == py[i] {
                ok += 1;
            }
        }
        tape.rewind(base);
        ok as f32 / n as f32
    };
    let train_acc = accuracy(&mut tape, &train_p, &train_y, 120);
    let test_acc = accuracy(&mut tape, &test_p, &test_y, 60);
    DemoTrainResult { steps, first_loss, last_loss, train_acc, test_acc, secs }
}
