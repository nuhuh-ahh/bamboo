//! `bamboo-gpt` — decoder kiểu Llama viết tay bằng Rust thuần, dựng trên `bamboo-tensor` + `bamboo-tok`.
//!
//! Kiến trúc (giống Llama/Qwen thu nhỏ):
//! `embedding → N × [RMSNorm → GQA attention (RoPE, nhân quả) → +residual → RMSNorm → SwiGLU → +residual] → RMSNorm → lm_head`
//!
//! Có đủ: khởi tạo trọng số, forward, lan truyền ngược (qua `bamboo-tensor`), AdamW + cosine LR +
//! warmup + gradient clipping, sinh chữ (greedy / temperature / top-k), lưu–nạp model dạng nhị phân
//! `BAMBOO-GPT 1`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use bamboo_tensor::{numel, AdamW, Tape, T};

/// Token kết thúc sinh chữ (trùng id `<|endoftext|>` của `bamboo-tok`).
pub const EOS_ID: u32 = bamboo_tok::SPECIAL_END_OF_TEXT;

// ---------------------------------------------------------------- cấu hình

#[derive(Clone, Debug)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub hidden_dim: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub tie_embeddings: bool,
}

impl GptConfig {
    /// Cấu hình nhỏ mặc định cho máy CPU yếu: ~0.2–0.4M tham số.
    pub fn small(vocab_size: usize) -> GptConfig {
        GptConfig {
            vocab_size,
            dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            hidden_dim: 176,
            max_seq: 128,
            rope_theta: 10000.0,
            eps: 1e-5,
            tie_embeddings: true,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub fn validate(&self) {
        assert!(self.vocab_size > 0 && self.dim > 0 && self.n_layers > 0, "cấu hình không hợp lệ");
        assert!(self.n_heads > 0 && self.n_kv_heads > 0, "số head phải > 0");
        assert_eq!(self.dim % self.n_heads, 0, "dim ({}) phải chia hết cho n_heads ({})", self.dim, self.n_heads);
        assert_eq!(self.n_heads % self.n_kv_heads, 0, "n_heads ({}) phải chia hết cho n_kv_heads ({})", self.n_heads, self.n_kv_heads);
        assert!(self.head_dim() % 2 == 0, "head_dim ({}) phải chẵn để xoay RoPE", self.head_dim());
        assert!(self.max_seq > 0 && self.hidden_dim > 0, "max_seq/hidden_dim phải > 0");
        assert!(self.vocab_size <= u32::MAX as usize, "vocab quá lớn");
    }
}

// ---------------------------------------------------------------- RNG (splitmix64)

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Số thực đều trong [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    /// Phân phối chuẩn N(0, 1) bằng Box–Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

// ---------------------------------------------------------------- trọng số

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub attn_norm: T,
    pub wq: T,
    pub wk: T,
    pub wv: T,
    pub wo: T,
    pub ffn_norm: T,
    pub w_gate: T,
    pub w_up: T,
    pub w_down: T,
}

#[derive(Clone, Debug)]
pub struct GptWeights {
    pub tok_emb: T,
    pub layers: Vec<LayerWeights>,
    pub norm_f: T,
    /// `None` khi `tie_embeddings = true` (dùng chung `tok_emb`).
    pub lm_head: Option<T>,
}

/// Danh sách tham số theo thứ tự cố định: (tên, shape).
pub fn param_specs(cfg: &GptConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.dim;
    let kv = cfg.kv_dim();
    let h = cfg.hidden_dim;
    let mut v: Vec<(String, Vec<usize>)> = Vec::new();
    v.push(("tok_emb".into(), vec![cfg.vocab_size, d]));
    for l in 0..cfg.n_layers {
        v.push((format!("l{}.attn_norm", l), vec![d]));
        v.push((format!("l{}.wq", l), vec![d, d]));
        v.push((format!("l{}.wk", l), vec![d, kv]));
        v.push((format!("l{}.wv", l), vec![d, kv]));
        v.push((format!("l{}.wo", l), vec![d, d]));
        v.push((format!("l{}.ffn_norm", l), vec![d]));
        v.push((format!("l{}.w_gate", l), vec![d, h]));
        v.push((format!("l{}.w_up", l), vec![d, h]));
        v.push((format!("l{}.w_down", l), vec![h, d]));
    }
    v.push(("norm_f".into(), vec![d]));
    if !cfg.tie_embeddings {
        v.push(("lm_head".into(), vec![d, cfg.vocab_size]));
    }
    v
}

impl GptWeights {
    /// Ghép các handle (theo đúng thứ tự [`param_specs`]) thành bộ trọng số có tên.
    pub fn from_handles(cfg: &GptConfig, handles: &[T]) -> GptWeights {
        let mut i = 0usize;
        let mut next = || {
            let h = handles[i];
            i += 1;
            h
        };
        let tok_emb = next();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                attn_norm: next(),
                wq: next(),
                wk: next(),
                wv: next(),
                wo: next(),
                ffn_norm: next(),
                w_gate: next(),
                w_up: next(),
                w_down: next(),
            });
        }
        let norm_f = next();
        let lm_head = if cfg.tie_embeddings { None } else { Some(next()) };
        assert_eq!(i, handles.len(), "số handle ({}) không khớp số tham số ({})", handles.len(), i);
        GptWeights { tok_emb, layers, norm_f, lm_head }
    }

    /// Mọi handle tham số theo đúng thứ tự [`param_specs`].
    pub fn handles(&self) -> Vec<T> {
        let mut v = vec![self.tok_emb];
        for l in &self.layers {
            v.push(l.attn_norm);
            v.push(l.wq);
            v.push(l.wk);
            v.push(l.wv);
            v.push(l.wo);
            v.push(l.ffn_norm);
            v.push(l.w_gate);
            v.push(l.w_up);
            v.push(l.w_down);
        }
        v.push(self.norm_f);
        if let Some(h) = self.lm_head {
            v.push(h);
        }
        v
    }
}

/// Bảng cos/sin cho RoPE: mỗi bảng shape `[max_seq, head_dim/2]` (leaf hằng số).
pub fn rope_tables(tape: &mut Tape, cfg: &GptConfig) -> (T, T) {
    let hd = cfg.head_dim();
    let half = hd / 2;
    let mut cos = vec![0.0f32; cfg.max_seq * half];
    let mut sin = vec![0.0f32; cfg.max_seq * half];
    for t in 0..cfg.max_seq {
        for i in 0..half {
            let inv_freq = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
            let ang = t as f32 * inv_freq;
            cos[t * half + i] = ang.cos();
            sin[t * half + i] = ang.sin();
        }
    }
    (tape.leaf(&[cfg.max_seq, half], cos), tape.leaf(&[cfg.max_seq, half], sin))
}

// ---------------------------------------------------------------- model

pub struct GptModel {
    pub cfg: GptConfig,
    pub w: GptWeights,
    pub cos: T,
    pub sin: T,
    pub params: Vec<T>,
}

impl GptModel {
    /// Tạo model với trọng số khởi tạo ngẫu nhiên (N(0, 0.02); chiếu residual và lm_head nhỏ hơn).
    pub fn new(tape: &mut Tape, cfg: GptConfig, seed: u64) -> GptModel {
        cfg.validate();
        let specs = param_specs(&cfg);
        let mut rng = Rng::new(seed);
        let res_scale = 0.02 / (2.0 * cfg.n_layers.max(1) as f32).sqrt();
        let mut handles = Vec::with_capacity(specs.len());
        for (name, shape) in &specs {
            let n = numel(shape);
            let data: Vec<f32> = if name.ends_with("norm") {
                vec![1.0; n]
            } else if name.ends_with("w_down") || name.ends_with("wo") || name == "lm_head" {
                (0..n).map(|_| rng.normal() * res_scale).collect()
            } else {
                (0..n).map(|_| rng.normal() * 0.02).collect()
            };
            handles.push(tape.param(shape, data));
        }
        let w = GptWeights::from_handles(&cfg, &handles);
        let (cos, sin) = rope_tables(tape, &cfg);
        GptModel { cfg, w, cos, sin, params: handles }
    }

    /// Logits `[T, V]` cho chuỗi `tokens` (T ≤ max_seq).
    pub fn forward(&self, tape: &mut Tape, tokens: &[u32]) -> T {
        forward(tape, &self.cfg, &self.w, tokens, self.cos, self.sin)
    }

    pub fn param_count(&self, tape: &Tape) -> usize {
        self.params.iter().map(|&p| tape.data(p).len()).sum()
    }

    /// Sinh thêm tối đa `max_new` token (greedy nếu `temperature <= 0`; top-k nếu `top_k > 0`).
    /// Không dùng KV cache: mỗi bước chạy lại forward trên tối đa `max_seq` token cuối.
    pub fn generate_ids(
        &self,
        tape: &mut Tape,
        prompt: &[u32],
        max_new: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> Vec<u32> {
        let mut rng = Rng::new(seed);
        let mut ids: Vec<u32> = prompt.to_vec();
        let base = tape.mark();
        for _ in 0..max_new {
            let start = ids.len().saturating_sub(self.cfg.max_seq);
            let ctx = &ids[start..];
            let t_len = ctx.len();
            let logits = self.forward(tape, ctx);
            let v = self.cfg.vocab_size;
            let next = {
                let row = &tape.data(logits)[(t_len - 1) * v..t_len * v];
                sample_token(row, temperature, top_k, &mut rng)
            };
            tape.rewind(base);
            ids.push(next);
            if next == EOS_ID {
                break;
            }
        }
        ids
    }

    /// Lưu model dạng nhị phân: header văn bản + từng tensor f32 little-endian.
    pub fn save(&self, tape: &Tape, path: &Path) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"BAMBOO-GPT 1\n");
        buf.extend_from_slice(
            format!(
                "C {} {} {} {} {} {} {} {} {} {}\n",
                self.cfg.vocab_size,
                self.cfg.dim,
                self.cfg.n_layers,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.hidden_dim,
                self.cfg.max_seq,
                self.cfg.rope_theta,
                self.cfg.eps,
                if self.cfg.tie_embeddings { 1 } else { 0 }
            )
            .as_bytes(),
        );
        let specs = param_specs(&self.cfg);
        let handles = self.w.handles();
        for ((name, shape), &h) in specs.iter().zip(handles.iter()) {
            let mut line = format!("T {}", name);
            for d in shape {
                line.push(' ');
                line.push_str(&d.to_string());
            }
            line.push('\n');
            buf.extend_from_slice(line.as_bytes());
            for &x in tape.data(h) {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        fs::write(path, buf)
    }

    /// Nạp model đã lưu bằng [`GptModel::save`].
    pub fn load(tape: &mut Tape, path: &Path) -> Result<GptModel, String> {
        let buf = fs::read(path).map_err(|e| format!("không đọc được {}: {}", path.display(), e))?;
        let mut pos = 0usize;
        let magic = read_line(&buf, &mut pos)?;
        if magic.trim() != "BAMBOO-GPT 1" {
            return Err("không phải tệp model BAMBOO-GPT 1".into());
        }
        let cfg_line = read_line(&buf, &mut pos)?;
        let parts: Vec<&str> = cfg_line.split_whitespace().collect();
        if parts.len() != 11 || parts[0] != "C" {
            return Err("dòng cấu hình không hợp lệ".into());
        }
        let parse_u = |i: usize| -> Result<usize, String> {
            parts[i].parse::<usize>().map_err(|_| format!("cấu hình lỗi ở cột {}", i))
        };
        let parse_f = |i: usize| -> Result<f32, String> {
            parts[i].parse::<f32>().map_err(|_| format!("cấu hình lỗi ở cột {}", i))
        };
        let cfg = GptConfig {
            vocab_size: parse_u(1)?,
            dim: parse_u(2)?,
            n_layers: parse_u(3)?,
            n_heads: parse_u(4)?,
            n_kv_heads: parse_u(5)?,
            hidden_dim: parse_u(6)?,
            max_seq: parse_u(7)?,
            rope_theta: parse_f(8)?,
            eps: parse_f(9)?,
            tie_embeddings: parse_u(10)? != 0,
        };
        cfg.validate();
        let specs = param_specs(&cfg);
        let mut handles = Vec::with_capacity(specs.len());
        for (expect_name, expect_shape) in &specs {
            let line = read_line(&buf, &mut pos)?;
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() < 3 || p[0] != "T" {
                return Err(format!("dòng tensor không hợp lệ: '{}'", line));
            }
            let name = p[1];
            let shape: Vec<usize> = p[2..]
                .iter()
                .map(|s| s.parse::<usize>().map_err(|_| format!("shape lỗi cho {}", name)))
                .collect::<Result<_, _>>()?;
            if name != expect_name || &shape != expect_shape {
                return Err(format!("tensor '{}' {:?} không khớp mong đợi '{}' {:?}", name, shape, expect_name, expect_shape));
            }
            let n = numel(&shape);
            let bytes = n * 4;
            if pos + bytes > buf.len() {
                return Err(format!("tệp bị cắt ngắn tại tensor {}", name));
            }
            let data: Vec<f32> = buf[pos..pos + bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            pos += bytes;
            handles.push(tape.param(&shape, data));
        }
        let w = GptWeights::from_handles(&cfg, &handles);
        let (cos, sin) = rope_tables(tape, &cfg);
        Ok(GptModel { cfg, w, cos, sin, params: handles })
    }
}

fn read_line<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a str, String> {
    let start = *pos;
    while *pos < buf.len() && buf[*pos] != b'\n' {
        *pos += 1;
    }
    let line = std::str::from_utf8(&buf[start..*pos]).map_err(|_| "header không phải UTF-8".to_string())?;
    if *pos < buf.len() {
        *pos += 1;
    }
    Ok(line)
}

// ---------------------------------------------------------------- forward

/// Forward một chuỗi token (không batch) → logits `[T, V]`.
pub fn forward(tape: &mut Tape, cfg: &GptConfig, w: &GptWeights, tokens: &[u32], cos: T, sin: T) -> T {
    let t_len = tokens.len();
    assert!(t_len > 0, "forward: chuỗi token rỗng");
    assert!(t_len <= cfg.max_seq, "forward: chuỗi {} token vượt max_seq {}", t_len, cfg.max_seq);
    let d = cfg.dim;
    let n_heads = cfg.n_heads;
    let n_kv = cfg.n_kv_heads;
    let hd = cfg.head_dim();
    let repeats = n_heads / n_kv;
    let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

    let mut x = tape.embedding(w.tok_emb, tokens); // [T, D]

    // Mặt nạ nhân quả: j > i → -1e9
    let mut mask_data = vec![0.0f32; t_len * t_len];
    for i in 0..t_len {
        for j in (i + 1)..t_len {
            mask_data[i * t_len + j] = -1.0e9;
        }
    }
    let mask = tape.leaf(&[1, t_len, t_len], mask_data);

    for layer in &w.layers {
        // ---- attention ----
        let xn = tape.rmsnorm(x, layer.attn_norm, cfg.eps);
        let q = tape.matmul(xn, layer.wq); // [T, D]
        let k = tape.matmul(xn, layer.wk); // [T, kv_dim]
        let v = tape.matmul(xn, layer.wv); // [T, kv_dim]

        let q = tape.reshape(q, &[t_len, n_heads, hd]);
        let q = tape.permute(q, &[1, 0, 2]); // [H, T, hd]
        let q = tape.rope(q, cos, sin);

        let k = tape.reshape(k, &[t_len, n_kv, hd]);
        let k = tape.permute(k, &[1, 0, 2]); // [Hkv, T, hd]
        let k = tape.rope(k, cos, sin);

        let v = tape.reshape(v, &[t_len, n_kv, hd]);
        let v = tape.permute(v, &[1, 0, 2]); // [Hkv, T, hd]

        let (k, v) = if repeats > 1 {
            (tape.repeat_heads(k, repeats), tape.repeat_heads(v, repeats))
        } else {
            (k, v)
        };

        let kt = tape.transpose(k); // [H, hd, T]
        let scores = tape.matmul(q, kt); // [H, T, T]
        let scores = tape.scale(scores, inv_sqrt_hd);
        let scores = tape.add(scores, mask);
        let probs = tape.softmax_last(scores); // [H, T, T]
        let attn = tape.matmul(probs, v); // [H, T, hd]
        let attn = tape.permute(attn, &[1, 0, 2]); // [T, H, hd]
        let attn = tape.reshape(attn, &[t_len, d]);
        let o = tape.matmul(attn, layer.wo); // [T, D]
        x = tape.add(x, o);

        // ---- FFN SwiGLU ----
        let xn2 = tape.rmsnorm(x, layer.ffn_norm, cfg.eps);
        let gate = tape.matmul(xn2, layer.w_gate); // [T, hidden]
        let up = tape.matmul(xn2, layer.w_up); // [T, hidden]
        let act = tape.silu(gate);
        let act = tape.mul(act, up);
        let down = tape.matmul(act, layer.w_down); // [T, D]
        x = tape.add(x, down);
    }

    let xf = tape.rmsnorm(x, w.norm_f, cfg.eps);
    match w.lm_head {
        Some(lm) => tape.matmul(xf, lm), // [T, V]
        None => {
            let emb_t = tape.transpose(w.tok_emb); // [D, V]
            tape.matmul(xf, emb_t)
        }
    }
}

// ---------------------------------------------------------------- lấy mẫu

/// Lấy mẫu 1 token từ logits: greedy nếu `temperature <= 0`; ngược lại top-k + temperature.
pub fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> u32 {
    let v = logits.len();
    assert!(v > 0, "sample_token: logits rỗng");
    if temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..v {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let k = if top_k == 0 || top_k >= v { v } else { top_k };
    let mut idx: Vec<usize> = (0..v).collect();
    if k < v {
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(k);
    }
    let max_l = idx.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max_l) / temperature).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (j, &i) in idx.iter().enumerate() {
        r -= probs[j];
        if r <= 0.0 {
            return i as u32;
        }
    }
    idx[0] as u32
}

// ---------------------------------------------------------------- huấn luyện

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub log_every: usize,
    pub seed: u64,
    pub quiet: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            steps: 300,
            batch_size: 4,
            seq_len: 64,
            lr: 0.003,
            min_lr: 0.0003,
            warmup: 20,
            weight_decay: 0.01,
            grad_clip: 1.0,
            log_every: 25,
            seed: 42,
            quiet: false,
        }
    }
}

pub struct TrainReport {
    pub losses: Vec<f32>,
    pub tokens_seen: usize,
    pub secs: f64,
}

/// Chuẩn hoá gradient toàn cục (global L2 norm); trả về norm trước khi cắt.
pub fn clip_grad_norm(tape: &mut Tape, params: &[T], max_norm: f32) -> f32 {
    let mut sum_sq = 0.0f64;
    for &p in params {
        for &g in tape.grad(p) {
            sum_sq += (g as f64) * (g as f64);
        }
    }
    let norm = sum_sq.sqrt() as f32;
    if max_norm > 0.0 && norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for &p in params {
            for g in tape.grad_mut(p) {
                *g *= s;
            }
        }
    }
    norm
}

/// LR theo bước: warmup tuyến tính → cosine về `min_lr`.
pub fn lr_at(step: usize, cfg: &TrainConfig) -> f32 {
    if cfg.warmup > 0 && step < cfg.warmup {
        return cfg.lr * (step + 1) as f32 / cfg.warmup as f32;
    }
    let total = cfg.steps.max(1);
    let start = cfg.warmup.min(total);
    if step >= total || total == start {
        return cfg.min_lr;
    }
    let prog = (step - start) as f32 / (total - start) as f32;
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
    cfg.min_lr + (cfg.lr - cfg.min_lr) * cos
}

/// Huấn luyện dự đoán token kế tiếp trên chuỗi `tokens` (đã mã hoá).
pub fn train(model: &GptModel, tape: &mut Tape, tokens: &[u32], tcfg: &TrainConfig) -> Result<TrainReport, String> {
    let seq = tcfg.seq_len;
    let bs = tcfg.batch_size.max(1);
    if seq + 1 > model.cfg.max_seq {
        return Err(format!("seq_len {} vượt max_seq {} của model", seq, model.cfg.max_seq));
    }
    if tokens.len() < seq + 2 {
        return Err(format!("corpus quá ngắn: {} token, cần ít nhất {}", tokens.len(), seq + 2));
    }
    let mut rng = Rng::new(tcfg.seed);
    let mut opt = AdamW::new(tape, model.params.clone(), tcfg.lr);
    opt.weight_decay = tcfg.weight_decay;
    let base = tape.mark();
    let mut losses = Vec::with_capacity(tcfg.steps);
    let t0 = Instant::now();

    for step in 0..tcfg.steps {
        opt.lr = lr_at(step, tcfg);
        opt.zero_grad(tape);
        let mut loss_sum: Option<T> = None;
        for _ in 0..bs {
            let start = rng.below(tokens.len() - seq - 1);
            let win = &tokens[start..start + seq + 1];
            let logits = model.forward(tape, &win[..seq]);
            let l = tape.cross_entropy(logits, &win[1..]);
            loss_sum = Some(match loss_sum {
                None => l,
                Some(prev) => tape.add(prev, l),
            });
        }
        let loss_sum = loss_sum.expect("batch_size ≥ 1");
        let loss = if bs > 1 { tape.scale(loss_sum, 1.0 / bs as f32) } else { loss_sum };
        let loss_val = tape.scalar_value(loss);
        tape.backward(loss);
        clip_grad_norm(tape, &model.params, tcfg.grad_clip);
        opt.step(tape);
        tape.rewind(base);
        losses.push(loss_val);
        if !tcfg.quiet && tcfg.log_every > 0 && (step % tcfg.log_every == 0 || step + 1 == tcfg.steps) {
            let elapsed = t0.elapsed().as_secs_f64();
            let tps = ((step + 1) * bs * seq) as f64 / elapsed.max(1e-9);
            println!(
                "bước {:5}/{} | loss {:8.4} | lr {:.5} | {:6.0} tok/s | {:6.1}s",
                step + 1,
                tcfg.steps,
                loss_val,
                opt.lr,
                tps,
                elapsed
            );
        }
    }
    Ok(TrainReport { losses, tokens_seen: tcfg.steps * bs * seq, secs: t0.elapsed().as_secs_f64() })
}
