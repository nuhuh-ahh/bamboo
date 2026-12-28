//! Engine suy luận thuần Rust cho model `BAMBOO-GPT` (không autograd, không tape):
//! - **KV cache**: mỗi token mới chỉ tính Q/K/V cho 1 vị trí, attention đọc K/V đã lưu → sinh chữ nhanh hơn nhiều so với chạy lại cả chuỗi.
//! - **Lượng tử hoá khi nạp** (`QuantMode::Q8` / `Q4`): trọng số tuyến tính được lượng tử hoá theo khối 32, giảm RAM ~3,6× / ~6,4×.
//! - Nạp model từ tệp `BAMBOO-GPT 1` (do `bamboo-gpt` lưu) hoặc từ [`GptModel`] đang có trong bộ nhớ.

use std::path::Path;

use bamboo_gpt::{sample_token, GptConfig, GptModel, Rng, EOS_ID};
use bamboo_tensor::Tape;

use crate::quant::{QuantKind, QuantMatrix};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    None,
    Q8,
    Q4,
}

impl QuantMode {
    pub fn kind(self) -> Option<QuantKind> {
        match self {
            QuantMode::None => None,
            QuantMode::Q8 => Some(QuantKind::Q8),
            QuantMode::Q4 => Some(QuantKind::Q4),
        }
    }
    pub fn parse(s: &str) -> Option<QuantMode> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "f32" | "off" | "0" => Some(QuantMode::None),
            "q8" => Some(QuantMode::Q8),
            "q4" => Some(QuantMode::Q4),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            QuantMode::None => "f32",
            QuantMode::Q8 => "q8",
            QuantMode::Q4 => "q4",
        }
    }
}

/// Một lớp tuyến tính: hoặc `f32` đã chuyển vị `[out, in]`, hoặc ma trận lượng tử hoá.
#[derive(Clone, Debug)]
pub enum Linear {
    F32 { rows: usize, cols: usize, data: Vec<f32> },
    Quant(QuantMatrix),
}

impl Linear {
    /// `w` là trọng số kiểu `bamboo-gpt`: shape `[in, out]` hàng ưu tiên.
    pub fn from_weight(w: &[f32], in_dim: usize, out_dim: usize, mode: QuantMode) -> Linear {
        match mode.kind() {
            None => {
                let mut t = vec![0.0f32; out_dim * in_dim];
                for i in 0..in_dim {
                    for j in 0..out_dim {
                        t[j * in_dim + i] = w[i * out_dim + j];
                    }
                }
                Linear::F32 { rows: out_dim, cols: in_dim, data: t }
            }
            Some(k) => Linear::Quant(QuantMatrix::from_linear(w, in_dim, out_dim, k)),
        }
    }

    /// `x [t, in] → y [t, out]`.
    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        match self {
            Linear::F32 { rows, cols, data } => {
                let mut out = vec![0.0f32; t * rows];
                for ti in 0..t {
                    let xr = &x[ti * cols..(ti + 1) * cols];
                    for j in 0..*rows {
                        let wr = &data[j * cols..(j + 1) * cols];
                        let mut acc = 0.0f32;
                        for i in 0..*cols {
                            acc += xr[i] * wr[i];
                        }
                        out[ti * rows + j] = acc;
                    }
                }
                out
            }
            Linear::Quant(q) => q.matmul(x, t),
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Linear::F32 { data, .. } => data.len() * 4,
            Linear::Quant(q) => q.bytes(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct InferLayer {
    pub attn_norm: Vec<f32>,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

#[derive(Clone, Debug)]
pub struct InferWeights {
    pub tok_emb: Vec<f32>,
    pub layers: Vec<InferLayer>,
    pub norm_f: Vec<f32>,
    pub lm_head: Option<Linear>,
}

/// Bộ nhớ đệm K/V cho từng lớp: `k[li]`, `v[li]` có shape `[n_kv_heads, max_seq, head_dim]`.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
    max_seq: usize,
}

impl KvCache {
    pub fn new(cfg: &GptConfig) -> KvCache {
        let per_layer = cfg.n_kv_heads * cfg.max_seq * cfg.head_dim();
        KvCache {
            k: vec![vec![0.0f32; per_layer]; cfg.n_layers],
            v: vec![vec![0.0f32; per_layer]; cfg.n_layers],
            len: 0,
            max_seq: cfg.max_seq,
        }
    }
    pub fn reset(&mut self) {
        for x in &mut self.k {
            x.fill(0.0);
        }
        for x in &mut self.v {
            x.fill(0.0);
        }
        self.len = 0;
    }
    pub fn bytes(&self) -> usize {
        (self.k.iter().map(|x| x.len()).sum::<usize>() + self.v.iter().map(|x| x.len()).sum::<usize>()) * 4
    }
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }
}

pub struct InferModel {
    pub cfg: GptConfig,
    pub quant: QuantMode,
    w: InferWeights,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl InferModel {
    /// Dựng engine từ một [`GptModel`] đang có trên `tape` (trọng số `f32`, tuỳ chọn lượng tử hoá ngay).
    pub fn from_gpt(tape: &Tape, m: &GptModel, quant: QuantMode) -> InferModel {
        let cfg = m.cfg.clone();
        let d = cfg.dim;
        let kv = cfg.kv_dim();
        let tok_emb = tape.data(m.w.tok_emb).to_vec();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in &m.w.layers {
            layers.push(InferLayer {
                attn_norm: tape.data(l.attn_norm).to_vec(),
                wq: Linear::from_weight(tape.data(l.wq), d, d, quant),
                wk: Linear::from_weight(tape.data(l.wk), d, kv, quant),
                wv: Linear::from_weight(tape.data(l.wv), d, kv, quant),
                wo: Linear::from_weight(tape.data(l.wo), d, d, quant),
                ffn_norm: tape.data(l.ffn_norm).to_vec(),
                w_gate: Linear::from_weight(tape.data(l.w_gate), d, cfg.hidden_dim, quant),
                w_up: Linear::from_weight(tape.data(l.w_up), d, cfg.hidden_dim, quant),
                w_down: Linear::from_weight(tape.data(l.w_down), cfg.hidden_dim, d, quant),
            });
        }
        let norm_f = tape.data(m.w.norm_f).to_vec();
        let lm_head = m.w.lm_head.map(|h| Linear::from_weight(tape.data(h), d, cfg.vocab_size, quant));
        let cos = tape.data(m.cos).to_vec();
        let sin = tape.data(m.sin).to_vec();
        InferModel { cfg, quant, w: InferWeights { tok_emb, layers, norm_f, lm_head }, cos, sin }
    }

    /// Nạp model từ tệp `BAMBOO-GPT 1` (do `bamboo-gpt` lưu).
    pub fn load(path: &Path, quant: QuantMode) -> Result<InferModel, String> {
        let mut tape = Tape::new();
        let m = GptModel::load(&mut tape, path)?;
        Ok(InferModel::from_gpt(&tape, &m, quant))
    }

    /// Tổng byte trọng số đang giữ trong RAM.
    pub fn weights_bytes(&self) -> usize {
        let mut total = self.w.tok_emb.len() * 4 + self.w.norm_f.len() * 4;
        for l in &self.w.layers {
            total += (l.attn_norm.len() + l.ffn_norm.len()) * 4;
            total += l.wq.bytes() + l.wk.bytes() + l.wv.bytes() + l.wo.bytes();
            total += l.w_gate.bytes() + l.w_up.bytes() + l.w_down.bytes();
        }
        if let Some(lm) = &self.w.lm_head {
            total += lm.bytes();
        }
        total
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(&self.cfg)
    }

    /// Chạy `tokens` (tiếp nối sau `cache.len` token đã có) → logits `[tokens.len(), V]`, đồng thời ghi K/V vào cache.
    pub fn forward_logits(&self, tokens: &[u32], cache: &mut KvCache) -> Vec<f32> {
        let cfg = &self.cfg;
        let t_len = tokens.len();
        assert!(t_len > 0, "forward_logits: chuỗi token rỗng");
        let start = cache.len;
        assert!(start + t_len <= cfg.max_seq, "vượt max_seq ({} + {} > {})", start, t_len, cfg.max_seq);
        let d = cfg.dim;
        let n_heads = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let kv_dim = cfg.kv_dim();
        let repeats = n_heads / n_kv;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let max_seq = cfg.max_seq;

        let mut x = vec![0.0f32; t_len * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            assert!(tok < cfg.vocab_size, "token {} vượt quá vocab {}", tok, cfg.vocab_size);
            x[i * d..(i + 1) * d].copy_from_slice(&self.w.tok_emb[tok * d..(tok + 1) * d]);
        }

        for (li, layer) in self.w.layers.iter().enumerate() {
            // ---- attention ----
            let xn = rmsnorm_rows(&x, &layer.attn_norm, cfg.eps, t_len, d);
            let q = layer.wq.forward(&xn, t_len);
            let k = layer.wk.forward(&xn, t_len);
            let v = layer.wv.forward(&xn, t_len);

            // q: [T, H, hd] → RoPE tại vị trí start+t → [H, T, hd]
            let mut qh = vec![0.0f32; n_heads * t_len * hd];
            for t in 0..t_len {
                for hh in 0..n_heads {
                    let src = &q[t * d + hh * hd..t * d + hh * hd + hd];
                    let dst = &mut qh[(hh * t_len + t) * hd..(hh * t_len + t + 1) * hd];
                    rope_pair(src, dst, &self.cos, &self.sin, start + t, half);
                }
            }
            // k (RoPE) và v vào cache
            {
                let kc = &mut cache.k[li];
                for t in 0..t_len {
                    for hh in 0..n_kv {
                        let src = &k[t * kv_dim + hh * hd..t * kv_dim + hh * hd + hd];
                        let dst = &mut kc[(hh * max_seq + start + t) * hd..(hh * max_seq + start + t + 1) * hd];
                        rope_pair(src, dst, &self.cos, &self.sin, start + t, half);
                    }
                }
            }
            {
                let vc = &mut cache.v[li];
                for t in 0..t_len {
                    for hh in 0..n_kv {
                        let src = &v[t * kv_dim + hh * hd..t * kv_dim + hh * hd + hd];
                        let dst = &mut vc[(hh * max_seq + start + t) * hd..(hh * max_seq + start + t + 1) * hd];
                        dst.copy_from_slice(src);
                    }
                }
            }

            let s_len = start + t_len;
            let kc = &cache.k[li];
            let vc = &cache.v[li];
            let mut attn = vec![0.0f32; t_len * d];
            let mut scores = vec![0.0f32; s_len];
            for hh in 0..n_heads {
                let kvh = hh / repeats;
                let base = kvh * max_seq * hd;
                for ti in 0..t_len {
                    let qv = &qh[(hh * t_len + ti) * hd..(hh * t_len + ti + 1) * hd];
                    let max_s = start + ti + 1; // nhân quả: chỉ thấy tới vị trí hiện tại
                    let mut max_sc = f32::NEG_INFINITY;
                    for s in 0..max_s {
                        let kv = &kc[base + s * hd..base + s * hd + hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qv[i] * kv[i];
                        }
                        let sc = dot * inv_sqrt_hd;
                        scores[s] = sc;
                        if sc > max_sc {
                            max_sc = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in 0..max_s {
                        let e = (scores[s] - max_sc).exp();
                        scores[s] = e;
                        sum += e;
                    }
                    let inv_sum = 1.0 / sum;
                    let outrow = &mut attn[ti * d + hh * hd..ti * d + hh * hd + hd];
                    for s in 0..max_s {
                        let wgt = scores[s] * inv_sum;
                        let vv = &vc[base + s * hd..base + s * hd + hd];
                        for i in 0..hd {
                            outrow[i] += wgt * vv[i];
                        }
                    }
                }
            }
            let o = layer.wo.forward(&attn, t_len);
            for i in 0..t_len * d {
                x[i] += o[i];
            }

            // ---- SwiGLU ----
            let xn2 = rmsnorm_rows(&x, &layer.ffn_norm, cfg.eps, t_len, d);
            let gate = layer.w_gate.forward(&xn2, t_len);
            let up = layer.w_up.forward(&xn2, t_len);
            let mut act = vec![0.0f32; gate.len()];
            for i in 0..gate.len() {
                let s = sigmoid_f(gate[i]);
                act[i] = gate[i] * s * up[i];
            }
            let down = layer.w_down.forward(&act, t_len);
            for i in 0..t_len * d {
                x[i] += down[i];
            }
        }
        cache.len = start + t_len;

        let xf = rmsnorm_rows(&x, &self.w.norm_f, cfg.eps, t_len, d);
        match &self.w.lm_head {
            Some(lm) => lm.forward(&xf, t_len),
            None => {
                let v = cfg.vocab_size;
                let mut out = vec![0.0f32; t_len * v];
                for ti in 0..t_len {
                    let xr = &xf[ti * d..(ti + 1) * d];
                    for j in 0..v {
                        let erow = &self.w.tok_emb[j * d..(j + 1) * d];
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += xr[i] * erow[i];
                        }
                        out[ti * v + j] = dot;
                    }
                }
                out
            }
        }
    }

    /// Sinh thêm tối đa `max_new` token dùng KV cache (prompt nạp 1 lần, mỗi token mới chỉ tính 1 vị trí).
    pub fn generate(&self, prompt: &[u32], max_new: usize, temperature: f32, top_k: usize, seed: u64) -> Vec<u32> {
        if prompt.is_empty() {
            return Vec::new();
        }
        let v = self.cfg.vocab_size;
        let mut cache = self.new_cache();
        let mut ids: Vec<u32> = prompt.to_vec();
        let max_prompt = self.cfg.max_seq.min(ids.len());
        let prefill = &ids[ids.len() - max_prompt..];
        let mut logits = self.forward_logits(prefill, &mut cache);
        let mut rows = prefill.len();
        let mut rng = Rng::new(seed);
        for _ in 0..max_new {
            if cache.len >= self.cfg.max_seq {
                break;
            }
            let next = {
                let row = &logits[(rows - 1) * v..rows * v];
                sample_token(row, temperature, top_k, &mut rng)
            };
            ids.push(next);
            if next == EOS_ID {
                break;
            }
            logits = self.forward_logits(&[next], &mut cache);
            rows = 1;
        }
        ids
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32, rows: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * c..(r + 1) * c];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / c as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for j in 0..c {
            out[r * c + j] = row[j] * inv * w[j];
        }
    }
    out
}

#[inline]
fn rope_pair(src: &[f32], dst: &mut [f32], cos: &[f32], sin: &[f32], pos: usize, half: usize) {
    let c = &cos[pos * half..(pos + 1) * half];
    let s = &sin[pos * half..(pos + 1) * half];
    for i in 0..half {
        let x1 = src[i];
        let x2 = src[i + half];
        dst[i] = x1 * c[i] - x2 * s[i];
        dst[i + half] = x2 * c[i] + x1 * s[i];
    }
}

#[inline]
fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
