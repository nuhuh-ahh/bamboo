//! Nạp trọng số **HuggingFace** (`config.json` + `model.safetensors`) kiến trúc **Qwen2/Qwen2.5/Llama**
//! vào [`InferModel`] (lượng tử hoá khi nạp, zero-copy safetensors).
//!
//! Hỗ trợ: RMSNorm, RoPE, GQA, SwiGLU, `tie_word_embeddings`, bias QKV kiểu Qwen2 (tuỳ chọn).

use std::fs;
use std::path::Path;

use bamboo_gpt::GptConfig;

use crate::infer::{InferLayer, InferModel, InferWeights, Linear, QuantMode};
use crate::safetensors::{parse_json, SafeTensors};

/// Token dừng chuẩn của Qwen2.5-Instruct (`<|im_end|>`, `<|endoftext|>`).
pub const QWEN_STOP: [u32; 2] = [151645, 151643];

/// Dựng prompt ChatML cho Qwen2.5-Instruct.
pub fn chatml_prompt(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", system, user)
}

/// Nạp model HuggingFace từ thư mục `dir` (cần `config.json`, `model.safetensors`).
pub fn load_hf_model(dir: &Path, quant: QuantMode) -> Result<InferModel, String> {
    let cfg_path = dir.join("config.json");
    let cfg_text = fs::read_to_string(&cfg_path).map_err(|e| format!("không đọc được {}: {}", cfg_path.display(), e))?;
    let cfg_json = parse_json(&cfg_text)?;
    let arch = cfg_json
        .get("architectures")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if !(arch.starts_with("Qwen2") || arch.starts_with("Llama")) {
        return Err(format!("kiến trúc '{}' chưa hỗ trợ (chỉ Qwen2/Qwen2.5/Llama)", arch));
    }
    let get_u = |k: &str| cfg_json.get(k).and_then(|v| v.as_u64()).map(|x| x as usize);
    let get_f = |k: &str| cfg_json.get(k).and_then(|v| v.as_f64()).map(|x| x as f32);
    let dim = get_u("hidden_size").ok_or("config.json thiếu hidden_size")?;
    let n_layers = get_u("num_hidden_layers").ok_or("config.json thiếu num_hidden_layers")?;
    let n_heads = get_u("num_attention_heads").ok_or("config.json thiếu num_attention_heads")?;
    let n_kv = get_u("num_key_value_heads").unwrap_or(n_heads);
    let hidden = get_u("intermediate_size").ok_or("config.json thiếu intermediate_size")?;
    let vocab = get_u("vocab_size").ok_or("config.json thiếu vocab_size")?;
    let max_pos = get_u("max_position_embeddings").unwrap_or(2048);
    let rope_theta = get_f("rope_theta").unwrap_or(10000.0);
    let eps = get_f("rms_norm_eps").unwrap_or(1e-5);
    let tie = cfg_json.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false);
    let cfg = GptConfig {
        vocab_size: vocab,
        dim,
        n_layers,
        n_heads,
        n_kv_heads: n_kv,
        hidden_dim: hidden,
        max_seq: max_pos.min(4096),
        rope_theta,
        eps,
        tie_embeddings: tie,
    };
    cfg.validate();

    let st_path = dir.join("model.safetensors");
    let st = SafeTensors::from_file(&st_path)?;
    let d = cfg.dim;
    let kv = cfg.kv_dim();
    let v = cfg.vocab_size;

    let emb = st.get_f32("model.embed_tokens.weight")?;
    if emb.len() != v * d {
        return Err(format!("embed_tokens: {} phần tử, cần {}×{} = {}", emb.len(), v, d, v * d));
    }
    let tok_emb = Linear::from_rows(v, d, &emb, None, quant);
    drop(emb);

    let has_bias = st.get("model.layers.0.self_attn.q_proj.bias").is_some();
    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let p = |name: &str| format!("model.layers.{}.{}", i, name);
        let attn_norm = st.get_f32(&p("input_layernorm.weight"))?;
        let wq = {
            let w = st.get_f32(&p("self_attn.q_proj.weight"))?;
            let b = if has_bias { Some(st.get_f32(&p("self_attn.q_proj.bias"))?) } else { None };
            Linear::from_rows(d, d, &w, b, quant)
        };
        let wk = {
            let w = st.get_f32(&p("self_attn.k_proj.weight"))?;
            let b = if has_bias { Some(st.get_f32(&p("self_attn.k_proj.bias"))?) } else { None };
            Linear::from_rows(kv, d, &w, b, quant)
        };
        let wv = {
            let w = st.get_f32(&p("self_attn.v_proj.weight"))?;
            let b = if has_bias { Some(st.get_f32(&p("self_attn.v_proj.bias"))?) } else { None };
            Linear::from_rows(kv, d, &w, b, quant)
        };
        let wo = {
            let w = st.get_f32(&p("self_attn.o_proj.weight"))?;
            Linear::from_rows(d, d, &w, None, quant)
        };
        let ffn_norm = st.get_f32(&p("post_attention_layernorm.weight"))?;
        let w_gate = {
            let w = st.get_f32(&p("mlp.gate_proj.weight"))?;
            Linear::from_rows(hidden, d, &w, None, quant)
        };
        let w_up = {
            let w = st.get_f32(&p("mlp.up_proj.weight"))?;
            Linear::from_rows(hidden, d, &w, None, quant)
        };
        let w_down = {
            let w = st.get_f32(&p("mlp.down_proj.weight"))?;
            Linear::from_rows(d, hidden, &w, None, quant)
        };
        layers.push(InferLayer { attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down });
    }

    let norm_f = st.get_f32("model.norm.weight")?;
    // lm_head: chỉ nạp riêng khi KHÔNG buộc chung trọng số; buộc chung thì dùng luôn tok_emb (tiết kiệm RAM).
    let lm_head = if !tie && st.get("lm_head.weight").is_some() {
        let w = st.get_f32("lm_head.weight")?;
        Some(Linear::from_rows(v, d, &w, None, quant))
    } else {
        None
    };
    drop(st);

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

    Ok(InferModel { cfg, quant, w: InferWeights { tok_emb, layers, norm_f, lm_head }, cos, sin })
}
