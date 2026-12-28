//! Kiểm tra `bamboo-engine`: KV cache khớp forward đầy đủ, lượng tử Q8/Q4 gần f32 & nhỏ hơn nhiều,
//! nạp model từ tệp, sinh chữ đúng giới hạn, safetensors từ model.

use bamboo_engine::{InferModel, QuantMode, SafeTensors};
use bamboo_gpt::{GptConfig, GptModel};
use bamboo_tensor::Tape;

fn tiny_cfg() -> GptConfig {
    GptConfig {
        vocab_size: 32,
        dim: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        hidden_dim: 24,
        max_seq: 24,
        rope_theta: 10000.0,
        eps: 1e-5,
        tie_embeddings: false,
    }
}

#[test]
fn kv_cache_khop_forward_day_du_va_sinh_greedy() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let m = GptModel::new(&mut tape, cfg.clone(), 5);
    let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];
    let full = m.forward(&mut tape, &tokens);
    let full_data = tape.data(full).to_vec();

    let eng = InferModel::from_gpt(&tape, &m, QuantMode::None);
    let mut cache = eng.new_cache();
    // nạp khúc: 5 token đầu, rồi từng token một, rồi 5 token cuối
    let mut logits_all: Vec<f32> = Vec::new();
    logits_all.extend(eng.forward_logits(&tokens[..5], &mut cache));
    for i in 5..7 {
        logits_all.extend(eng.forward_logits(&tokens[i..i + 1], &mut cache));
    }
    logits_all.extend(eng.forward_logits(&tokens[7..], &mut cache));
    assert_eq!(logits_all.len(), full_data.len());
    let max_diff = full_data.iter().zip(logits_all.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "KV cache lệch forward đầy đủ: {}", max_diff);
    assert_eq!(cache.len, tokens.len());

    // sinh greedy bằng KV cache phải khớp bản không cache của bamboo-gpt
    let prompt = [1u32, 2, 3];
    let g_ref = m.generate_ids(&mut tape, &prompt, 10, 0.0, 0, 11);
    let g_eng = eng.generate(&prompt, 10, 0.0, 0, 11);
    assert_eq!(g_eng, g_ref, "sinh greedy bằng KV cache phải khớp bản không cache");
}

#[test]
fn luong_tu_hoa_q8_q4_gan_voi_f32_va_nho_hon_nhieu() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let m = GptModel::new(&mut tape, cfg.clone(), 7);
    let tokens = [1u32, 7, 2, 9, 4, 4, 8, 0, 3, 6];
    let f32m = InferModel::from_gpt(&tape, &m, QuantMode::None);
    let q8m = InferModel::from_gpt(&tape, &m, QuantMode::Q8);
    let q4m = InferModel::from_gpt(&tape, &m, QuantMode::Q4);
    let mut c1 = f32m.new_cache();
    let mut c2 = q8m.new_cache();
    let mut c3 = q4m.new_cache();
    let l0 = f32m.forward_logits(&tokens, &mut c1);
    let l8 = q8m.forward_logits(&tokens, &mut c2);
    let l4 = q4m.forward_logits(&tokens, &mut c3);
    let mag = l0.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
    let diff8 = l0.iter().zip(l8.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let diff4 = l0.iter().zip(l4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff8 / mag < 0.08, "Q8 lệch tương đối {} (max diff {})", diff8 / mag, diff8);
    assert!(diff4 / mag < 0.35, "Q4 lệch tương đối {} (max diff {})", diff4 / mag, diff4);
    // RAM: Q8 nhỏ hơn f32, Q4 nhỏ hơn Q8 (với model tí hon, bảng embedding giữ f32 nên mức tiết kiệm
    // tổng thể ít hơn mức 3,6×/6,4× của riêng các ma trận transformer — xem unit test trong quant.rs)
    assert!(q8m.weights_bytes() < f32m.weights_bytes(), "Q8 bytes {} vs f32 {}", q8m.weights_bytes(), f32m.weights_bytes());
    assert!(q4m.weights_bytes() < q8m.weights_bytes(), "Q4 bytes {} vs Q8 {}", q4m.weights_bytes(), q8m.weights_bytes());
}

#[test]
fn luu_nap_infer_model_va_gioi_han_do_dai() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let m = GptModel::new(&mut tape, cfg.clone(), 9);
    let path = std::env::temp_dir().join(format!("bamboo_engine_test_{}.bin", std::process::id()));
    m.save(&tape, &path).expect("lưu được");
    let eng = InferModel::load(&path, QuantMode::Q8).expect("nạp được");
    std::fs::remove_file(&path).ok();
    assert_eq!(eng.cfg.vocab_size, cfg.vocab_size);
    assert_eq!(eng.quant, QuantMode::Q8);

    // prompt ngắn: sinh thêm đúng max_new token (vocab nhỏ nên không gặp EOS)
    let out = eng.generate(&[1, 2, 3], 8, 0.0, 0, 1);
    assert_eq!(out.len(), 3 + 8);
    // prompt dài hơn max_seq: cắt còn max_seq, cửa sổ đầy nên dừng, không panic
    let long_prompt: Vec<u32> = (0..40).map(|i| (i % 30) as u32).collect();
    let out2 = eng.generate(&long_prompt, 5, 0.0, 0, 1);
    assert_eq!(out2.len(), 40);
    // prompt rỗng
    assert!(eng.generate(&[], 5, 0.0, 0, 1).is_empty());
}

#[test]
fn safetensors_tu_model_va_doc_lai() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let m = GptModel::new(&mut tape, cfg.clone(), 3);
    let specs = bamboo_gpt::param_specs(&cfg);
    let handles = m.w.handles();
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = specs
        .iter()
        .zip(handles.iter())
        .map(|((n, s), &h)| (n.clone(), s.clone(), tape.data(h).to_vec()))
        .collect();
    let bytes = SafeTensors::to_bytes(&tensors);
    let st = SafeTensors::from_bytes(bytes).expect("đọc được");
    assert_eq!(st.len(), tensors.len());
    let expect = tensors.iter().find(|t| t.0 == "tok_emb").unwrap();
    assert_eq!(st.get_f32("tok_emb").unwrap(), expect.2);
    assert!(st.get("l0.wq").is_some());
    assert_eq!(st.get("l0.wq").unwrap().shape, vec![16, 16]);
}

/// Test với model Qwen2.5-0.5B-Instruct thật trên máy (chỉ chạy khi đặt BAMBOO_TEST_QWEN=1 vì nạp ~10 giây).
#[test]
fn qwen_that_tra_loi_dung_khi_bat_bien_moi_truong() {
    if std::env::var("BAMBOO_TEST_QWEN").ok().as_deref() != Some("1") {
        eprintln!("bỏ qua test Qwen thật (đặt BAMBOO_TEST_QWEN=1 để chạy)");
        return;
    }
    let dir = std::path::PathBuf::from(std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA")).join("BAMBOO/models/qwen2.5-0.5b-instruct");
    let tok = bamboo_tok::HfTokenizer::load(&dir).expect("nạp tokenizer Qwen");
    let model = InferModel::load_hf_dir(&dir, QuantMode::Q8).expect("nạp model Qwen q8");
    assert_eq!(model.cfg.n_layers, 24);
    let ids = tok.encode_special(&bamboo_engine::chatml_prompt("Bạn là trợ lý trả lời ngắn gọn.", "Thủ đô của Việt Nam là gì?"));
    let out = model.generate_stop(&ids, 24, 0.0, 0, 7, &bamboo_engine::QWEN_STOP);
    let reply = tok.decode(&out[ids.len()..]);
    assert!(reply.to_lowercase().contains("hà nội"), "câu trả lời lạ: {}", reply);
    eprintln!("Qwen trả lời: {}", reply.trim());
}
