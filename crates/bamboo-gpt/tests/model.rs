//! Kiểm tra `bamboo-gpt`: forward, mặt nạ nhân quả, grad-check toàn bộ model nhỏ, học thuộc + sinh chữ, lưu/nạp.

use bamboo_gpt::{forward, param_specs, rope_tables, train, GptConfig, GptModel, GptWeights, TrainConfig};
use bamboo_tensor::{grad_check, Tape};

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

fn tiny_cfg() -> GptConfig {
    GptConfig {
        vocab_size: 32,
        dim: 16,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        hidden_dim: 24,
        max_seq: 16,
        rope_theta: 10000.0,
        eps: 1e-5,
        tie_embeddings: false,
    }
}

#[test]
fn forward_dung_shape_va_huu_han() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let model = GptModel::new(&mut tape, cfg.clone(), 1);
    let tokens = [1u32, 5, 3, 9, 2];
    let logits = model.forward(&mut tape, &tokens);
    assert_eq!(tape.shape(logits), &[5, cfg.vocab_size]);
    assert!(tape.data(logits).iter().all(|v| v.is_finite()), "logits phải hữu hạn");
    assert!(model.param_count(&tape) > 0);

    // tie_embeddings = true cũng chạy được
    let mut cfg2 = cfg.clone();
    cfg2.tie_embeddings = true;
    let mut tape2 = Tape::new();
    let m2 = GptModel::new(&mut tape2, cfg2.clone(), 1);
    let l2 = m2.forward(&mut tape2, &tokens);
    assert_eq!(tape2.shape(l2), &[5, cfg2.vocab_size]);
    assert!(tape2.data(l2).iter().all(|v| v.is_finite()));
}

#[test]
fn nhan_qua_khong_nhin_tuong_lai() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let model = GptModel::new(&mut tape, cfg.clone(), 2);
    let a = [1u32, 2, 3, 4, 5];
    let b = [1u32, 2, 3, 9, 9]; // khác ở vị trí 3, 4
    let la = model.forward(&mut tape, &a);
    let lb = model.forward(&mut tape, &b);
    let v = cfg.vocab_size;
    let da = tape.data(la);
    let db = tape.data(lb);
    for row in 0..3 {
        for j in 0..v {
            let x = da[row * v + j];
            let y = db[row * v + j];
            assert!((x - y).abs() < 1e-4, "logit hàng {} cột {} phụ thuộc tương lai: {} vs {}", row, j, x, y);
        }
    }
    // còn hàng 4 (thấy token 9 thay vì 4) phải khác
    let diff: f32 = (0..v).map(|j| (da[4 * v + j] - db[4 * v + j]).abs()).sum();
    assert!(diff > 1e-3, "hàng cuối phải khác khi token khác");
}

#[test]
fn grad_check_toan_bo_mo_hinh_nho() {
    let cfg = GptConfig {
        vocab_size: 11,
        dim: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        hidden_dim: 12,
        max_seq: 8,
        rope_theta: 10000.0,
        eps: 1e-5,
        tie_embeddings: false,
    };
    let specs = param_specs(&cfg);
    let mut rng = Lcg::new(5);
    let shapes: Vec<Vec<usize>> = specs.iter().map(|(_, s)| s.clone()).collect();
    let inputs: Vec<(&[usize], Vec<f32>)> = specs
        .iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = if name.ends_with("norm") {
                (0..n).map(|_| 1.0 + 0.1 * rng.f32()).collect()
            } else {
                (0..n).map(|_| 0.4 * rng.f32()).collect()
            };
            (shape.as_slice(), data)
        })
        .collect();
    let tokens = [1u32, 4, 2, 7];
    let targets = [4u32, 2, 7, 3];
    let cfg2 = cfg.clone();
    let res = grad_check(
        &inputs,
        |t, h| {
            let w = GptWeights::from_handles(&cfg2, h);
            let (cos, sin) = rope_tables(t, &cfg2);
            let logits = forward(t, &cfg2, &w, &tokens, cos, sin);
            t.cross_entropy(logits, &targets)
        },
        1e-3,
        3e-2,
    );
    if let Err(e) = res {
        panic!("grad-check toàn model thất bại: {}", e);
    }
    let _ = shapes;
}

#[test]
fn hoc_thuoc_chuoi_ngan_va_sinh_dung_tiep() {
    let cfg = GptConfig {
        vocab_size: 32,
        dim: 32,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        hidden_dim: 48,
        max_seq: 16,
        rope_theta: 10000.0,
        eps: 1e-5,
        tie_embeddings: true,
    };
    let pattern = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut tokens: Vec<u32> = Vec::new();
    for _ in 0..10 {
        tokens.extend_from_slice(&pattern);
    }
    let mut tape = Tape::new();
    let model = GptModel::new(&mut tape, cfg, 3);
    let tcfg = TrainConfig {
        steps: 400,
        batch_size: 8,
        seq_len: 8,
        lr: 0.01,
        min_lr: 0.001,
        warmup: 20,
        weight_decay: 0.0,
        grad_clip: 1.0,
        log_every: 0,
        seed: 1,
        quiet: true,
    };
    let report = train(&model, &mut tape, &tokens, &tcfg).expect("train được");
    let first = report.losses.first().copied().unwrap();
    let last = report.losses.last().copied().unwrap();
    assert!(last < 0.05, "chưa học thuộc chuỗi: loss {} → {}", first, last);

    // Greedy: "1 2 3" phải nối tiếp "4 5 6 7 8"
    let out = model.generate_ids(&mut tape, &[1, 2, 3], 5, 0.0, 0, 7);
    assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8], "sinh tiếp sai (loss cuối {})", last);
}

#[test]
fn luu_va_nap_model_giong_het() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let model = GptModel::new(&mut tape, cfg.clone(), 9);
    let tokens = [3u32, 1, 4, 1, 5];
    let l1 = model.forward(&mut tape, &tokens);
    let d1 = tape.data(l1).to_vec();

    let path = std::env::temp_dir().join(format!("bamboo_gpt_test_{}.bin", std::process::id()));
    model.save(&tape, &path).expect("lưu được");

    let mut tape2 = Tape::new();
    let loaded = GptModel::load(&mut tape2, &path).expect("nạp được");
    std::fs::remove_file(&path).ok();
    assert_eq!(loaded.cfg.vocab_size, cfg.vocab_size);
    assert_eq!(loaded.cfg.n_layers, cfg.n_layers);
    assert_eq!(loaded.cfg.tie_embeddings, cfg.tie_embeddings);
    let l2 = loaded.forward(&mut tape2, &tokens);
    let d2 = tape2.data(l2);
    assert_eq!(d1.len(), d2.len());
    let max_diff = d1.iter().zip(d2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6, "logits sau khi nạp lệch {} so với trước khi lưu", max_diff);
}
