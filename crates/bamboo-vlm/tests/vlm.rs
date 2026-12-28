//! Kiểm tra `bamboo-vlm`: patchify, hình dạng đầu ra (logits + projector), grad-check toàn bộ tham số
//! của một ViT tí hon, và demo học phân loại hoa văn tổng hợp đạt độ chính xác cao.

use bamboo_tensor::{grad_check, Tape};
use bamboo_vlm::{forward, param_specs, patchify, train_pattern_demo, VitConfig, VitWeights};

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

fn tiny_cfg() -> VitConfig {
    VitConfig { image_size: 8, patch_size: 4, channels: 3, dim: 8, depth: 1, heads: 2, mlp_dim: 16, num_classes: 3, proj_dim: 6, eps: 1e-5 }
}

#[test]
fn patchify_dung_thu_tu_kenh_hanh_cot() {
    // 1 ảnh 1 kênh 2×2, patch 1 → 4 mảnh, mỗi mảnh 1 số
    let img = vec![1.0f32, 2.0, 3.0, 4.0];
    assert_eq!(patchify(&img, 1, 1, 2, 2, 1), vec![1.0, 2.0, 3.0, 4.0]);
    // 1 ảnh 3 kênh 4×4, patch 2 → 4 mảnh, mỗi mảnh 3·4 = 12 số
    let mut img3 = vec![0.0f32; 3 * 16];
    for ch in 0..3 {
        for y in 0..4 {
            for x in 0..4 {
                img3[(ch * 4 + y) * 4 + x] = (ch * 100 + y * 10 + x) as f32;
            }
        }
    }
    let p = patchify(&img3, 1, 3, 4, 4, 2);
    assert_eq!(p.len(), 4 * 12);
    // mảnh đầu (góc trên trái): kênh 0 [0,1,10,11], kênh 1 [100,101,110,111], kênh 2 [200,201,210,211]
    let expect_first = [0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0, 200.0, 201.0, 210.0, 211.0];
    assert_eq!(&p[..12], &expect_first);
    // mảnh thứ 2 (góc trên phải): x = 2,3
    assert_eq!(&p[12..16], &[2.0, 3.0, 12.0, 13.0]);
    // mảnh thứ 3 (góc dưới trái): y = 2,3 → bắt đầu tại index 24
    assert_eq!(&p[24..28], &[20.0, 21.0, 30.0, 31.0]);
}

#[test]
fn forward_va_projector_dung_shape_huu_han() {
    let cfg = tiny_cfg();
    let mut tape = Tape::new();
    let m = bamboo_vlm::VitModel::new(&mut tape, cfg.clone(), 1);
    let (imgs, _) = bamboo_vlm::make_pattern_dataset(3, cfg.image_size, cfg.image_size, 7);
    let patches = patchify(&imgs, 3, 3, cfg.image_size, cfg.image_size, cfg.patch_size);
    let pt = tape.leaf(&[3, cfg.n_patches(), cfg.patch_dim()], patches);
    let (logits, proj) = m.forward(&mut tape, pt, 3);
    assert_eq!(tape.shape(logits), &[3, cfg.num_classes]);
    assert_eq!(tape.shape(proj), &[3, cfg.proj_dim]);
    assert!(tape.data(logits).iter().all(|v| v.is_finite()));
    assert!(tape.data(proj).iter().all(|v| v.is_finite()));
    assert!(m.param_count(&tape) > 0);
}

#[test]
fn grad_check_toan_bo_tham_so_vit_nho() {
    let cfg = tiny_cfg();
    let specs = param_specs(&cfg);
    let mut rng = Lcg::new(5);
    let inputs: Vec<(&[usize], Vec<f32>)> = specs
        .iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = if name.ends_with("_b") {
                (0..n).map(|_| 0.1 * rng.f32()).collect()
            } else if name.ends_with("ln1_w") || name.ends_with("ln2_w") || name == "norm_w" {
                (0..n).map(|_| 1.0 + 0.1 * rng.f32()).collect()
            } else {
                (0..n).map(|_| 0.4 * rng.f32()).collect()
            };
            (shape.as_slice(), data)
        })
        .collect();
    let (imgs, _) = bamboo_vlm::make_pattern_dataset(2, cfg.image_size, cfg.image_size, 3);
    let patches = patchify(&imgs, 2, 3, cfg.image_size, cfg.image_size, cfg.patch_size);
    let p = cfg.n_patches();
    let dp = cfg.patch_dim();
    let cfg2 = cfg.clone();
    let res = grad_check(
        &inputs,
        |t, h| {
            let w = VitWeights::from_handles(&cfg2, h);
            let pt = t.leaf(&[2, p, dp], patches.clone());
            let (logits, proj) = forward(t, &cfg2, &w, pt, 2);
            let ce = t.cross_entropy(logits, &[0u32, 2]);
            let pp = t.mul(proj, proj);
            let pr = t.mean_all(pp);
            let pr = t.scale(pr, 0.1);
            t.add(ce, pr)
        },
        1e-3,
        3e-2,
    );
    if let Err(e) = res {
        panic!("grad-check ViT thất bại: {}", e);
    }
}

#[test]
fn hoc_phan_loai_hoa_van_tong_hop() {
    let r = train_pattern_demo(VitConfig::small(), 140, 16, 0.01, 42);
    assert!(r.last_loss < r.first_loss * 0.5, "loss không giảm đủ: {} → {}", r.first_loss, r.last_loss);
    assert!(r.train_acc >= 0.95, "acc train thấp: {}", r.train_acc);
    assert!(r.test_acc >= 0.85, "acc test thấp: {} (loss cuối {})", r.test_acc, r.last_loss);
}
