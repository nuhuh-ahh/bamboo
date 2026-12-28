//! Demo `bamboo-vlm`: huấn luyện ViT nhỏ phân loại 3 loại hoa văn tổng hợp (sọc ngang / sọc dọc / bàn cờ)
//! rồi in loss + độ chính xác train/test. Toàn bộ chạy bằng Rust thuần trên CPU.
//!   bamboo-vlm [--steps 120] [--batch 16] [--lr 0.01]

use bamboo_vlm::{train_pattern_demo, VitConfig};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str, default: &str| -> String {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
    };
    let steps: usize = flag("--steps", "120").parse().unwrap_or(120);
    let batch: usize = flag("--batch", "16").parse().unwrap_or(16);
    let lr: f32 = flag("--lr", "0.01").parse().unwrap_or(0.01);
    let cfg = VitConfig::small();
    println!(
        "ViT nhỏ: ảnh {}×{}×{} · patch {} ({} mảnh, mỗi mảnh {} số) · dim {} · {} block · {} head · lớp {} · proj_dim {}",
        cfg.image_size,
        cfg.image_size,
        cfg.channels,
        cfg.patch_size,
        cfg.n_patches(),
        cfg.patch_dim(),
        cfg.dim,
        cfg.depth,
        cfg.heads,
        cfg.num_classes,
        cfg.proj_dim
    );
    let r = train_pattern_demo(cfg, steps, batch, lr, 42);
    println!(
        "Xong {} bước (batch {}, lr {}) trong {:.1} s | loss {:.4} → {:.4} | acc train {:.1}% · acc test {:.1}%",
        r.steps,
        batch,
        lr,
        r.secs,
        r.first_loss,
        r.last_loss,
        r.train_acc * 100.0,
        r.test_acc * 100.0
    );
}
