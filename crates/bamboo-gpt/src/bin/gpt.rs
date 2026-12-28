//! CLI cho `bamboo-gpt`:
//!   bamboo-gpt train <tok.tok> <out.bin> <corpus1.txt> [corpus2.txt ...] [--steps N] [--batch B] [--seq S]
//!                    [--dim D] [--layers L] [--heads H] [--kv-heads K] [--hidden H] [--lr LR]
//!                    [--max-seq M] [--seed S] [--log N] [--sample "câu mồi"]
//!   bamboo-gpt generate <model.bin> <tok.tok> "<prompt>" [--max N] [--temp T] [--top-k K] [--seed S]

use std::env;
use std::fs;
use std::path::Path;

use bamboo_gpt::{train, GptConfig, GptModel, TrainConfig};
use bamboo_tensor::Tape;
use bamboo_tok::BpeTokenizer;

fn usage() {
    eprintln!("Cách dùng:");
    eprintln!("  bamboo-gpt train <tok.tok> <out.bin> <corpus.txt> [...] [--steps 300] [--batch 4] [--seq 64] [--dim 64] [--layers 2] [--heads 4] [--kv-heads 2] [--hidden 176] [--lr 0.003] [--max-seq 128] [--seed 42] [--log 25] [--sample \"Hôm nay\"]");
    eprintln!("  bamboo-gpt generate <model.bin> <tok.tok> \"<prompt>\" [--max 60] [--temp 0.8] [--top-k 40] [--seed 7]");
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn flag_f32(args: &[String], name: &str, default: f32) -> f32 {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn flag_usize(args: &[String], name: &str, default: usize) -> usize {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn flag_u64(args: &[String], name: &str, default: u64) -> u64 {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "train" => cmd_train(&args[1..]),
        "generate" | "gen" => cmd_generate(&args[1..]),
        _ => usage(),
    }
}

fn cmd_train(args: &[String]) {
    // tham số vị trí: tok, out, corpus...
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
            continue;
        }
        pos.push(args[i].clone());
        i += 1;
    }
    if pos.len() < 3 {
        usage();
        std::process::exit(2);
    }
    let tok = match BpeTokenizer::load(Path::new(&pos[0])) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Lỗi nạp tokenizer: {}", e);
            std::process::exit(1);
        }
    };
    let out_path = Path::new(&pos[1]).to_path_buf();
    let mut tokens: Vec<u32> = Vec::new();
    for p in &pos[2..] {
        match fs::read_to_string(p) {
            Ok(text) => {
                let ids = tok.encode(&text);
                tokens.extend_from_slice(&ids);
                tokens.push(bamboo_gpt::EOS_ID); // ngăn cách tài liệu
            }
            Err(e) => {
                eprintln!("Không đọc được {}: {}", p, e);
                std::process::exit(1);
            }
        }
    }
    println!("Corpus: {} token (vocab tokenizer = {})", tokens.len(), tok.vocab_size());

    let dim = flag_usize(args, "--dim", 64);
    let layers = flag_usize(args, "--layers", 2);
    let heads = flag_usize(args, "--heads", 4);
    let kv_heads = flag_usize(args, "--kv-heads", 2);
    let hidden = flag_usize(args, "--hidden", ((8 * dim / 3 + 15) / 16) * 16);
    let seq = flag_usize(args, "--seq", 64);
    let cfg = GptConfig {
        vocab_size: tok.vocab_size(),
        dim,
        n_layers: layers,
        n_heads: heads,
        n_kv_heads: kv_heads,
        hidden_dim: hidden,
        max_seq: flag_usize(args, "--max-seq", 128).max(seq),
        rope_theta: 10000.0,
        eps: 1e-5,
        tie_embeddings: true,
    };

    let mut tape = Tape::new();
    let model = GptModel::new(&mut tape, cfg.clone(), flag_u64(args, "--seed", 42));
    println!(
        "Model: dim={} layers={} heads={}/{} hidden={} max_seq={} | {} tham số",
        cfg.dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.hidden_dim,
        cfg.max_seq,
        model.param_count(&tape)
    );

    let tcfg = TrainConfig {
        steps: flag_usize(args, "--steps", 300),
        batch_size: flag_usize(args, "--batch", 4),
        seq_len: seq,
        lr: flag_f32(args, "--lr", 0.003),
        min_lr: flag_f32(args, "--lr", 0.003) * 0.1,
        warmup: flag_usize(args, "--warmup", 20),
        weight_decay: 0.01,
        grad_clip: 1.0,
        log_every: flag_usize(args, "--log", 25),
        seed: flag_u64(args, "--seed", 42) ^ 0xABCD,
        quiet: false,
    };

    let report = match train(&model, &mut tape, &tokens, &tcfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Lỗi huấn luyện: {}", e);
            std::process::exit(1);
        }
    };
    let first = report.losses.first().copied().unwrap_or(f32::NAN);
    let last = report.losses.last().copied().unwrap_or(f32::NAN);
    println!(
        "Xong {} bước | loss {:.4} → {:.4} | {} token | {:.1}s ({:.0} tok/s)",
        report.losses.len(),
        first,
        last,
        report.tokens_seen,
        report.secs,
        report.tokens_seen as f64 / report.secs.max(1e-9)
    );

    if let Err(e) = model.save(&tape, &out_path) {
        eprintln!("Không lưu được model: {}", e);
        std::process::exit(1);
    }
    println!("Đã lưu model → {}", out_path.display());

    // Sinh thử vài chữ để nghe giọng model
    let prompt = flag(args, "--sample").unwrap_or_else(|| "Hôm nay".to_string());
    let ids = tok.encode(&prompt);
    let base = tape.mark();
    let out = model.generate_ids(&mut tape, &ids, 48, 0.8, 40, 7);
    tape.rewind(base);
    println!("── mẫu (prompt: \"{}\") ──", prompt);
    println!("{}", tok.decode(&out));
}

fn cmd_generate(args: &[String]) {
    if args.len() < 3 {
        usage();
        std::process::exit(2);
    }
    let tok = match BpeTokenizer::load(Path::new(&args[1])) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Lỗi nạp tokenizer: {}", e);
            std::process::exit(1);
        }
    };
    let mut tape = Tape::new();
    let model = match GptModel::load(&mut tape, Path::new(&args[0])) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Lỗi nạp model: {}", e);
            std::process::exit(1);
        }
    };
    let prompt = args[2].clone();
    let max_new = flag_usize(args, "--max", 60);
    let temp = flag_f32(args, "--temp", 0.8);
    let top_k = flag_usize(args, "--top-k", 40);
    let seed = flag_u64(args, "--seed", 7);
    let ids = tok.encode(&prompt);
    let out = model.generate_ids(&mut tape, &ids, max_new, temp, top_k, seed);
    print!("{}", tok.decode(&out));
    println!();
}
