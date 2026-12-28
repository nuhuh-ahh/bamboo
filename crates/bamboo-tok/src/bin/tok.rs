//! CLI nhỏ cho `bamboo-tok`:
//!   bamboo-tok train <vocab_size> <out.tok> <input1.txt> [input2.txt ...]
//!   bamboo-tok check <tok_file> <text_file>   (kiểm tra round-trip + thống kê nén + tốc độ)

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use bamboo_tok::BpeTokenizer;

fn usage() {
    eprintln!("Cách dùng:");
    eprintln!("  bamboo-tok train <vocab_size> <out.tok> <input1.txt> [input2.txt ...]");
    eprintln!("  bamboo-tok check <tok_file> <text_file>");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("train") => cmd_train(&args[1..]),
        Some("check") => cmd_check(&args[1..]),
        _ => usage(),
    }
}

fn cmd_train(args: &[String]) {
    if args.len() < 3 {
        usage();
        std::process::exit(2);
    }
    let vocab: usize = match args[0].parse() {
        Ok(v) if v >= 260 => v,
        _ => {
            eprintln!("vocab_size phải là số nguyên >= 260");
            std::process::exit(2);
        }
    };
    let out = Path::new(&args[1]);
    let mut texts = Vec::new();
    for p in &args[2..] {
        match fs::read_to_string(p) {
            Ok(t) => texts.push(t),
            Err(e) => {
                eprintln!("Không đọc được {}: {}", p, e);
                std::process::exit(1);
            }
        }
    }
    let total_bytes: usize = texts.iter().map(|t| t.len()).sum();
    let t0 = Instant::now();
    let tok = BpeTokenizer::train_on(texts.iter().map(|s| s.as_str()), vocab);
    let dt = t0.elapsed().as_secs_f64();
    if let Err(e) = tok.save(out) {
        eprintln!("Không ghi được {}: {}", out.display(), e);
        std::process::exit(1);
    }
    println!(
        "Đã học {} token ({} merge) từ {} byte trong {:.2} s → {}",
        tok.vocab_size(),
        tok.merges_len(),
        total_bytes,
        dt,
        out.display()
    );
}

fn cmd_check(args: &[String]) {
    if args.len() < 2 {
        usage();
        std::process::exit(2);
    }
    let tok = match BpeTokenizer::load(Path::new(&args[0])) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Lỗi nạp tokenizer: {}", e);
            std::process::exit(1);
        }
    };
    let text = match fs::read_to_string(&args[1]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Không đọc được {}: {}", args[1], e);
            std::process::exit(1);
        }
    };
    let t0 = Instant::now();
    let ids = tok.encode(&text);
    let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let back = tok.decode(&ids);
    let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let ok = back == text;
    println!(
        "vocab={} merges={} | {} byte → {} token ({:.2} byte/token) | encode {:.1} ms, decode {:.1} ms | round-trip: {}",
        tok.vocab_size(),
        tok.merges_len(),
        text.len(),
        ids.len(),
        text.len() as f64 / ids.len().max(1) as f64,
        enc_ms,
        dec_ms,
        if ok { "ĐẠT" } else { "SAI" }
    );
    if !ok {
        eprintln!("Round-trip thất bại!");
        std::process::exit(1);
    }
}
