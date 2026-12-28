//! CLI cho `bamboo-engine`:
//!   bamboo-engine info <model.bin>
//!   bamboo-engine generate <model.bin> <tok.tok> "<prompt>" [--max 60] [--temp 0.8] [--top-k 40] [--seed 7] [--quant f32|q8|q4]
//!   bamboo-engine bench <model.bin> <tok.tok> "<prompt>" [--new 100] [--quant f32|q8|q4]
//!   bamboo-engine export-safetensors <model.bin> <out.safetensors>

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use bamboo_engine::{InferModel, QuantMode, SafeTensors};
use bamboo_gpt::{param_specs, GptModel};
use bamboo_tensor::Tape;
use bamboo_tok::BpeTokenizer;

fn usage() {
    eprintln!("Cách dùng:");
    eprintln!("  bamboo-engine info <model.bin>");
    eprintln!("  bamboo-engine generate <model.bin> <tok.tok> \"<prompt>\" [--max 60] [--temp 0.8] [--top-k 40] [--seed 7] [--quant f32|q8|q4]");
    eprintln!("  bamboo-engine bench <model.bin> <tok.tok> \"<prompt>\" [--new 100] [--quant f32|q8|q4]");
    eprintln!("  bamboo-engine export-safetensors <model.bin> <out.safetensors>");
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn flag_usize(args: &[String], name: &str, default: usize) -> usize {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn flag_f32(args: &[String], name: &str, default: f32) -> f32 {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn flag_u64(args: &[String], name: &str, default: u64) -> u64 {
    flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn quant_flag(args: &[String]) -> QuantMode {
    match flag(args, "--quant") {
        Some(s) => QuantMode::parse(&s).unwrap_or_else(|| {
            eprintln!("--quant phải là f32 | q8 | q4");
            std::process::exit(2);
        }),
        None => QuantMode::None,
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("info") => cmd_info(&args[1..]),
        Some("generate") | Some("gen") => cmd_generate(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("export-safetensors") => cmd_export(&args[1..]),
        _ => usage(),
    }
}

fn cmd_info(args: &[String]) {
    if args.is_empty() {
        usage();
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let mut tape = Tape::new();
    let m = match GptModel::load(&mut tape, path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Lỗi nạp model: {}", e);
            std::process::exit(1);
        }
    };
    let file_bytes = fs::metadata(path).map(|md| md.len()).unwrap_or(0);
    let params = m.param_count(&tape);
    println!("Model: {}", path.display());
    println!(
        "  vocab={} dim={} layers={} heads={}/{} hidden={} max_seq={} tie_embeddings={}",
        m.cfg.vocab_size, m.cfg.dim, m.cfg.n_layers, m.cfg.n_heads, m.cfg.n_kv_heads, m.cfg.hidden_dim, m.cfg.max_seq, m.cfg.tie_embeddings
    );
    println!("  {} tham số · tệp {:.1} KB", params, file_bytes as f64 / 1024.0);
    for mode in [QuantMode::None, QuantMode::Q8, QuantMode::Q4] {
        let e = InferModel::from_gpt(&tape, &m, mode);
        println!("  RAM trọng số ({:>3}): {:8.1} KB", mode.name(), e.weights_bytes() as f64 / 1024.0);
    }
    let cache = InferModel::from_gpt(&tape, &m, QuantMode::None).new_cache();
    println!("  KV cache tối đa: {:.1} KB", cache.bytes() as f64 / 1024.0);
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
    let mode = quant_flag(args);
    let t0 = Instant::now();
    let model = match InferModel::load(Path::new(&args[0]), mode) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Lỗi nạp model: {}", e);
            std::process::exit(1);
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prompt = args[2].clone();
    let ids = tok.encode(&prompt);
    let max_new = flag_usize(args, "--max", 60);
    let temp = flag_f32(args, "--temp", 0.8);
    let top_k = flag_usize(args, "--top-k", 40);
    let seed = flag_u64(args, "--seed", 7);
    let t1 = Instant::now();
    let out = model.generate(&ids, max_new, temp, top_k, seed);
    let gen_ms = t1.elapsed().as_secs_f64() * 1000.0;
    print!("{}", tok.decode(&out));
    println!();
    let new_tokens = out.len().saturating_sub(ids.len());
    eprintln!(
        "[{} · nạp {:.0} ms · sinh {} token trong {:.0} ms ({:.1} tok/s) · RAM trọng số {:.0} KB]",
        mode.name(),
        load_ms,
        new_tokens,
        gen_ms,
        new_tokens as f64 / (gen_ms / 1000.0).max(1e-9),
        model.weights_bytes() as f64 / 1024.0
    );
}

fn cmd_bench(args: &[String]) {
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
    let mode = quant_flag(args);
    let model = match InferModel::load(Path::new(&args[0]), mode) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Lỗi nạp model: {}", e);
            std::process::exit(1);
        }
    };
    let prompt_ids = tok.encode(&args[2]);
    let new_n = flag_usize(args, "--new", 100);
    let mut cache = model.new_cache();
    let t0 = Instant::now();
    let logits = model.forward_logits(&prompt_ids[..prompt_ids.len().min(model.cfg.max_seq)], &mut cache);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prefill_rows = prompt_ids.len().min(model.cfg.max_seq);
    assert!(!logits.is_empty());
    let mut next = logits[(prefill_rows - 1) * model.cfg.vocab_size..].iter().enumerate().fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best }).0 as u32;
    let t1 = Instant::now();
    let mut done = 0usize;
    while done < new_n && cache.len < model.cfg.max_seq {
        let l = model.forward_logits(&[next], &mut cache);
        next = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best }).0 as u32;
        done += 1;
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[{}] prefill {} token: {:.1} ms | decode {} token: {:.1} ms → {:.0} tok/s | RAM trọng số {:.1} KB, KV cache {:.1} KB",
        mode.name(),
        prefill_rows,
        prefill_ms,
        done,
        decode_ms,
        done as f64 / (decode_ms / 1000.0).max(1e-9),
        model.weights_bytes() as f64 / 1024.0,
        cache.bytes() as f64 / 1024.0
    );
}

fn cmd_export(args: &[String]) {
    if args.len() < 2 {
        usage();
        std::process::exit(2);
    }
    let mut tape = Tape::new();
    let m = match GptModel::load(&mut tape, Path::new(&args[0])) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Lỗi nạp model: {}", e);
            std::process::exit(1);
        }
    };
    let specs = param_specs(&m.cfg);
    let handles = m.w.handles();
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::with_capacity(specs.len());
    for ((name, shape), &h) in specs.iter().zip(handles.iter()) {
        tensors.push((name.clone(), shape.clone(), tape.data(h).to_vec()));
    }
    let out = Path::new(&args[1]);
    if let Err(e) = SafeTensors::save(out, &tensors) {
        eprintln!("Không ghi được {}: {}", out.display(), e);
        std::process::exit(1);
    }
    // đọc lại kiểm chứng
    match SafeTensors::from_file(out) {
        Ok(st) => {
            let ok = st.len() == tensors.len() && tensors.iter().all(|(name, _, data)| st.get_f32(name).map(|d| d == *data).unwrap_or(false));
            println!(
                "Đã ghi {} tensor → {} ({:.1} KB) · đọc lại kiểm chứng: {}",
                tensors.len(),
                out.display(),
                fs::metadata(out).map(|md| md.len()).unwrap_or(0) as f64 / 1024.0,
                if ok { "ĐẠT" } else { "SAI" }
            );
            if !ok {
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Đọc lại safetensors thất bại: {}", e);
            std::process::exit(1);
        }
    }
}
