//! CLI cho `bamboo-engine`:
//!   bamboo-engine info <model.bin | thư_mục_HF>
//!   bamboo-engine generate <model> <tok.tok | thư_mục_HF> "<prompt>" [--max 60] [--temp 0.8] [--top-k 40] [--seed 7] [--quant f32|q8|q4]
//!   bamboo-engine bench <model> <tok.tok | thư_mục_HF> "<prompt>" [--new 100] [--quant f32|q8|q4]
//!   bamboo-engine export-safetensors <model.bin> <out.safetensors>
//!
//! `<model>` là tệp `BAMBOO-GPT 1` hoặc thư mục HuggingFace (`config.json` + `model.safetensors`).
//! Với model HuggingFace, `<tok>` có thể bỏ qua (tự dùng `vocab.json` + `merges.txt` trong thư mục model)
//! và prompt được bọc theo chat template ChatML của Qwen2.5-Instruct.

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use bamboo_engine::{chatml_prompt, InferModel, QuantMode, SafeTensors, QWEN_STOP};
use bamboo_gpt::{param_specs, GptModel};
use bamboo_tensor::Tape;
use bamboo_tok::{BpeTokenizer, HfTokenizer};

const DEFAULT_SYSTEM: &str = "Bạn là BAMBOO, trợ lý AI thân thiện. Trả lời ngắn gọn, đúng trọng tâm bằng ngôn ngữ của người dùng.";

fn usage() {
    eprintln!("Cách dùng:");
    eprintln!("  bamboo-engine info <model.bin | thư_mục_HF>");
    eprintln!("  bamboo-engine generate <model> <tok.tok | thư_mục_HF> \"<prompt>\" [--max 60] [--temp 0.8] [--top-k 40] [--seed 7] [--quant f32|q8|q4]");
    eprintln!("  bamboo-engine bench <model> <tok.tok | thư_mục_HF> \"<prompt>\" [--new 100] [--quant f32|q8|q4]");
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

/// Mặc định: model HuggingFace → q8 (f32 0.5B cần ~2 GB RAM); BAMBOO-GPT → f32.
fn quant_flag(args: &[String], model_path: &Path) -> QuantMode {
    match flag(args, "--quant") {
        Some(s) => QuantMode::parse(&s).unwrap_or_else(|| {
            eprintln!("--quant phải là f32 | q8 | q4");
            std::process::exit(2);
        }),
        None => {
            if model_path.is_dir() {
                QuantMode::Q8
            } else {
                QuantMode::None
            }
        }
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
    if path.is_dir() {
        let t0 = Instant::now();
        let mode = quant_flag(args, path);
        let m = match InferModel::load_hf_dir(path, mode) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Lỗi nạp model HF: {}", e);
                std::process::exit(1);
            }
        };
        println!("Model HuggingFace: {} (nạp {:.0} ms, lượng tử {})", path.display(), t0.elapsed().as_secs_f64() * 1000.0, mode.name());
        println!(
            "  vocab={} dim={} layers={} heads={}/{} hidden={} max_seq={} rope_theta={} tie_embeddings={}",
            m.cfg.vocab_size, m.cfg.dim, m.cfg.n_layers, m.cfg.n_heads, m.cfg.n_kv_heads, m.cfg.hidden_dim, m.cfg.max_seq, m.cfg.rope_theta, m.cfg.tie_embeddings
        );
        println!("  RAM trọng số ({}): {:.1} MB · KV cache tối đa: {:.1} MB", mode.name(), m.weights_bytes() as f64 / 1048576.0, m.new_cache().bytes() as f64 / 1048576.0);
        return;
    }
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

/// Chuẩn bị (model, prompt ids, tokenizer để giải mã, stop ids) cho cả 2 loại model.
enum Gen {
    Gpt { model: InferModel, tok: BpeTokenizer, ids: Vec<u32>, stop: Vec<u32> },
    Hf { model: InferModel, tok: HfTokenizer, ids: Vec<u32>, stop: Vec<u32> },
}

fn prepare(model_path: &Path, tok_arg: &str, prompt: &str, quant: QuantMode) -> Result<Gen, String> {
    if model_path.is_dir() {
        let t0 = Instant::now();
        let model = InferModel::load_hf_dir(model_path, quant)?;
        eprintln!("[nạp model HF ({}) {:.0} ms · RAM {:.0} MB]", quant.name(), t0.elapsed().as_secs_f64() * 1000.0, model.weights_bytes() as f64 / 1048576.0);
        let tok_dir = if !tok_arg.is_empty() && Path::new(tok_arg).is_dir() { Path::new(tok_arg) } else { model_path };
        let tok = HfTokenizer::load(tok_dir)?;
        let full = chatml_prompt(DEFAULT_SYSTEM, prompt);
        let ids = tok.encode_special(&full);
        Ok(Gen::Hf { model, tok, ids, stop: QWEN_STOP.to_vec() })
    } else {
        let tok = BpeTokenizer::load(Path::new(tok_arg))?;
        let model = InferModel::load(model_path, quant)?;
        let ids = tok.encode(prompt);
        Ok(Gen::Gpt { model, tok, ids, stop: vec![bamboo_gpt::EOS_ID] })
    }
}

fn cmd_generate(args: &[String]) {
    if args.len() < 3 {
        usage();
        std::process::exit(2);
    }
    let model_path = Path::new(&args[0]);
    let quant = quant_flag(args, model_path);
    let g = match prepare(model_path, &args[1], &args[2], quant) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Lỗi: {}", e);
            std::process::exit(1);
        }
    };
    let max_new = flag_usize(args, "--max", 60);
    let temp = flag_f32(args, "--temp", 0.7);
    let top_k = flag_usize(args, "--top-k", 40);
    let seed = flag_u64(args, "--seed", 7);
    let t1 = Instant::now();
    match g {
        Gen::Gpt { model, tok, ids, stop } => {
            let out = model.generate_stop(&ids, max_new, temp, top_k, seed, &stop);
            let gen_ms = t1.elapsed().as_secs_f64() * 1000.0;
            print!("{}", tok.decode(&out));
            println!();
            let new_tokens = out.len().saturating_sub(ids.len());
            eprintln!(
                "[{} · sinh {} token trong {:.0} ms ({:.1} tok/s) · RAM trọng số {:.0} KB]",
                quant.name(),
                new_tokens,
                gen_ms,
                new_tokens as f64 / (gen_ms / 1000.0).max(1e-9),
                model.weights_bytes() as f64 / 1024.0
            );
        }
        Gen::Hf { model, tok, ids, stop } => {
            let out = model.generate_stop(&ids, max_new, temp, top_k, seed, &stop);
            let gen_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let reply = tok.decode(&out[ids.len()..]);
            println!("{}", reply.trim());
            let new_tokens = out.len().saturating_sub(ids.len());
            eprintln!(
                "[{} · prompt {} token · sinh {} token trong {:.0} ms ({:.1} tok/s) · RAM trọng số {:.0} MB]",
                quant.name(),
                ids.len(),
                new_tokens,
                gen_ms,
                new_tokens as f64 / (gen_ms / 1000.0).max(1e-9),
                model.weights_bytes() as f64 / 1048576.0
            );
        }
    }
}

fn cmd_bench(args: &[String]) {
    if args.len() < 3 {
        usage();
        std::process::exit(2);
    }
    let model_path = Path::new(&args[0]);
    let quant = quant_flag(args, model_path);
    let g = match prepare(model_path, &args[1], &args[2], quant) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Lỗi: {}", e);
            std::process::exit(1);
        }
    };
    let new_n = flag_usize(args, "--new", 100);
    let (model, ids) = match &g {
        Gen::Gpt { model, ids, .. } => (model, ids),
        Gen::Hf { model, ids, .. } => (model, ids),
    };
    let mut cache = model.new_cache();
    let prefill_ids = &ids[ids.len().saturating_sub(model.cfg.max_seq)..];
    let t0 = Instant::now();
    let logits = model.forward_logits(prefill_ids, &mut cache);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let v = model.cfg.vocab_size;
    let mut next = logits[(prefill_ids.len() - 1) * v..].iter().enumerate().fold((0usize, f32::NEG_INFINITY), |best, (i, &val)| if val > best.1 { (i, val) } else { best }).0 as u32;
    let t1 = Instant::now();
    let mut done = 0usize;
    while done < new_n && cache.len < model.cfg.max_seq {
        let l = model.forward_logits(&[next], &mut cache);
        next = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |best, (i, &val)| if val > best.1 { (i, val) } else { best }).0 as u32;
        done += 1;
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[{}] prefill {} token: {:.0} ms | decode {} token: {:.0} ms → {:.1} tok/s | RAM trọng số {:.1} MB, KV cache {:.1} MB",
        quant.name(),
        prefill_ids.len(),
        prefill_ms,
        done,
        decode_ms,
        done as f64 / (decode_ms / 1000.0).max(1e-9),
        model.weights_bytes() as f64 / 1048576.0,
        cache.bytes() as f64 / 1048576.0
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
