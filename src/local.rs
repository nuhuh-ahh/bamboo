//! **BAMBOO-Local** — model chạy ngay trong tiến trình BAMBOO bằng `bamboo-engine` (KV cache + lượng tử hoá
//! Q8/Q4), **không gọi dịch vụ ngoài**. Hỗ trợ 2 loại model:
//! - **HuggingFace** (Qwen2/Qwen2.5/Llama): `BAMBOO_LOCAL_MODEL=<thư mục model>` (có `config.json`,
//!   `model.safetensors`, `vocab.json`, `merges.txt`) — prompt bọc theo chat template ChatML.
//! - **BAMBOO-GPT** (model tự train bằng `bamboo-gpt`): `BAMBOO_LOCAL_MODEL=<model.bin>` (tokenizer
//!   cùng tên đuôi `.tok` hoặc `BAMBOO_LOCAL_TOK`).
//!
//! Biến môi trường: `BAMBOO_LOCAL_MODEL` (bắt buộc để bật), `BAMBOO_LOCAL_TOK`, `BAMBOO_LOCAL_QUANT`
//! (`f32`|`q8`|`q4`, mặc định `q8`), `BAMBOO_LOCAL_MAX_NEW`, `BAMBOO_LOCAL_TEMP`, `BAMBOO_LOCAL_TOP_K`,
//! `BAMBOO_LOCAL_SYSTEM` (lời nhắc hệ thống cho model HuggingFace).

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use bamboo_engine::{chatml_prompt, InferModel, QuantMode, QWEN_STOP};
use bamboo_tok::{BpeTokenizer, HfTokenizer};

pub const LOCAL_MODEL_ID: &str = "local";
pub const LOCAL_MODEL_NAME: &str = "BAMBOO-Local";

const DEFAULT_SYSTEM: &str = "Bạn là BAMBOO, trợ lý AI thân thiện. Trả lời ngắn gọn, đúng trọng tâm bằng ngôn ngữ của người dùng.";

enum Loaded {
    Gpt { engine: InferModel, tok: BpeTokenizer },
    Hf { engine: InferModel, tok: HfTokenizer },
}

impl Loaded {
    fn engine(&self) -> &InferModel {
        match self {
            Loaded::Gpt { engine, .. } => engine,
            Loaded::Hf { engine, .. } => engine,
        }
    }
}

fn env_trim(name: &str) -> Option<String> {
    env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Đường dẫn model cục bộ (nếu `BAMBOO_LOCAL_MODEL` được đặt): tệp `.bin` hoặc thư mục HuggingFace.
pub fn model_path() -> Option<PathBuf> {
    env_trim("BAMBOO_LOCAL_MODEL").map(PathBuf::from)
}

/// Có phải thư mục model HuggingFace hợp lệ không (`config.json` + `model.safetensors`).
pub fn is_hf_dir(path: &Path) -> bool {
    path.is_dir() && path.join("config.json").is_file() && path.join("model.safetensors").is_file()
}

/// Đường dẫn tokenizer mặc định khi không đặt `BAMBOO_LOCAL_TOK`: cùng tên với model, đổi đuôi thành `.tok`.
pub fn default_tok_path(model: &Path) -> PathBuf {
    model.with_extension("tok")
}

pub fn tok_path(model: &Path) -> PathBuf {
    match env_trim("BAMBOO_LOCAL_TOK") {
        Some(p) => PathBuf::from(p),
        None => default_tok_path(model),
    }
}

pub fn quant_mode() -> QuantMode {
    env_trim("BAMBOO_LOCAL_QUANT").and_then(|s| QuantMode::parse(&s)).unwrap_or(QuantMode::Q8)
}

fn max_new(hf: bool) -> usize {
    env_trim("BAMBOO_LOCAL_MAX_NEW").and_then(|s| s.parse().ok()).unwrap_or(if hf { 96 } else { 64 })
}

fn temperature(hf: bool) -> f32 {
    env_trim("BAMBOO_LOCAL_TEMP").and_then(|s| s.parse().ok()).unwrap_or(if hf { 0.7 } else { 0.8 })
}

fn top_k(hf: bool) -> usize {
    env_trim("BAMBOO_LOCAL_TOP_K").and_then(|s| s.parse().ok()).unwrap_or(if hf { 20 } else { 40 })
}

/// Có model cục bộ được cấu hình và tệp/thư mục tồn tại trên đĩa hay không.
pub fn enabled() -> bool {
    match model_path() {
        Some(p) => p.is_file() || is_hf_dir(&p),
        None => false,
    }
}

static CELL: OnceLock<Mutex<Option<Loaded>>> = OnceLock::new();

fn with_loaded<R>(f: impl FnOnce(&Loaded) -> R) -> Result<R, String> {
    let path = model_path().ok_or_else(|| "Chưa cấu hình model cục bộ: đặt BAMBOO_LOCAL_MODEL=<model.bin hoặc thư mục model HuggingFace>.".to_string())?;
    let cell = CELL.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().map_err(|_| "Không khoá được model cục bộ.".to_string())?;
    if guard.is_none() {
        let loaded = if is_hf_dir(&path) {
            let tok_dir = match env_trim("BAMBOO_LOCAL_TOK") {
                Some(p) if Path::new(&p).is_dir() => PathBuf::from(p),
                _ => path.clone(),
            };
            let tok = HfTokenizer::load(&tok_dir).map_err(|e| format!("Không nạp được tokenizer HuggingFace ({}): {}", tok_dir.display(), e))?;
            let engine = InferModel::load_hf_dir(&path, quant_mode()).map_err(|e| format!("Không nạp được model HuggingFace ({}): {}", path.display(), e))?;
            Loaded::Hf { engine, tok }
        } else {
            let tp = tok_path(&path);
            let tok = BpeTokenizer::load(&tp).map_err(|e| format!("Không nạp được tokenizer cục bộ ({}): {}", tp.display(), e))?;
            let engine = InferModel::load(&path, quant_mode()).map_err(|e| format!("Không nạp được model cục bộ ({}): {}", path.display(), e))?;
            if tok.vocab_size() != engine.cfg.vocab_size {
                return Err(format!(
                    "Tokenizer (vocab {}) không khớp model (vocab {}) — cần đúng tệp .tok đã dùng khi train model này.",
                    tok.vocab_size(),
                    engine.cfg.vocab_size
                ));
            }
            Loaded::Gpt { engine, tok }
        };
        *guard = Some(loaded);
    }
    Ok(f(&guard.as_ref().expect("vừa nạp xong")))
}

/// Sinh câu trả lời bằng model cục bộ, không gọi mạng.
pub fn generate(question: &str) -> Result<String, String> {
    let q = question.trim();
    if q.is_empty() {
        return Err("Câu hỏi rỗng.".into());
    }
    let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7);
    with_loaded(|m| match m {
        Loaded::Gpt { engine, tok } => {
            let ids = tok.encode(q);
            if ids.is_empty() {
                return Err("Không mã hoá được câu hỏi.".to_string());
            }
            let prompt_decoded = tok.decode(&ids);
            let out = engine.generate(&ids, max_new(false), temperature(false), top_k(false), seed);
            let full = tok.decode(&out);
            let reply = full.strip_prefix(prompt_decoded.as_str()).unwrap_or(&full).trim().to_string();
            Ok(if reply.is_empty() { full.trim().to_string() } else { reply })
        }
        Loaded::Hf { engine, tok } => {
            let system = env_trim("BAMBOO_LOCAL_SYSTEM").unwrap_or_else(|| DEFAULT_SYSTEM.to_string());
            let prompt = chatml_prompt(&system, q);
            let ids = tok.encode_special(&prompt);
            if ids.is_empty() {
                return Err("Không mã hoá được câu hỏi.".to_string());
            }
            let out = engine.generate_stop(&ids, max_new(true), temperature(true), top_k(true), seed, &QWEN_STOP);
            let reply = tok.decode(&out[ids.len().min(out.len())..]);
            let reply = reply.trim().to_string();
            Ok(if reply.is_empty() { "(model không trả lời được — thử hỏi lại hoặc tăng BAMBOO_LOCAL_MAX_NEW)".to_string() } else { reply })
        }
    })?
}

/// Dòng trạng thái cho `--ai`: đã bật chưa, model nào, bao nhiêu tham số / RAM.
pub fn status_line() -> String {
    match model_path() {
        None => "chưa bật — đặt BAMBOO_LOCAL_MODEL=<model.bin hoặc thư mục model HuggingFace> để bật BAMBOO-Local".to_string(),
        Some(p) => {
            if !p.is_file() && !is_hf_dir(&p) {
                return format!("BAMBOO_LOCAL_MODEL={} (không tìm thấy tệp/thư mục model)", p.display());
            }
            let hf = is_hf_dir(&p);
            match with_loaded(|m| {
                let e = m.engine();
                (e.cfg.vocab_size, e.cfg.n_layers, e.cfg.dim, e.weights_bytes(), e.quant.name())
            }) {
                Ok((v, l, d, bytes, q)) => {
                    let ram = if hf { format!("{:.0} MB", bytes as f64 / 1048576.0) } else { format!("{:.1} KB", bytes as f64 / 1024.0) };
                    format!("bật — {} ({}, vocab {}, {} lớp, dim {}, lượng tử {} · RAM {})", p.display(), if hf { "HuggingFace" } else { "BAMBOO-GPT" }, v, l, d, q, ram)
                }
                Err(e) => format!("lỗi: {}", e),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duong_dan_tokenizer_mac_dinh_doi_duoi_thanh_tok() {
        assert_eq!(default_tok_path(Path::new("models/gpt_vi.bin")), PathBuf::from("models/gpt_vi.tok"));
        assert_eq!(default_tok_path(Path::new("C:/x/y/model")), PathBuf::from("C:/x/y/model.tok"));
        assert_eq!(default_tok_path(Path::new("a.b.c.bin")), PathBuf::from("a.b.c.tok"));
    }

    #[test]
    fn nhan_dien_thu_muc_huggingface() {
        let dir = std::env::temp_dir().join(format!("bamboo_local_hf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_hf_dir(&dir));
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(!is_hf_dir(&dir));
        std::fs::write(dir.join("model.safetensors"), b"").unwrap();
        assert!(is_hf_dir(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
