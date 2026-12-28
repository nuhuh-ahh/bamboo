//! **BAMBOO-Local** — model nhỏ tự train (định dạng `BAMBOO-GPT 1`) chạy ngay trong tiến trình BAMBOO
//! bằng `bamboo-engine` (KV cache + lượng tử hoá Q8/Q4), **không gọi dịch vụ ngoài**.
//!
//! Bật bằng biến môi trường:
//! - `BAMBOO_LOCAL_MODEL`  đường dẫn tệp model `.bin` (bắt buộc để bật)
//! - `BAMBOO_LOCAL_TOK`    đường dẫn tokenizer `.tok` (mặc định: cùng tên với model, đuôi `.tok`)
//! - `BAMBOO_LOCAL_QUANT`  `f32` | `q8` | `q4` (mặc định `q8`)
//! - `BAMBOO_LOCAL_MAX_NEW` số token sinh thêm tối đa (mặc định 64)
//! - `BAMBOO_LOCAL_TEMP`   nhiệt độ lấy mẫu (mặc định 0.8; `0` = greedy)
//! - `BAMBOO_LOCAL_TOP_K`  top-k lấy mẫu (mặc định 40; `0` = không cắt)
//!
//! Khi bật, `/api/models` có thêm model `local` ("BAMBOO-Local") và `/api/ask` nhận `"model": "local"`.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use bamboo_engine::{InferModel, QuantMode};
use bamboo_tok::BpeTokenizer;

pub const LOCAL_MODEL_ID: &str = "local";
pub const LOCAL_MODEL_NAME: &str = "BAMBOO-Local";

struct Loaded {
    engine: InferModel,
    tok: BpeTokenizer,
}

fn env_trim(name: &str) -> Option<String> {
    env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Đường dẫn model cục bộ (nếu `BAMBOO_LOCAL_MODEL` được đặt).
pub fn model_path() -> Option<PathBuf> {
    env_trim("BAMBOO_LOCAL_MODEL").map(PathBuf::from)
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

fn max_new() -> usize {
    env_trim("BAMBOO_LOCAL_MAX_NEW").and_then(|s| s.parse().ok()).unwrap_or(64)
}

fn temperature() -> f32 {
    env_trim("BAMBOO_LOCAL_TEMP").and_then(|s| s.parse().ok()).unwrap_or(0.8)
}

fn top_k() -> usize {
    env_trim("BAMBOO_LOCAL_TOP_K").and_then(|s| s.parse().ok()).unwrap_or(40)
}

/// Có model cục bộ được cấu hình và tệp tồn tại trên đĩa hay không.
pub fn enabled() -> bool {
    model_path().map(|p| p.is_file()).unwrap_or(false)
}

static CELL: OnceLock<Mutex<Option<Loaded>>> = OnceLock::new();

fn with_loaded<R>(f: impl FnOnce(&Loaded) -> R) -> Result<R, String> {
    let path = model_path().ok_or_else(|| "Chưa cấu hình model cục bộ: đặt BAMBOO_LOCAL_MODEL=<đường dẫn model.bin>.".to_string())?;
    let cell = CELL.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().map_err(|_| "Không khoá được model cục bộ.".to_string())?;
    if guard.is_none() {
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
        *guard = Some(Loaded { engine, tok });
    }
    Ok(f(&guard.as_ref().expect("vừa nạp xong")))
}

/// Sinh câu trả lời bằng model cục bộ: nối tiếp câu hỏi, bỏ phần câu hỏi lặp lại ở đầu.
pub fn generate(question: &str) -> Result<String, String> {
    let q = question.trim();
    if q.is_empty() {
        return Err("Câu hỏi rỗng.".into());
    }
    let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7);
    with_loaded(|m| {
        let ids = m.tok.encode(q);
        if ids.is_empty() {
            return Err("Không mã hoá được câu hỏi.".to_string());
        }
        let prompt_decoded = m.tok.decode(&ids);
        let out = m.engine.generate(&ids, max_new(), temperature(), top_k(), seed);
        let full = m.tok.decode(&out);
        let reply = full.strip_prefix(prompt_decoded.as_str()).unwrap_or(&full).trim().to_string();
        Ok(if reply.is_empty() { full.trim().to_string() } else { reply })
    })?
}

/// Dòng trạng thái cho `--ai`: đã bật chưa, model nào, bao nhiêu tham số / RAM.
pub fn status_line() -> String {
    match model_path() {
        None => "chưa bật — đặt BAMBOO_LOCAL_MODEL=<model.bin> để bật BAMBOO-Local".to_string(),
        Some(p) => {
            if !p.is_file() {
                return format!("BAMBOO_LOCAL_MODEL={} (không tìm thấy tệp)", p.display());
            }
            match with_loaded(|m| {
                (
                    m.engine.cfg.vocab_size,
                    m.engine.cfg.n_layers,
                    m.engine.cfg.dim,
                    m.engine.weights_bytes(),
                    m.engine.quant.name(),
                )
            }) {
                Ok((v, l, d, bytes, q)) => {
                    format!("bật — {} (vocab {}, {} lớp, dim {}, lượng tử {} · RAM {:.1} KB)", p.display(), v, l, d, q, bytes as f64 / 1024.0)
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
}
