//! `bamboo-engine` — engine suy luận viết tay bằng Rust thuần (0 crate ngoài) cho model `BAMBOO-GPT`
//! và model HuggingFace (Qwen2/Qwen2.5/Llama):
//! - **KV cache** ([`KvCache`]): sinh chữ tăng dần, mỗi token mới chỉ tính Q/K/V cho 1 vị trí.
//! - **Lượng tử hoá** Q8/Q4 theo khối 32 ([`quant`], [`QuantMatrix`]) — giảm RAM trọng số ~3,6× / ~6,4×.
//! - **safetensors** ([`safetensors`]): đọc/ghi tệp chuẩn Hugging Face (F32/F16/BF16, zero-copy).
//! - **hf** ([`hf`]): nạp trọng số Qwen2/Qwen2.5/Llama từ thư mục model (`config.json` + `model.safetensors`).

pub mod hf;
pub mod infer;
pub mod quant;
pub mod safetensors;

pub use hf::{chatml_prompt, load_hf_model, QWEN_STOP};
pub use infer::{InferLayer, InferModel, KvCache, Linear, QuantMode};
pub use quant::{QuantKind, QuantMatrix};
pub use safetensors::SafeTensors;
