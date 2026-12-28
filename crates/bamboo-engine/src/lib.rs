//! `bamboo-engine` — engine suy luận viết tay bằng Rust thuần (0 crate ngoài) cho model `BAMBOO-GPT`:
//! - **KV cache** ([`KvCache`]): sinh chữ tăng dần, mỗi token mới chỉ tính Q/K/V cho 1 vị trí.
//! - **Lượng tử hoá** Q8/Q4 theo khối 32 ([`quant`], [`QuantMatrix`]) — giảm RAM trọng số ~3,6× / ~6,4×.
//! - **safetensors** ([`safetensors`]): đọc/ghi tệp chuẩn Hugging Face (F32/F16/BF16), nền tảng để nạp trọng số open-weights sau này.

pub mod infer;
pub mod quant;
pub mod safetensors;

pub use infer::{InferLayer, InferModel, KvCache, Linear, QuantMode};
pub use quant::{QuantKind, QuantMatrix};
pub use safetensors::SafeTensors;
