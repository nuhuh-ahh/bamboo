//! `bamboo-tok` — tokenizer BPE đa ngôn ngữ (Việt – Anh – Trung) viết tay bằng Rust thuần.
//!
//! - Không phụ thuộc crate ngoài (chỉ `std`).
//! - Byte-level BPE: không bao giờ có token `<unk>`, xử lý được mọi ký tự Unicode (kể cả emoji).
//! - Chuẩn hoá tiếng Việt NFD → NFC trước khi mã hoá ([`normalize_vi`]).
//! - Lưu/nạp tokenizer dạng văn bản hex; có token đặc biệt cho chat (`<|user|>`, `<|assistant|>`…).

pub mod bpe;
pub mod hf;
pub mod normalize;

pub use bpe::{
    pretokenize, BpeTokenizer, FIRST_MERGE_ID, N_BYTE_TOKENS, SPECIAL_ASSISTANT, SPECIAL_END_OF_TEXT, SPECIAL_PAD,
    SPECIAL_TOKENS, SPECIAL_USER,
};
pub use hf::{pretokenize_qwen, HfTokenizer, QWEN_ENDOFTEXT, QWEN_IM_END, QWEN_IM_START};
pub use normalize::{is_combining_mark, normalize_vi};
