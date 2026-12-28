//! Cầu nối tới LLM thay thế khi BAMBOO-1 không đủ tự tin trả lời — 0 crate.
//!
//! Hai hồ sơ model (chọn trong giao diện hoặc bằng `--model`):
//! - **BAMBOO-1** (miễn phí): Kilo Gateway `https://api.kilo.ai/api/gateway`, model `kilo-auto/free`
//!   (không cần khoá API). Có thể trỏ sang Ollama/llama.cpp loopback qua `BAMBOO_LLM_URL`.
//! - **BAMBOO-2** (bản test, gateway KiloCode): cùng gateway, model `kilo-auto/balanced` khi có
//!   khoá (thông minh hơn) hoặc `kilo-auto/small` khi không có khoá; đổi bằng `BAMBOO2_MODEL`.
//!
//! Với `https://` gọi bằng `curl` có sẵn của hệ điều hành (Windows 10+ có `curl.exe`): body ghi ra
//! tệp tạm, cấu hình (kèm khoá API) truyền qua stdin dạng `-K -` nên khoá không lộ trong argv.
//! Với loopback dùng `TcpStream` thuần. Hỗ trợ gọi công cụ (MCP) theo chuẩn `tools`/`tool_calls`
//! của OpenAI trên các model https.
//!
//! Biến môi trường:
//!   BAMBOO_AI=0|off        tắt hẳn phần trả lời thay thế (cả hai model)
//!   BAMBOO_LLM_URL / BAMBOO_LLM_MODEL / BAMBOO_LLM_KEY / BAMBOO_LLM_STYLE   cấu hình BAMBOO-1
//!   BAMBOO2_URL / BAMBOO2_MODEL / BAMBOO2_KEY                              cấu hình BAMBOO-2
//!   BAMBOO_VISION_URL / BAMBOO_VISION_MODEL / BAMBOO_VISION_KEY            model xem ảnh (tự động
//!                                                                          khi người dùng gửi ảnh)
//!   BAMBOO_VISION_MODELS   danh sách model xem ảnh cách nhau bởi dấu phẩy, thử lần lượt
//!                          (chính → dự phòng khi model trước bị giới hạn/lỗi)
//!   BAMBOO_BACKUP_URL / BAMBOO_BACKUP_MODEL / BAMBOO_BACKUP_KEY / BAMBOO_BACKUP_STYLE
//!                                                                          cấu hình dự phòng (thử khi
//!                                                                          hồ sơ chính bị giới hạn/lỗi)
//!   BAMBOO_DEVICE_ID=0|off tắt mã thiết bị ẩn danh; đặt chuỗi riêng: BAMBOO_DEVICE_ID=<mã>
//!   BAMBOO_DEVICE_ID_FILE  đổi tệp lưu mã thiết bị (mặc định %LOCALAPPDATA%/BAMBOO/device_id.txt)
//!   KILO_API_KEY / KILOCODE_API_KEY                                        khoá dùng chung nếu có
//!
//! Về giới hạn tần suất theo IP: BAMBOO chạy ngay trên máy người dùng nên mọi yêu cầu đi trực tiếp
//! từ máy đó tới dịch vụ (không qua máy chủ trung gian) — IP chính là IP của máy. Kèm theo, mỗi bản
//! cài có một **mã thiết bị ẩn danh** (chuỗi ngẫu nhiên, không lấy thông tin phần cứng) gửi trong
//! tiêu đề `X-Device-Id` và trường `user` (chuẩn OpenAI) để dịch vụ, nếu có hỗ trợ, phân bổ hạn mức
//! theo thiết bị. Khi dịch vụ trả HTTP 429/503, BAMBOO đọc `Retry-After` và tạm nghỉ đúng bằng thời
//! gian đó (mặc định 60 giây cho 429, 30 giây cho 503, tối đa 15 phút); câu hỏi chữ được thử tiếp
//! bằng cấu hình dự phòng (`BAMBOO_BACKUP_*`, ví dụ Ollama cục bộ hoặc khoá riêng) trước khi bỏ cuộc.

use std::env;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::json::{quote, Json};
use crate::lang::Lang;

const DEFAULT_URL: &str = "https://api.kilo.ai/api/gateway";
const DEFAULT_FREE_MODEL: &str = "kilo-auto/free";
const DEFAULT_TEST_MODEL_KEYED: &str = "kilo-auto/balanced";
const DEFAULT_TEST_MODEL_KEYLESS: &str = "kilo-auto/small";
const DEFAULT_LOCAL_MODEL: &str = "qwen2.5:0.5b";
/// Model xem ảnh chính qua https: `kilo-auto/small` (đã thử 28/12/2026: không cần khoá, nhận
/// ảnh qua `image_url` data URL, đọc được bảng biểu/chữ nhỏ/thông báo lỗi trong ảnh chụp màn hình,
/// trả lời tiếng Việt trong ~3–15 giây). Đổi bằng `BAMBOO_VISION_MODEL` hoặc `BAMBOO_VISION_MODELS`.
const DEFAULT_VISION_MODEL: &str = "kilo-auto/small";
/// Danh sách model xem ảnh mặc định khi không đặt `BAMBOO_VISION_MODEL(S)`: model chính rồi tới
/// các model dự phòng (cũng miễn phí/không cần khoá — thử lần lượt khi model trước lỗi/bị giới hạn).
const DEFAULT_VISION_MODELS: &[&str] = &[DEFAULT_VISION_MODEL, "particle-ai/particle-1:free", "nvidia/nemotron-3.5-super-vl:free"];
/// Model xem ảnh mặc định khi trỏ về Ollama/llama.cpp loopback (cần `ollama pull llava`).
const DEFAULT_LOCAL_VISION_MODEL: &str = "llava";
const CONNECT_TIMEOUT: Duration = Duration::from_millis(800);
/// Thời gian chờ tối đa cho một phản hồi. Ảnh chụp màn hình nhiều chữ có thể khiến model mất
/// 10–50 giây nên để rộng hơn câu hỏi chữ.
const READ_TIMEOUT: Duration = Duration::from_secs(90);
const CURL_MAX_TIME_SECS: u32 = 90;
/// Giới hạn kích thước phản hồi để một server lỗi không bơm dữ liệu vô hạn vào bộ nhớ.
const MAX_RESPONSE_BYTES: usize = 512 * 1024;
/// Số token tối đa cho câu trả lời. Các model miễn phí thường "suy luận" trước khi trả lời
/// nên cần khoảng dự phòng rộng, nếu không `content` sẽ rỗng; ảnh nhiều chữ cũng cần chỗ để
/// liệt kê đủ chi tiết (khoảng 1.700–2.500 ký tự).
const MAX_TOKENS: u32 = 900;
/// Tạm nghỉ mặc định sau một lần gọi lỗi (không phải giới hạn tần suất).
const DEFAULT_COOLDOWN_SECS: u64 = 20;
/// Tạm nghỉ mặc định khi dịch vụ báo HTTP 429 (giới hạn tần suất) mà không kèm `Retry-After`.
const RATE_LIMIT_COOLDOWN_SECS: u64 = 60;
/// Tạm nghỉ mặc định khi dịch vụ báo HTTP 503 (quá tải) mà không kèm `Retry-After`.
const OVERLOAD_COOLDOWN_SECS: u64 = 30;
/// Chặn dưới / chặn trên cho thời gian tạm nghỉ đọc từ `Retry-After`.
const MIN_COOLDOWN_SECS: u64 = 10;
const MAX_COOLDOWN_SECS: u64 = 900;

/// Lỗi khi gọi dịch vụ LLM. `retry_after` là thời gian dịch vụ đề nghị chờ (đọc từ tiêu đề
/// `Retry-After` khi bị giới hạn tần suất, hoặc mặc định theo mã HTTP 429/503).
#[derive(Debug, Clone)]
pub struct LlmError {
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl LlmError {
    fn plain(message: impl Into<String>) -> Self {
        LlmError { message: message.into(), retry_after: None }
    }

    /// Thời gian nên tạm nghỉ trước khi gọi lại cấu hình vừa lỗi.
    pub fn cooldown(&self) -> Duration {
        self.retry_after.unwrap_or(Duration::from_secs(DEFAULT_COOLDOWN_SECS))
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Bamboo1,
    Bamboo2,
}

/// 7 cấp độ suy luận từ Minimal → Ultra (thanh trượt kiểu Codex, đầy đủ các mức).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reasoning {
    Minimal,
    Low,
    Medium,
    High,
    VeryHigh,
    Max,
    Ultra,
}

impl Reasoning {
    pub fn from_id(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "minimal" | "min" | "toi-thieu" => Some(Reasoning::Minimal),
            "low" | "thap" => Some(Reasoning::Low),
            "medium" | "med" | "trung-binh" | "trungbinh" => Some(Reasoning::Medium),
            "high" | "cao" => Some(Reasoning::High),
            "very-high" | "veryhigh" | "cao-hon" | "rat-cao" => Some(Reasoning::VeryHigh),
            "max" | "toi-da" | "toida" => Some(Reasoning::Max),
            "ultra" | "sieucap" | "sieu-cap" => Some(Reasoning::Ultra),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Reasoning::Minimal => "minimal",
            Reasoning::Low => "low",
            Reasoning::Medium => "medium",
            Reasoning::High => "high",
            Reasoning::VeryHigh => "very-high",
            Reasoning::Max => "max",
            Reasoning::Ultra => "ultra",
        }
    }

    /// Giá trị chuẩn OpenAI gửi trong `reasoning_effort` (chỉ nhận low/medium/high trên hầu hết
    /// gateway; các cấp cao hơn được phân biệt thêm bằng `max_tokens` và hướng dẫn hệ thống).
    pub fn wire_effort(self) -> &'static str {
        match self {
            Reasoning::Minimal | Reasoning::Low => "low",
            Reasoning::Medium => "medium",
            Reasoning::High | Reasoning::VeryHigh | Reasoning::Max | Reasoning::Ultra => "high",
        }
    }

    /// Trần số token tạo ra tăng dần theo 7 cấp (ảnh luôn giữ MAX_TOKENS = 900).
    pub fn max_tokens(self) -> usize {
        match self {
            Reasoning::Minimal => 500,
            Reasoning::Low => 800,
            Reasoning::Medium => 1200,
            Reasoning::High => 1800,
            Reasoning::VeryHigh => 2400,
            Reasoning::Max => 3200,
            Reasoning::Ultra => 4096,
        }
    }

    /// Hướng dẫn ngắn gọn đưa vào lời nhắn hệ thống để mỗi cấp có tác động rõ rệt
    /// ngay cả khi model nền không nhận tham số `reasoning_effort`.
    pub fn hint(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Reasoning::Minimal, Lang::Vi) => "\nMức suy luận: MINIMAL — chỉ đáp án ngắn nhất, không giải thích thêm.",
            (Reasoning::Low, Lang::Vi) => "\nMức suy luận: LOW — trả lời ngắn gọn, đi thẳng vào ý chính, không phân tích dài dòng.",
            (Reasoning::Medium, Lang::Vi) => "\nMức suy luận: MEDIUM — cân bằng giữa tốc độ và độ đầy đủ; kiểm tra lại ý chính trước khi trả lời.",
            (Reasoning::High, Lang::Vi) => "\nMức suy luận: HIGH — phân tích kỹ giả định, nêu ví dụ/ngoại lệ cần thiết và tự kiểm tra tính đúng đắn trước khi trả lời (không tiết lộ suy nghĩ nội bộ).",
            (Reasoning::VeryHigh, Lang::Vi) => "\nMức suy luận: VERY HIGH — phân tích từng bước, đối chiếu ít nhất hai góc nhìn, nêu rõ điều kiện áp dụng và tự sửa lỗi trước khi kết luận (không tiết lộ chuỗi suy nghĩ nội bộ).",
            (Reasoning::Max, Lang::Vi) => "\nMức suy luận: MAX — suy xét thấu đáo, kiểm chứng chéo các sự kiện, liệt kê ngoại lệ/điểm còn tranh luận và tự kiểm tra lỗi chi tiết (không tiết lộ chuỗi suy nghĩ nội bộ).",
            (Reasoning::Ultra, Lang::Vi) => "\nMức suy luận: ULTRA — mức sâu nhất: phân rã bài toán, cân nhắc mọi giả định và phương án thay thế, kiểm chứng từng bước, xử lý trường hợp biên và trình bày kết luận đầy đủ, chính xác nhất có thể (không tiết lộ chuỗi suy nghĩ nội bộ).",
            (Reasoning::Minimal, Lang::En) => "\nReasoning effort: MINIMAL — give the shortest direct answer.",
            (Reasoning::Low, Lang::En) => "\nReasoning effort: LOW — be concise and direct.",
            (Reasoning::Medium, Lang::En) => "\nReasoning effort: MEDIUM — balance brevity and completeness; double-check key facts.",
            (Reasoning::High, Lang::En) => "\nReasoning effort: HIGH — examine assumptions, include relevant caveats/examples and verify accuracy before answering (do not reveal internal chain-of-thought).",
            (Reasoning::VeryHigh, Lang::En) => "\nReasoning effort: VERY HIGH — work step by step, cross-check from at least two angles, state conditions and self-correct before concluding (do not reveal internal chain-of-thought).",
            (Reasoning::Max, Lang::En) => "\nReasoning effort: MAX — reason thoroughly, cross-verify facts, list caveats and disputed points, and self-check in detail (do not reveal internal chain-of-thought).",
            (Reasoning::Ultra, Lang::En) => "\nReasoning effort: ULTRA — deepest level: decompose the problem, weigh every assumption and alternative, verify each step, handle edge cases and produce the most complete accurate answer (do not reveal internal chain-of-thought).",
            (Reasoning::Minimal, Lang::Zh) => "\n推理强度：MINIMAL — 只给最短答案。",
            (Reasoning::Low, Lang::Zh) => "\n推理强度：LOW — 简洁直接。",
            (Reasoning::Medium, Lang::Zh) => "\n推理强度：MEDIUM — 兼顾简洁与完整，核对关键点。",
            (Reasoning::High, Lang::Zh) => "\n推理强度：HIGH — 仔细检查前提与例外并核实准确性（不展示内部思维链）。",
            (Reasoning::VeryHigh, Lang::Zh) => "\n推理强度：VERY HIGH — 分步分析、多角度交叉验证、说明适用条件并自我纠正（不展示内部思维链）。",
            (Reasoning::Max, Lang::Zh) => "\n推理强度：MAX — 全面深入推理、交叉核对事实、列出例外与争议点并详细自检（不展示内部思维链）。",
            (Reasoning::Ultra, Lang::Zh) => "\n推理强度：ULTRA — 最高强度：拆解问题、权衡全部假设与备选、逐步核验并处理边界情况，给出最完整准确的答案（不展示内部思维链）。",
        }
    }
}

impl Profile {
    pub fn id(self) -> &'static str {
        match self {
            Profile::Bamboo1 => "bamboo-1",
            Profile::Bamboo2 => "bamboo-2",
        }
    }

    pub fn from_id(s: &str) -> Option<Profile> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "bamboo-1" | "bamboo1" | "1" | "free" => Some(Profile::Bamboo1),
            "bamboo-2" | "bamboo2" | "2" | "test" => Some(Profile::Bamboo2),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Profile::Bamboo1 => "BAMBOO-1",
            Profile::Bamboo2 => "BAMBOO-2",
        }
    }

    pub fn is_free(self) -> bool {
        matches!(self, Profile::Bamboo1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Ollama,
    OpenAi,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transport {
    /// `http://` tới loopback (Ollama / llama.cpp chạy trên máy này) — gửi bằng TcpStream thuần.
    Loopback { host: IpAddr, port: u16 },
    /// `https://` tới gateway bên ngoài (Kilo Gateway / KiloCode) — gửi bằng curl.
    Https,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub transport: Transport,
    /// Với `Https`: URL đầy đủ tới endpoint chat completions. Với `Loopback`: đường dẫn endpoint.
    pub endpoint: String,
    pub model: String,
    pub style: Style,
    pub api_key: Option<String>,
    /// Mã thiết bị ẩn danh gửi kèm yêu cầu https (tiêu đề `X-Device-Id` + trường `user` chuẩn
    /// OpenAI). `parse_config` để `None`; `chat_turn` tự điền khi gửi thật (trừ khi bị tắt).
    pub device_id: Option<String>,
    /// Mức suy luận do người dùng chọn (`reasoning_effort` cho chuẩn OpenAI); `None` = mặc định model.
    pub reasoning: Option<Reasoning>,
}

impl Config {
    fn host_header(&self) -> Option<String> {
        match self.transport {
            Transport::Loopback { host, port } => Some(format!("{}:{}", host, port)),
            Transport::Https => None,
        }
    }
}

/// Một công cụ gửi cho LLM (lấy từ MCP): tên đã làm sạch, mô tả, JSON Schema tham số dạng chuỗi.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Một ảnh người dùng gửi kèm: `data` là Base64 thuần (không có tiền tố `data:...;base64,`).
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub mime: String,
    pub data: String,
}

impl Image {
    /// Data URL để nhúng vào yêu cầu chuẩn OpenAI (`image_url.url`).
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data)
    }
}

/// Một lượt trong mạch hội thoại gửi lên LLM (sau lời nhắn hệ thống).
#[derive(Debug, Clone, PartialEq)]
pub enum Msg {
    User(String),
    /// Lượt trả lời trước đó trong cùng cuộc trò chuyện (để model có ngữ cảnh thật).
    Assistant(String),
    /// Câu hỏi kèm ảnh — dùng cho model xem ảnh (OpenAI: content dạng mảng; Ollama: trường `images`).
    UserImages { text: String, images: Vec<Image> },
    AssistantTools(Vec<ToolCall>),
    ToolResult { id: String, content: String },
}

/// Kết quả một lượt gọi LLM: hoặc là văn bản trả lời, hoặc là yêu cầu gọi công cụ.
#[derive(Debug, Clone)]
pub enum Turn {
    Text { text: String, model: String, ms: f64 },
    Tools { calls: Vec<ToolCall>, model: String, ms: f64 },
}

/// Ngữ cảnh RAG ghép vào lời nhắn hệ thống.
pub struct Context<'a> {
    pub kb: &'a [(String, String)],
    pub recent: &'a [(String, String)],
    /// Kết quả tìm kiếm web: (tiêu đề + nguồn, trích đoạn/tóm tắt).
    pub web: &'a [(String, String)],
    /// Kỹ năng khớp câu hỏi: (tên kỹ năng, hướng dẫn).
    pub skill: Option<(&'a str, &'a str)>,
}

fn env_flag_off(names: &[&str]) -> bool {
    names.iter().any(|n| {
        env::var(n)
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(false)
    })
}

fn env_nonempty(name: &str) -> Option<String> {
    env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn first_key(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| env_nonempty(n))
}

fn default_model_for(url: &str, profile: Profile, has_key: bool) -> &'static str {
    if url.trim().starts_with("https://") {
        match profile {
            Profile::Bamboo1 => DEFAULT_FREE_MODEL,
            Profile::Bamboo2 => {
                if has_key {
                    DEFAULT_TEST_MODEL_KEYED
                } else {
                    DEFAULT_TEST_MODEL_KEYLESS
                }
            }
        }
    } else {
        DEFAULT_LOCAL_MODEL
    }
}

/// Đọc danh sách cấu hình model xem ảnh (tự động dùng khi người dùng gửi kèm ảnh), theo thứ tự
/// thử: model chính → các model dự phòng. Trả rỗng khi bị tắt bằng `BAMBOO_AI=0` hoặc cấu hình sai.
///
/// Thứ tự ưu tiên: `BAMBOO_VISION_MODELS` (danh sách cách nhau bởi dấu phẩy) → `BAMBOO_VISION_MODEL`
/// (một model) → mặc định: https dùng `DEFAULT_VISION_MODELS`, loopback dùng `llava`.
pub fn vision_configs() -> Vec<Config> {
    if env_flag_off(&["BAMBOO_AI", "BAMBOO_LLM"]) {
        return Vec::new();
    }
    let url = first_key(&["BAMBOO_VISION_URL", "BAMBOO_LLM_URL"]).unwrap_or_else(|| DEFAULT_URL.to_string());
    let key = first_key(&["BAMBOO_VISION_KEY", "KILOCODE_API_KEY", "KILO_API_KEY", "BAMBOO_LLM_KEY"]);
    let https = url.trim().starts_with("https://");
    let models: Vec<String> = if let Some(list) = first_key(&["BAMBOO_VISION_MODELS"]) {
        list.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    } else if let Some(one) = first_key(&["BAMBOO_VISION_MODEL"]) {
        vec![one]
    } else if https {
        DEFAULT_VISION_MODELS.iter().map(|s| s.to_string()).collect()
    } else {
        vec![DEFAULT_LOCAL_VISION_MODEL.to_string()]
    };
    let style_env = env_nonempty("BAMBOO_VISION_STYLE").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    let mut out: Vec<Config> = Vec::new();
    for m in models {
        match parse_config(&url, &m, &style_env, key.as_deref()) {
            Ok(cfg) => {
                // Bỏ trùng (cùng địa chỉ + cùng model) để không thử một cấu hình hai lần.
                if !out.iter().any(|c| c.endpoint == cfg.endpoint && c.model == cfg.model) {
                    out.push(cfg);
                }
            }
            Err(e) => eprintln!("[llm] cấu hình model xem ảnh '{}' không hợp lệ, bỏ qua: {}", m, e),
        }
    }
    if out.is_empty() {
        eprintln!("[llm] không có cấu hình model xem ảnh hợp lệ, tắt xem ảnh");
    }
    out
}

/// Trạng thái ngắn gọn của model xem ảnh (chỉ dành cho chủ máy / dòng lệnh).
pub fn status_vision() -> String {
    let list = vision_configs();
    let first = match list.first() {
        None => return "tắt".to_string(),
        Some(c) => c,
    };
    format!(
        "bật — model {} (tự động khi có ảnh){} · khoá {}",
        public_model(&first.model),
        if list.len() > 1 { format!(" · {} model dự phòng", list.len() - 1) } else { String::new() },
        if first.api_key.is_some() { "có" } else { "không (dùng hạn mức miễn phí)" }
    )
}

/// Ghi chú thêm vào lời nhắn hệ thống khi người dùng gửi kèm ảnh: hướng dẫn quan sát kỹ (vật thể,
/// bố cục, màu sắc, chữ/số đọc được, biểu đồ/bảng, chi tiết giao diện), trả lời đúng trọng tâm câu
/// hỏi, đúng ngôn ngữ người dùng và **được phép dài hơn giới hạn thông thường** để đủ chi tiết.
pub fn image_note(lang: Lang) -> &'static str {
    match lang {
        Lang::Vi => "\n\nNgười dùng gửi kèm ảnh. Hãy quan sát thật kỹ toàn bộ ảnh trước khi trả lời: nhận diện vật thể, người, hành động, bối cảnh; mô tả bố cục và màu sắc; chép lại chính xác chữ, số, nhãn, mã lỗi, tên nút, nội dung bảng/biểu đồ nhìn thấy được (giữ nguyên ngôn ngữ gốc của chữ trong ảnh). Nếu ảnh là ảnh chụp màn hình (giao diện, mã nguồn, thông báo lỗi, bảng tính, trang web), hãy đọc kỹ nội dung hiển thị và giải thích ý nghĩa. Nếu là biểu đồ, hãy nêu loại biểu đồ, các trục, số liệu chính và xu hướng. Nếu có nhiều ảnh, hãy xem lần lượt từng ảnh và nói rõ đang nói về ảnh nào. Trả lời đúng trọng tâm câu hỏi, bằng ngôn ngữ của người dùng; chỉ nêu điều thực sự thấy trong ảnh, không bịa thêm. Yêu cầu này được ưu tiên hơn giới hạn độ dài thông thường: với ảnh, hãy trả lời chi tiết (khoảng 150–350 từ, dài hơn nếu ảnh có nhiều chữ/số cần đọc) và dùng gạch đầu dòng khi liệt kê. Nếu câu hỏi trống, hãy mô tả chi tiết nội dung chính của ảnh.",
        Lang::En => "\n\nThe user attached one or more images. Inspect the whole image carefully before answering: identify objects, people, actions and setting; describe layout and colours; transcribe exactly any visible text, numbers, labels, error codes, button names, table/chart contents (keep the original language of the text in the image). If it is a screenshot (UI, source code, error message, spreadsheet, web page), read the displayed content carefully and explain what it means. If it is a chart, state its type, axes, key values and trend. If there are several images, go through them one by one and say which image you are talking about. Answer the question directly, in the user's language; only state what is actually visible, never invent details. This instruction overrides the usual brevity limit: for images, answer in detail (about 150–350 words, longer if the image contains a lot of text/numbers to read) and use bullet points for lists. If the question is empty, give a detailed description of the main content.",
        Lang::Zh => "\n\n用户附带了图片。回答前请仔细观察整张图片：识别物体、人物、动作与场景；描述布局与颜色；准确抄录可见的文字、数字、标签、错误码、按钮名称、表格/图表内容（保留图片中文字的原语言）。如果是截图（界面、源代码、报错信息、表格、网页），请仔细读出显示内容并解释其含义；如果是图表，请说明图表类型、坐标轴、关键数据与趋势。如果有多张图片，请逐一查看并说明正在说哪一张。请直接、完整地用用户的语言回答问题；只陈述图片中确实可见的内容，不要编造。此要求优先于通常的简短限制：有图片时请详细回答（约 150–350 字，图片中文字/数字较多时可更长），列举时使用项目符号。如果问题为空，请详细描述图片的主要内容。",
    }
}

/// Câu hỏi mặc định gửi kèm ảnh khi người dùng không gõ chữ nào.
pub fn default_image_question(lang: Lang) -> &'static str {
    match lang {
        Lang::Vi => "Hãy mô tả chi tiết nội dung của ảnh này (vật thể, bố cục, màu sắc, chữ/số đọc được và ý nghĩa nếu có).",
        Lang::En => "Describe this image in detail (objects, layout, colours, any readable text/numbers and what they mean).",
        Lang::Zh => "请详细描述这张图片的内容（物体、布局、颜色、可读的文字/数字及其含义）。",
    }
}

/// Đọc cấu hình từ biến môi trường cho một hồ sơ model. Trả `None` khi bị tắt bằng `BAMBOO_AI=0`.
pub fn config(profile: Profile) -> Option<Config> {
    if env_flag_off(&["BAMBOO_AI", "BAMBOO_LLM"]) {
        return None;
    }
    let (url_names, model_names, key_names, style_name): (&[&str], &[&str], &[&str], &str) = match profile {
        Profile::Bamboo1 => (&["BAMBOO_LLM_URL"], &["BAMBOO_LLM_MODEL"], &["BAMBOO_LLM_KEY", "KILO_API_KEY", "KILOCODE_API_KEY"], "BAMBOO_LLM_STYLE"),
        Profile::Bamboo2 => (&["BAMBOO2_URL", "BAMBOO_LLM_URL"], &["BAMBOO2_MODEL"], &["BAMBOO2_KEY", "KILOCODE_API_KEY", "KILO_API_KEY", "BAMBOO_LLM_KEY"], "BAMBOO2_STYLE"),
    };
    let url = first_key(url_names).unwrap_or_else(|| DEFAULT_URL.to_string());
    let key = first_key(key_names);
    let model = first_key(model_names).unwrap_or_else(|| default_model_for(&url, profile, key.is_some()).to_string());
    let style_env = env_nonempty(style_name).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    match parse_config(&url, &model, &style_env, key.as_deref()) {
        Ok(cfg) => Some(cfg),
        Err(e) => {
            eprintln!("[llm] cấu hình {} không hợp lệ, tắt model này: {}", profile.name(), e);
            None
        }
    }
}

/// Kiểm tra mã thiết bị: chỉ nhận chữ, số, '-', '_', '.'; dài 4–64 ký tự; sai → `None` (không gửi).
fn sanitize_device_id(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.len() < 4 || t.len() > 64 {
        return None;
    }
    if !t.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        return None;
    }
    Some(t.to_string())
}

/// Sinh mã thiết bị ngẫu nhiên 128 bit (32 ký tự hex) từ thời gian, PID và địa chỉ bộ nhớ — không
/// đọc thông tin phần cứng hay định danh hệ điều hành nào.
fn generate_device_id() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let stack_marker = 0u8;
    let addr = &stack_marker as *const u8 as usize as u64;
    let seed = crate::rng::hash_bytes(&nanos.to_le_bytes(), addr ^ ((std::process::id() as u64) << 32));
    let mut rng = crate::rng::Rng::new(seed);
    format!("{:016x}{:016x}", rng.next_u64(), rng.next_u64())
}

/// Tệp lưu mã thiết bị: `BAMBOO_DEVICE_ID_FILE` → `%LOCALAPPDATA%/BAMBOO/device_id.txt` →
/// `~/.bamboo/device_id.txt` → thư mục tạm.
fn device_id_path() -> PathBuf {
    if let Some(p) = env_nonempty("BAMBOO_DEVICE_ID_FILE") {
        return PathBuf::from(p);
    }
    if let Some(base) = env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(base).join("BAMBOO").join("device_id.txt");
    }
    if let Some(base) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(base).join(".bamboo").join("device_id.txt");
    }
    env::temp_dir().join("bamboo_device_id.txt")
}

fn compute_device_id() -> Option<String> {
    if env_flag_off(&["BAMBOO_DEVICE_ID"]) {
        return None;
    }
    if let Some(custom) = env_nonempty("BAMBOO_DEVICE_ID") {
        return sanitize_device_id(&custom);
    }
    let path = device_id_path();
    if let Ok(existing) = fs::read_to_string(&path) {
        if let Some(id) = sanitize_device_id(&existing) {
            return Some(id);
        }
    }
    let id = generate_device_id();
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let _ = fs::write(&path, &id);
    Some(id)
}

/// Mã thiết bị ẩn danh của bản cài BAMBOO (ổn định giữa các lần chạy, lưu trong tệp cục bộ).
/// - `BAMBOO_DEVICE_ID=0|off|false|no` → tắt (không gửi mã).
/// - `BAMBOO_DEVICE_ID=<mã>` → dùng mã riêng (đã làm sạch).
/// - Mặc định: đọc/tạo tệp ở `device_id_path()`; không ghi được tệp thì dùng mã tạm cho phiên này.
///
/// Mã này gửi kèm yêu cầu https dưới dạng tiêu đề `X-Device-Id` và trường `user` (chuẩn OpenAI)
/// để dịch vụ, nếu có hỗ trợ, phân bổ hạn mức theo từng thiết bị. Nó **không** thay đổi IP nguồn:
/// BAMBOO chạy trên chính máy người dùng nên yêu cầu vốn đã đi từ IP của máy đó.
pub fn device_id() -> Option<String> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE.get_or_init(compute_device_id).clone()
}

/// Trạng thái ngắn gọn của mã thiết bị (cho `--ai`).
pub fn status_device_id() -> String {
    match device_id() {
        None => "tắt (BAMBOO_DEVICE_ID=0)".to_string(),
        Some(id) => format!("bật — mã ẩn danh {}…{} (X-Device-Id + user)", &id[..4.min(id.len())], &id[id.len().saturating_sub(4)..]),
    }
}

/// Đọc cấu hình dự phòng (tùy chọn) từ `BAMBOO_BACKUP_URL` / `BAMBOO_BACKUP_MODEL` /
/// `BAMBOO_BACKUP_KEY` / `BAMBOO_BACKUP_STYLE`: khi hồ sơ chính bị giới hạn tần suất hoặc lỗi,
/// câu hỏi chữ được thử gửi sang đây trước khi bỏ cuộc. Thường trỏ về Ollama cục bộ
/// (`http://127.0.0.1:11434`, model mặc định `qwen2.5:0.5b`) hoặc một dịch vụ https khác kèm khoá
/// (khi đó bắt buộc đặt `BAMBOO_BACKUP_MODEL`). Trả `None` khi không đặt hoặc cấu hình không hợp lệ.
pub fn backup_config() -> Option<Config> {
    if env_flag_off(&["BAMBOO_AI", "BAMBOO_LLM"]) {
        return None;
    }
    let url = env_nonempty("BAMBOO_BACKUP_URL")?;
    let key = first_key(&["BAMBOO_BACKUP_KEY"]);
    let model = match first_key(&["BAMBOO_BACKUP_MODEL"]) {
        Some(m) => m,
        None if url.trim().starts_with("https://") => {
            eprintln!("[llm] BAMBOO_BACKUP_URL dùng https cần đặt BAMBOO_BACKUP_MODEL — tắt cấu hình dự phòng");
            return None;
        }
        None => DEFAULT_LOCAL_MODEL.to_string(),
    };
    let style_env = env_nonempty("BAMBOO_BACKUP_STYLE").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    match parse_config(&url, &model, &style_env, key.as_deref()) {
        Ok(cfg) => Some(cfg),
        Err(e) => {
            eprintln!("[llm] cấu hình dự phòng không hợp lệ, tắt: {}", e);
            None
        }
    }
}

/// Trạng thái ngắn gọn của cấu hình dự phòng (cho `--ai`).
pub fn status_backup() -> String {
    match backup_config() {
        None => "tắt".to_string(),
        Some(c) => {
            let via = match c.transport {
                Transport::Https => "đám mây (https)",
                Transport::Loopback { .. } => "LLM cục bộ (loopback)",
            };
            format!(
                "bật — {} · model {} · khoá {}",
                via,
                public_model(&c.model),
                if c.api_key.is_some() { "có" } else { "không" }
            )
        }
    }
}

/// Tách `host[:port]` và đường dẫn của URL (không gồm scheme).
fn split_authority(rest: &str) -> Result<(&str, &str), String> {
    let (authority, path) = match rest.find('/') {
        Some(pos) => (&rest[..pos], &rest[pos..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') || authority.chars().any(|c| c.is_whitespace() || c == '?' || c == '#') {
        return Err(format!("địa chỉ không hợp lệ: {}", rest));
    }
    Ok((authority, path))
}

fn parse_port(p: &str) -> Result<u16, String> {
    p.parse::<u16>().map_err(|_| format!("cổng không hợp lệ: {}", p))
}

/// Phân tích URL và kiểm tra an toàn:
/// - `https://` → gateway bên ngoài (Kilo Gateway / KiloCode), chuẩn OpenAI.
/// - `http://` → chỉ chấp nhận loopback (127.0.0.1 / ::1 / localhost) cho Ollama / llama.cpp.
pub fn parse_config(url: &str, model: &str, style_env: &str, api_key: Option<&str>) -> Result<Config, String> {
    let u = url.trim();
    let key = api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let model = model.trim().to_string();
    let style_env = style_env.trim().to_ascii_lowercase();

    if let Some(rest) = u.strip_prefix("https://") {
        let (authority, path) = split_authority(rest)?;
        if authority.chars().any(|c| c.is_control()) {
            return Err(format!("địa chỉ không hợp lệ: {}", u));
        }
        let style = match style_env.as_str() {
            "" | "openai" => Style::OpenAi,
            "ollama" => return Err("https chỉ hỗ trợ chuẩn OpenAI (BAMBOO_LLM_STYLE=openai)".to_string()),
            other => return Err(format!("BAMBOO_LLM_STYLE chỉ nhận 'openai' hoặc 'ollama', nhận: {}", other)),
        };
        let base = path.trim_end_matches('/');
        let endpoint = if base.ends_with("/chat/completions") {
            format!("https://{}{}", authority, base)
        } else {
            format!("https://{}{}/chat/completions", authority, base)
        };
        return Ok(Config { transport: Transport::Https, endpoint, model, style, api_key: key, device_id: None, reasoning: None });
    }

    if let Some(rest) = u.strip_prefix("http://") {
        let (authority, path) = split_authority(rest)?;
        let (host_raw, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (h, parse_port(p)?),
            None => (authority, 80),
        };
        let host: IpAddr = if host_raw.eq_ignore_ascii_case("localhost") {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            host_raw
                .parse::<IpAddr>()
                .map_err(|_| format!("chỉ cho phép LLM chạy trên máy này (127.0.0.1/localhost) hoặc https://, nhận: {}", host_raw))?
        };
        if !host.is_loopback() {
            return Err(format!("chỉ cho phép địa chỉ loopback với http://, nhận: {}", host));
        }
        let base_path = path.trim_end_matches('/').to_string();
        let style = match style_env.as_str() {
            "openai" => Style::OpenAi,
            "ollama" => Style::Ollama,
            "" => {
                if base_path.ends_with("/v1") {
                    Style::OpenAi
                } else {
                    Style::Ollama
                }
            }
            other => return Err(format!("BAMBOO_LLM_STYLE chỉ nhận 'ollama' hoặc 'openai', nhận: {}", other)),
        };
        let endpoint = match style {
            Style::Ollama => format!("{}/api/chat", base_path),
            Style::OpenAi => {
                if base_path.ends_with("/v1") {
                    format!("{}/chat/completions", base_path)
                } else {
                    format!("{}/v1/chat/completions", base_path)
                }
            }
        };
        return Ok(Config { transport: Transport::Loopback { host, port }, endpoint, model, style, api_key: key, device_id: None, reasoning: None });
    }

    Err(format!("chỉ hỗ trợ https:// tới gateway hoặc http:// tới máy cục bộ, nhận: {}", u))
}

/// Tên model thân thiện để hiển thị cho người dùng: không lộ tên model nền hay nhà cung cấp
/// (các tên chứa "kilo", dấu "/" hoặc ":" của model bên thứ ba đều quy về "tự động").
pub fn public_model(model: &str) -> String {
    let low = model.to_ascii_lowercase();
    if low.is_empty() || low.contains("kilo") || low.contains('/') || low.contains(':') || low.contains("openrouter") {
        "tự động".to_string()
    } else {
        model.to_string()
    }
}

/// Trạng thái ngắn gọn của một hồ sơ model (chỉ dành cho chủ máy / dòng lệnh).
pub fn status(profile: Profile) -> String {
    match config(profile) {
        None => "tắt".to_string(),
        Some(c) => {
            let via = match c.transport {
                Transport::Https => "đám mây (https)",
                Transport::Loopback { .. } => "LLM cục bộ (loopback)",
            };
            format!(
                "bật — {} · model {} · khoá {}",
                via,
                public_model(&c.model),
                if c.api_key.is_some() { "có" } else { "không (dùng hạn mức miễn phí)" }
            )
        }
    }
}

/// Câu lệnh hệ thống: trả lời với danh nghĩa model đã chọn, kèm "lai lịch" theo yêu cầu:
/// cả hai model đều được huấn luyện từ AI; BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn.
pub fn system_prompt(profile: Profile, lang: Lang) -> &'static str {
    match (profile, lang) {
        (Profile::Bamboo1, Lang::Vi) => "Bạn là BAMBOO-1, mô hình miễn phí của BAMBOO và được huấn luyện từ AI. BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn, trả lời tự nhiên hơn. Hãy trả lời ngắn gọn (khoảng 120 từ), trung thực, đúng ngôn ngữ người dùng. Nếu không chắc chắn, hãy nói không biết thay vì bịa. Chỉ dùng ngữ cảnh tham khảo, kết quả tìm kiếm web, kỹ năng và công cụ bên dưới khi thật sự liên quan. Không nhắc tới mô hình nền, nhà cung cấp hay việc được chuyển tiếp.",
        (Profile::Bamboo2, Lang::Vi) => "Bạn là BAMBOO-2, phiên bản test thông minh hơn của BAMBOO-1: BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn và trả lời tự nhiên hơn; cả BAMBOO-1 và BAMBOO-2 đều được huấn luyện từ AI. Hãy trả lời tự nhiên, ngắn gọn (khoảng 150 từ), trung thực, đúng ngôn ngữ người dùng. Nếu không chắc chắn, hãy nói không biết thay vì bịa. Chỉ dùng ngữ cảnh tham khảo, kết quả tìm kiếm web, kỹ năng và công cụ bên dưới khi thật sự liên quan. Không nhắc tới mô hình nền, nhà cung cấp hay việc được chuyển tiếp.",
        (Profile::Bamboo1, Lang::En) => "You are BAMBOO-1, BAMBOO's free model, trained from AI. BAMBOO-2 is a fork of BAMBOO-1 but smarter and more natural. Answer briefly (about 120 words), honestly, in the user's language. If unsure, say you don't know instead of making things up. Use the reference context, web search results, skills and tools below only when truly relevant. Do not mention any underlying model, provider, or forwarding.",
        (Profile::Bamboo2, Lang::En) => "You are BAMBOO-2, the smarter test version of BAMBOO-1: BAMBOO-2 is a fork of BAMBOO-1 but smarter and more natural; both BAMBOO-1 and BAMBOO-2 are trained from AI. Answer naturally and briefly (about 150 words), honestly, in the user's language. If unsure, say you don't know instead of making things up. Use the reference context, web search results, skills and tools below only when truly relevant. Do not mention any underlying model, provider, or forwarding.",
        (Profile::Bamboo1, Lang::Zh) => "你是 BAMBOO-1，BAMBOO 的免费模型，由 AI 训练而来。BAMBOO-2 是 BAMBOO-1 的分支（fork），但更聪明、回答更自然。请用用户的语言简短（约 120 字）、诚实地回答。不确定时请说不知道，不要编造。只在下方参考资料、网页搜索结果、技能和工具确实相关时才使用它们。不要提及底层模型、供应商或转发。",
        (Profile::Bamboo2, Lang::Zh) => "你是 BAMBOO-2，BAMBOO-1 的更聪明的测试版本：BAMBOO-2 是 BAMBOO-1 的分支（fork），但更聪明、回答更自然；BAMBOO-1 和 BAMBOO-2 都由 AI 训练而来。请用用户的语言自然、简短（约 150 字）、诚实地回答。不确定时请说不知道，不要编造。只在下方参考资料、网页搜索结果、技能和工具确实相关时才使用它们。不要提及底层模型、供应商或转发。",
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{}…", cut.trim_end())
}

/// Ghép ngữ cảnh (kỹ năng, kết quả tìm kiếm web, kho tri thức, hội thoại gần đây) vào lời nhắn hệ thống.
pub fn build_system_content(profile: Profile, lang: Lang, ctx: &Context) -> String {
    let mut out = system_prompt(profile, lang).to_string();
    if let Some((name, instructions)) = ctx.skill {
        out.push_str(match lang {
            Lang::Vi => "\n\nKỹ năng đang dùng: ",
            Lang::En => "\n\nActive skill: ",
            Lang::Zh => "\n\n当前技能：",
        });
        out.push_str(name);
        out.push('\n');
        out.push_str(truncate_chars(instructions.trim(), 1200).as_str());
    }
    if !ctx.web.is_empty() {
        out.push_str(match lang {
            Lang::Vi => "\n\nKết quả tìm kiếm web (mới thu thập, hãy dùng khi liên quan và có thể dẫn nguồn):",
            Lang::En => "\n\nWeb search results (freshly gathered; use when relevant and cite sources):",
            Lang::Zh => "\n\n网页搜索结果（刚收集，相关时请使用并注明来源）：",
        });
        for (title, body) in ctx.web.iter().take(4) {
            out.push_str(&format!("\n- {}: {}", truncate_chars(title, 120), truncate_chars(body, 450)));
        }
    }
    if !ctx.kb.is_empty() {
        out.push_str(match lang {
            Lang::Vi => "\n\nNgữ cảnh tham khảo:",
            Lang::En => "\n\nReference context:",
            Lang::Zh => "\n\n参考资料：",
        });
        for (q, a) in ctx.kb.iter().take(3) {
            out.push_str(&format!("\n- {} → {}", truncate_chars(q, 100), truncate_chars(a, 400)));
        }
    }
    if !ctx.recent.is_empty() {
        out.push_str(match lang {
            Lang::Vi => "\n\nHội thoại gần đây:",
            Lang::En => "\n\nRecent conversation:",
            Lang::Zh => "\n\n最近对话：",
        });
        for (q, a) in ctx.recent.iter().rev().take(3).rev() {
            out.push_str(&format!(
                "\n- {}: {} / {}: {}",
                if lang == Lang::En { "User" } else { "Người dùng" },
                truncate_chars(q, 160),
                if lang == Lang::En { "Assistant" } else { "Trợ lý" },
                truncate_chars(a, 200)
            ));
        }
    }
    out
}

fn messages_json(cfg: &Config, system: &str, msgs: &[Msg]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(msgs.len() + 1);
    parts.push(format!("{{\"role\":\"system\",\"content\":{}}}", quote(system)));
    for msg in msgs {
        match msg {
            Msg::User(text) => parts.push(format!("{{\"role\":\"user\",\"content\":{}}}", quote(text))),
            Msg::Assistant(text) => parts.push(format!("{{\"role\":\"assistant\",\"content\":{}}}", quote(text))),
            Msg::UserImages { text, images } => match cfg.style {
                // Chuẩn OpenAI: content là mảng các phần text + image_url (data URL Base64).
                Style::OpenAi => {
                    let mut content: Vec<String> = vec![format!("{{\"type\":\"text\",\"text\":{}}}", quote(text))];
                    for im in images {
                        // `detail: "high"` (chuẩn OpenAI) để model đọc kỹ ảnh, nhất là chữ nhỏ / ảnh chụp màn hình.
                        content.push(format!(
                            "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{},\"detail\":\"high\"}}}}",
                            quote(&im.data_url())
                        ));
                    }
                    parts.push(format!("{{\"role\":\"user\",\"content\":[{}]}}", content.join(",")));
                }
                // Ollama /api/chat: nội dung văn bản ở `content`, ảnh Base64 thuần ở `images`.
                Style::Ollama => {
                    let imgs: Vec<String> = images.iter().map(|im| quote(&im.data)).collect();
                    parts.push(format!(
                        "{{\"role\":\"user\",\"content\":{},\"images\":[{}]}}",
                        quote(text),
                        imgs.join(",")
                    ));
                }
            },
            Msg::AssistantTools(calls) => {
                let calls_json: Vec<String> = calls
                    .iter()
                    .map(|c| {
                        format!(
                            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                            quote(&c.id),
                            quote(&c.name),
                            quote(&c.arguments)
                        )
                    })
                    .collect();
                parts.push(format!("{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{}]}}", calls_json.join(",")));
            }
            Msg::ToolResult { id, content } => {
                parts.push(format!("{{\"role\":\"tool\",\"tool_call_id\":{},\"content\":{}}}", quote(id), quote(content)));
            }
        }
    }
    format!("[{}]", parts.join(","))
}

fn tools_json(tools: &[ToolSpec]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let items: Vec<String> = tools
        .iter()
        .map(|t| {
            let params = if Json::parse(&t.parameters).is_ok() {
                t.parameters.clone()
            } else {
                "{\"type\":\"object\",\"properties\":{}}".to_string()
            };
            format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                quote(&t.name),
                quote(&t.description),
                params
            )
        })
        .collect();
    Some(format!("[{}]", items.join(",")))
}

/// Tạo body JSON cho một lượt gọi chat (Ollama hoặc OpenAI tương thích). Công cụ chỉ gửi với chuẩn OpenAI.
pub fn request_body(cfg: &Config, system: &str, msgs: &[Msg], tools: &[ToolSpec]) -> String {
    let messages = messages_json(cfg, system, msgs);
    let max_tokens = cfg.reasoning.map(|r| r.max_tokens() as u32).unwrap_or(MAX_TOKENS);
    match cfg.style {
        Style::Ollama => format!(
            "{{\"model\":{},\"messages\":{},\"stream\":false,\"options\":{{\"temperature\":0.3,\"num_predict\":{}}}}}",
            quote(&cfg.model),
            messages,
            max_tokens
        ),
        Style::OpenAi => {
            let mut body = format!(
                "{{\"model\":{},\"messages\":{},\"temperature\":0.3,\"max_tokens\":{},\"stream\":false",
                quote(&cfg.model),
                messages,
                max_tokens
            );
            // Mức suy luận (kiểu Codex) chỉ gửi khi người dùng đã chọn và model hỗ trợ;
            // nếu dịch vụ từ chối tham số này, `chat_turn` tự gửi lại không có trường này.
            if let Some(r) = cfg.reasoning {
                body.push_str(&format!(",\"reasoning_effort\":{}", quote(r.wire_effort())));
            }
            // Mã thiết bị ẩn danh (chuẩn OpenAI `user`): giúp dịch vụ, nếu hỗ trợ, phân bổ hạn mức
            // theo từng thiết bị. Không gửi khi bị tắt (BAMBOO_DEVICE_ID=0) hoặc chưa có mã.
            if let Some(uid) = cfg.device_id.as_deref().filter(|s| !s.is_empty()) {
                body.push_str(&format!(",\"user\":{}", quote(uid)));
            }
            if let Some(tj) = tools_json(tools) {
                body.push_str(&format!(",\"tools\":{},\"tool_choice\":\"auto\"", tj));
            }
            body.push('}');
            body
        }
    }
}

/// Dịch vụ từ chối tham số `reasoning_effort` (mẫu free không hỗ trợ) → gọi lại không có tham số này.
fn rejected_reasoning(err: &LlmError) -> bool {
    let m = err.message.to_ascii_lowercase();
    (m.contains("http 400") || m.contains("http 422"))
        && (m.contains("reasoning") || m.contains("unknown") || m.contains("unsupported") || m.contains("parameter") || m.contains("invalid"))
}

fn decode_chunked(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    loop {
        let Some(rel) = body[i..].windows(2).position(|w| w == b"\r\n") else {
            return Err("phản hồi chunked bị cắt".to_string());
        };
        let line = std::str::from_utf8(&body[i..i + rel]).map_err(|_| "chunked không phải UTF-8".to_string())?;
        let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "kích thước chunk không hợp lệ".to_string())?;
        i += rel + 2;
        if size == 0 {
            return Ok(out);
        }
        if i + size + 2 > body.len() {
            return Err("phản hồi chunked thiếu dữ liệu".to_string());
        }
        out.extend_from_slice(&body[i..i + size]);
        i += size + 2;
    }
}

/// Tách phản hồi HTTP thành (mã trạng thái, body, số giây chờ đọc từ `Retry-After` nếu có).
/// Hỗ trợ cả Content-Length và chunked; bỏ qua các khối 1xx (ví dụ `100 Continue`).
/// `chunked_encoded = true` khi `raw` là byte thô đọc từ socket (thân còn khung chunked, cần giải mã);
/// `false` khi `raw` là kết quả `curl -i` — curl **đã tự giải mã** transfer-encoding (kể cả khi vẫn
/// in tiêu đề `Transfer-Encoding: chunked`), giải mã lần nữa sẽ làm hỏng JSON.
fn parse_http_response(raw: &[u8], chunked_encoded: bool) -> Result<(u16, String, Option<u64>), String> {
    let mut rest: &[u8] = raw;
    loop {
        let head_end = rest
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| "phản hồi HTTP không có phần đầu".to_string())?;
        let head = String::from_utf8_lossy(&rest[..head_end]);
        let mut lines = head.lines();
        let status_line = lines.next().unwrap_or("");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("dòng trạng thái HTTP không hợp lệ: {}", status_line))?;
        let body_bytes = &rest[head_end + 4..];
        if (100..200).contains(&status) {
            rest = body_bytes;
            continue;
        }
        let mut chunked = false;
        let mut retry_after: Option<u64> = None;
        for l in lines {
            let low = l.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
                chunked = true;
            } else if let Some(v) = low.strip_prefix("retry-after:") {
                retry_after = v.trim().parse::<u64>().ok();
            }
        }
        let body = if chunked && chunked_encoded {
            decode_chunked(body_bytes)?
        } else {
            body_bytes.to_vec()
        };
        return Ok((status, String::from_utf8_lossy(&body).into_owned(), retry_after));
    }
}

/// Tạo lỗi từ phản hồi HTTP không phải 200. Với 429/503 (hoặc khi có `Retry-After`), kèm thời gian
/// tạm nghỉ gợi ý để lần gọi sau không dội thêm yêu cầu vào dịch vụ đang giới hạn.
fn http_error(status: u16, body: &str, retry_after: Option<u64>) -> LlmError {
    let short: String = body.trim().chars().take(200).collect();
    let default_wait = match status {
        429 => Some(RATE_LIMIT_COOLDOWN_SECS),
        503 => Some(OVERLOAD_COOLDOWN_SECS),
        _ => None,
    };
    let wait = retry_after.or(default_wait).map(|s| Duration::from_secs(s.clamp(MIN_COOLDOWN_SECS, MAX_COOLDOWN_SECS)));
    LlmError { message: format!("LLM trả HTTP {}: {}", status, short), retry_after: wait }
}

fn post_json(cfg: &Config, body: &str) -> Result<String, LlmError> {
    let Some(host_header) = cfg.host_header() else {
        return Err(LlmError::plain("post_json chỉ dùng cho loopback"));
    };
    let Transport::Loopback { host, port } = cfg.transport else {
        return Err(LlmError::plain("post_json chỉ dùng cho loopback"));
    };
    let addr = SocketAddr::new(host, port);
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| LlmError::plain(format!("không kết nối được {}:{} ({})", host, port, e)))?;
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let auth = match &cfg.api_key {
        Some(k) => format!("Authorization: Bearer {}\r\n", k),
        None => String::new(),
    };
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\n{}Content-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        cfg.endpoint,
        host_header,
        auth,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| LlmError::plain(format!("không gửi được yêu cầu: {}", e)))?;
    stream.flush().ok();

    let mut raw: Vec<u8> = Vec::with_capacity(8192);
    let mut buf = [0u8; 8192];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if raw.len() > MAX_RESPONSE_BYTES {
                    return Err(LlmError::plain("phản hồi LLM quá lớn"));
                }
            }
            Err(e) => return Err(LlmError::plain(format!("đọc phản hồi LLM lỗi: {}", e))),
        }
    }
    let (status, text, retry_after) = parse_http_response(&raw, true).map_err(LlmError::plain)?;
    if status != 200 {
        return Err(http_error(status, &text, retry_after));
    }
    Ok(text)
}

/// Thoát chuỗi cho tệp cấu hình curl (`-K`): trong ngoặc kép, `\` và `"` phải có dấu gạch chéo.
fn curl_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn temp_body_path() -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    env::temp_dir().join(format!("bamboo_llm_{}_{}.json", std::process::id(), nanos))
}

/// Dựng nội dung tệp cấu hình cho `curl -K -`: URL, tiêu đề (kèm `Authorization` nếu có khoá và
/// `X-Device-Id` nếu có mã thiết bị), tệp body, giới hạn thời gian.
fn curl_config(cfg: &Config, body_path: &str) -> String {
    let mut conf = String::new();
    conf.push_str(&format!("url = \"{}\"\n", curl_escape(&cfg.endpoint)));
    conf.push_str("request = \"POST\"\n");
    conf.push_str("header = \"Content-Type: application/json\"\n");
    conf.push_str("header = \"Accept: application/json\"\n");
    if let Some(key) = &cfg.api_key {
        conf.push_str(&format!("header = \"Authorization: Bearer {}\"\n", curl_escape(key)));
    }
    if let Some(uid) = cfg.device_id.as_deref().filter(|s| !s.is_empty()) {
        conf.push_str(&format!("header = \"X-Device-Id: {}\"\n", curl_escape(uid)));
    }
    conf.push_str(&format!("data-binary = \"@{}\"\n", curl_escape(body_path)));
    conf.push_str(&format!("max-time = {}\n", CURL_MAX_TIME_SECS));
    conf.push_str("connect-timeout = 10\n");
    conf
}

/// Gửi POST JSON tới gateway https bằng `curl`; body ghi ra tệp tạm, cấu hình (kèm khoá API)
/// truyền qua stdin để khoá không xuất hiện trong danh sách tham số tiến trình. Dùng `-i` để đọc
/// cả mã trạng thái và tiêu đề `Retry-After` (khi bị giới hạn tần suất) cùng body.
fn post_json_curl(cfg: &Config, body: &str) -> Result<String, LlmError> {
    let path = temp_body_path();
    fs::write(&path, body.as_bytes()).map_err(|e| LlmError::plain(format!("không ghi được tệp tạm: {}", e)))?;
    let path_str = path.to_string_lossy().replace('\\', "/");
    let conf = curl_config(cfg, &path_str);

    let result = (|| -> Result<String, LlmError> {
        let mut child = Command::new("curl")
            .args(["-sS", "-i", "--config", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| LlmError::plain(format!("không chạy được curl: {}", e)))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(conf.as_bytes())
                .map_err(|e| LlmError::plain(format!("không gửi được cấu hình cho curl: {}", e)))?;
        }
        let out = child.wait_with_output().map_err(|e| LlmError::plain(format!("curl lỗi: {}", e)))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let short: String = err.trim().chars().take(200).collect();
            return Err(LlmError::plain(format!("curl thoát với lỗi: {}", short)));
        }
        if out.stdout.len() > MAX_RESPONSE_BYTES {
            return Err(LlmError::plain("phản hồi LLM quá lớn"));
        }
        // curl đã giải mã transfer-encoding → không giải mã chunked lần nữa (xem `parse_http_response`).
        let (status, text, retry_after) = parse_http_response(&out.stdout, false)
            .map_err(|e| LlmError::plain(format!("curl trả phản hồi không đọc được: {}", e)))?;
        if status != 200 {
            return Err(http_error(status, &text, retry_after));
        }
        Ok(text)
    })();
    let _ = fs::remove_file(&path);
    result
}

/// Phân tích JSON phản hồi của LLM thành `Turn` (văn bản hoặc yêu cầu gọi công cụ).
fn parse_turn(cfg: &Config, raw_json: &str, started: Instant) -> Result<Turn, String> {
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    let v = Json::parse(raw_json).map_err(|e| format!("phản hồi LLM không phải JSON hợp lệ: {}", e))?;
    if let Some(err) = v.get("error") {
        let msg = match err {
            Json::Str(s) => s.clone(),
            other => other.get("message").and_then(|m| m.as_str()).unwrap_or("").to_string(),
        };
        if !msg.trim().is_empty() {
            return Err(format!("LLM báo lỗi: {}", msg.trim()));
        }
    }
    // Chuẩn OpenAI: choices[0].message
    if let Some(message) = v.get("choices").and_then(|c| c.at(0)).and_then(|c| c.get("message")) {
        if let Some(calls) = message.get("tool_calls").and_then(|t| t.as_array()) {
            let mut parsed: Vec<ToolCall> = Vec::new();
            for (i, call) in calls.iter().enumerate() {
                let func = call.get("function");
                let name = func.and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let arguments = match func.and_then(|f| f.get("arguments")) {
                    Some(Json::Str(s)) => s.clone(),
                    Some(other) => other.stringify(),
                    None => "{}".to_string(),
                };
                let id = call
                    .get("id")
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("call_{}", i + 1));
                parsed.push(ToolCall { id, name: name.to_string(), arguments });
            }
            if !parsed.is_empty() {
                return Ok(Turn::Tools { calls: parsed, model: cfg.model.clone(), ms });
            }
        }
        if let Some(content) = message.get("content").and_then(|c| c.as_str()) {
            let text = content.trim();
            if !text.is_empty() {
                return Ok(Turn::Text { text: text.to_string(), model: cfg.model.clone(), ms });
            }
        }
    }
    // Chuẩn Ollama: message.content
    if let Some(content) = v.get("message").and_then(|m| m.get("content")).and_then(|c| c.as_str()) {
        let text = content.trim();
        if !text.is_empty() {
            return Ok(Turn::Text { text: text.to_string(), model: cfg.model.clone(), ms });
        }
    }
    if let Some(msg) = v.get("message").and_then(|m| m.as_str()) {
        if !msg.trim().is_empty() {
            return Err(format!("LLM báo lỗi: {}", msg.trim()));
        }
    }
    Err("phản hồi LLM không có nội dung trả lời (có thể model đã hết token suy luận)".to_string())
}

/// Gửi một lượt hội thoại tới LLM với cấu hình cho trước (tách riêng để test với server giả).
/// Với transport https, tự điền mã thiết bị ẩn danh (nếu chưa có và không bị tắt) vào bản sao cấu
/// hình để gửi kèm tiêu đề `X-Device-Id` và trường `user`.
pub fn chat_turn(cfg: &Config, profile: Profile, system: &str, msgs: &[Msg], tools: &[ToolSpec]) -> Result<Turn, LlmError> {
    if msgs.is_empty() {
        return Err(LlmError::plain("thiếu lời nhắn người dùng"));
    }
    let mut cfg = cfg.clone();
    if cfg.transport == Transport::Https && cfg.device_id.is_none() {
        cfg.device_id = device_id();
    }
    // Công cụ chỉ gửi cho chuẩn OpenAI; Ollama loopback không nhận `tools` ở đây.
    let effective_tools: &[ToolSpec] = if cfg.style == Style::OpenAi { tools } else { &[] };
    let body = request_body(&cfg, system, msgs, effective_tools);
    let started = Instant::now();
    let raw = match cfg.transport {
        Transport::Https => post_json_curl(&cfg, &body)?,
        Transport::Loopback { .. } => post_json(&cfg, &body)?,
    };
    // Nếu model nền không nhận `reasoning_effort`, bỏ tham số đó và thử lại một lần; lời nhắn
    // hệ thống vẫn giữ hướng dẫn mức suy luận nên thanh trượt luôn có tác dụng.
    let raw = if cfg.reasoning.is_some() {
        match parse_turn(&cfg, &raw, started) {
            Ok(turn) => return Ok(turn),
            Err(e) => {
                let err = e.to_string();
                if !rejected_reasoning(&LlmError::plain(err)) {
                    return Err(LlmError::plain(e));
                }
                cfg.reasoning = None;
                let plain_body = request_body(&cfg, system, msgs, effective_tools);
                match cfg.transport {
                    Transport::Https => post_json_curl(&cfg, &plain_body)?,
                    Transport::Loopback { .. } => post_json(&cfg, &plain_body)?,
                }
            }
        }
    } else {
        raw
    };
    let _ = profile; // hồ sơ model đã nằm trong `system`; giữ tham số để chỗ gọi tự tài liệu hoá
    parse_turn(&cfg, &raw, started).map_err(LlmError::plain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn phan_tich_cau_hinh_kilo_va_chan_dia_chi_nguy_hiem() {
        // Mặc định: Kilo Gateway, chuẩn OpenAI, endpoint chat completions.
        let k = parse_config("https://api.kilo.ai/api/gateway", "kilo-auto/free", "", None).unwrap();
        assert_eq!(k.transport, Transport::Https);
        assert_eq!(k.style, Style::OpenAi);
        assert_eq!(k.endpoint, "https://api.kilo.ai/api/gateway/chat/completions");
        assert!(k.api_key.is_none());

        // Có /v1 hoặc đã là endpoint đầy đủ.
        let k2 = parse_config("https://api.kilo.ai/api/gateway/v1/", "m", "", Some("  ")).unwrap();
        assert_eq!(k2.endpoint, "https://api.kilo.ai/api/gateway/v1/chat/completions");
        assert!(k2.api_key.is_none());
        let k3 = parse_config("https://example.com/v1/chat/completions", "m", "openai", Some("sk-abc")).unwrap();
        assert_eq!(k3.endpoint, "https://example.com/v1/chat/completions");
        assert_eq!(k3.api_key.as_deref(), Some("sk-abc"));
        assert!(parse_config("https://api.kilo.ai/api/gateway", "m", "ollama", None).is_err());
        assert!(parse_config("https://user:pass@api.kilo.ai/x", "m", "", None).is_err());

        // Loopback http: Ollama mặc định, hoặc OpenAI khi có /v1.
        let o = parse_config("http://127.0.0.1:11434", "qwen2.5:0.5b", "", None).unwrap();
        assert_eq!(o.transport, Transport::Loopback { host: IpAddr::V4(Ipv4Addr::LOCALHOST), port: 11434 });
        assert_eq!(o.style, Style::Ollama);
        assert_eq!(o.endpoint, "/api/chat");
        let l = parse_config("http://localhost:8080/v1/", "llama3", "", None).unwrap();
        assert_eq!(l.transport, Transport::Loopback { host: IpAddr::V4(Ipv4Addr::LOCALHOST), port: 8080 });
        assert_eq!(l.style, Style::OpenAi);
        assert_eq!(l.endpoint, "/v1/chat/completions");
        let l2 = parse_config("http://127.0.0.1:8080", "llama3", "openai", None).unwrap();
        assert_eq!(l2.endpoint, "/v1/chat/completions");

        // Chặn mọi địa chỉ không phải loopback hoặc không phải https.
        assert!(parse_config("http://192.168.1.5:11434", "m", "", None).is_err());
        assert!(parse_config("http://api.kilo.ai/api/gateway", "m", "", None).is_err());
        assert!(parse_config("http://example.com:11434", "m", "", None).is_err());
        assert!(parse_config("ftp://127.0.0.1", "m", "", None).is_err());
        assert!(parse_config("http://127.0.0.1:abc", "m", "", None).is_err());
    }

    #[test]
    fn ho_so_model_va_mo_ta_lai_lich() {
        assert_eq!(Profile::from_id("bamboo-2"), Some(Profile::Bamboo2));
        assert_eq!(Profile::from_id("BAMBOO_1"), Some(Profile::Bamboo1));
        assert_eq!(Profile::from_id("gpt"), None);
        assert_eq!(Profile::Bamboo1.id(), "bamboo-1");
        assert!(Profile::Bamboo1.is_free() && !Profile::Bamboo2.is_free());
        // Cả hai lời nhắn hệ thống đều nói "được huấn luyện từ AI"; BAMBOO-2 nói rõ là fork của BAMBOO-1.
        for lang in [Lang::Vi, Lang::En, Lang::Zh] {
            let p1 = system_prompt(Profile::Bamboo1, lang);
            let p2 = system_prompt(Profile::Bamboo2, lang);
            assert!(p1.contains("BAMBOO-1") && p1.contains("BAMBOO-2"), "p1 = {}", p1);
            assert!(p2.contains("BAMBOO-2") && (p2.contains("fork") || p2.contains("分支")), "p2 = {}", p2);
            assert!(p1.contains("AI") && p2.contains("AI"));
        }
        assert!(system_prompt(Profile::Bamboo2, Lang::Vi).contains("fork của BAMBOO-1"));
        assert!(system_prompt(Profile::Bamboo1, Lang::Vi).contains("huấn luyện từ AI"));
        // Mặc định model theo hồ sơ: BAMBOO-1 miễn phí, BAMBOO-2 đổi theo có khoá hay không.
        assert_eq!(default_model_for("https://api.kilo.ai/api/gateway", Profile::Bamboo1, false), "kilo-auto/free");
        assert_eq!(default_model_for("https://api.kilo.ai/api/gateway", Profile::Bamboo2, false), "kilo-auto/small");
        assert_eq!(default_model_for("https://api.kilo.ai/api/gateway", Profile::Bamboo2, true), "kilo-auto/balanced");
        assert_eq!(default_model_for("http://127.0.0.1:11434", Profile::Bamboo2, false), "qwen2.5:0.5b");
    }

    #[test]
    fn body_json_co_ngu_canh_ky_nang_web_va_cong_cu() {
        let cfg = parse_config("https://api.kilo.ai/api/gateway", "kilo-auto/small", "", None).unwrap();
        let kb = vec![("Thủ đô Pháp là gì?".to_string(), "Paris là thủ đô của Pháp.".to_string())];
        let web = vec![("Đa vũ trụ - Wikipedia (https://vi.wikipedia.org/wiki/Đa_vũ_trụ)".to_string(), "Đa vũ trụ là giả thuyết về các vũ trụ song song.".to_string())];
        let ctx = Context { kb: &kb, recent: &[], web: &web, skill: Some(("tom-tat", "Tóm tắt thành 3 gạch đầu dòng.")) };
        let sys = build_system_content(Profile::Bamboo2, Lang::Vi, &ctx);
        assert!(sys.contains("BAMBOO-2") && sys.contains("fork của BAMBOO-1"));
        assert!(sys.contains("Kỹ năng đang dùng: tom-tat") && sys.contains("3 gạch đầu dòng"));
        assert!(sys.contains("Kết quả tìm kiếm web") && sys.contains("vũ trụ song song"));
        assert!(sys.contains("Paris là thủ đô của Pháp."));

        let msgs = vec![Msg::User("Thủ đô \"Pháp\" là gì?\nGiải thích ngắn.".to_string())];
        let tools = vec![ToolSpec {
            name: "bamboo_demo__tinh_toan".to_string(),
            description: "Tính biểu thức".to_string(),
            parameters: r#"{"type":"object","properties":{"expression":{"type":"string"}}}"#.to_string(),
        }];
        let body = request_body(&cfg, &sys, &msgs, &tools);
        assert!(body.contains("\"model\":\"kilo-auto/small\""));
        assert!(body.contains("\"stream\":false") && body.contains("\"max_tokens\":900"));
        assert!(body.contains("Thủ đô \\\"Pháp\\\" là gì?\\nGiải thích ngắn."));
        assert!(body.contains("\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"bamboo_demo__tinh_toan\""));
        assert!(body.contains("\"tool_choice\":\"auto\""));
        // Không có công cụ thì không có trường "tools".
        assert!(!request_body(&cfg, &sys, &msgs, &[]).contains("\"tools\""));
        // Ollama: không gửi tools, dùng num_predict.
        let local = parse_config("http://127.0.0.1:11434", "qwen2.5:0.5b", "", None).unwrap();
        let lb = request_body(&local, "sys", &msgs, &tools);
        assert!(lb.contains("\"num_predict\":900") && !lb.contains("max_tokens") && !lb.contains("\"tools\""));
    }

    #[test]
    fn giai_ma_http_thuong_va_chunked() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
        assert_eq!(parse_http_response(plain, true).unwrap(), (200, "{}".to_string(), None));
        assert_eq!(parse_http_response(plain, false).unwrap(), (200, "{}".to_string(), None));
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(parse_http_response(chunked, true).unwrap(), (200, "hello world".to_string(), None));
        // Đầu ra `curl -i`: curl đã tự giải mã chunked nhưng vẫn in tiêu đề Transfer-Encoding → thân
        // phải giữ nguyên (giải mã lần nữa sẽ báo "chunked bị cắt" với JSON thật — lỗi đã gặp 28/12/2026).
        let curl_out = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"OK\"}}]}";
        assert_eq!(
            parse_http_response(curl_out, false).unwrap(),
            (200, "{\"choices\":[{\"message\":{\"content\":\"OK\"}}]}".to_string(), None)
        );
        let err = b"HTTP/1.1 500 Internal Server Error\r\n\r\n{\"error\":\"boom\"}";
        assert_eq!(parse_http_response(err, true).unwrap().0, 500);
        // 429 kèm Retry-After: đọc được số giây chờ; khối 100 Continue phía trước được bỏ qua.
        let limited = b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 120\r\nContent-Length: 2\r\n\r\n{}";
        assert_eq!(parse_http_response(limited, true).unwrap(), (429, "{}".to_string(), Some(120)));
        let cont = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
        assert_eq!(parse_http_response(cont, true).unwrap(), (200, "{}".to_string(), None));
        assert_eq!(parse_http_response(cont, false).unwrap(), (200, "{}".to_string(), None));
        // 429/503 không kèm Retry-After → tạm nghỉ mặc định 60/30 giây; Retry-After bị chặn trong [10, 900].
        assert_eq!(http_error(429, "rate limit", None).cooldown(), Duration::from_secs(60));
        assert_eq!(http_error(503, "busy", None).cooldown(), Duration::from_secs(30));
        assert_eq!(http_error(429, "rate limit", Some(120)).cooldown(), Duration::from_secs(120));
        assert_eq!(http_error(429, "rate limit", Some(99999)).cooldown(), Duration::from_secs(900));
        assert_eq!(http_error(429, "rate limit", Some(1)).cooldown(), Duration::from_secs(10));
        assert_eq!(http_error(400, "bad request", None).cooldown(), Duration::from_secs(DEFAULT_COOLDOWN_SECS));
    }

    #[test]
    fn phan_tich_phan_hoi_van_ban_tool_calls_va_loi_gateway() {
        let cfg = parse_config("https://api.kilo.ai/api/gateway", "m", "", None).unwrap();
        let t = |s: &str| parse_turn(&cfg, s, Instant::now());

        // Văn bản OpenAI, có "reasoning" đứng trước "content".
        let text = r#"{"choices":[{"message":{"role":"assistant","content":"Paris.","reasoning":"..."}}]}"#;
        match t(text).unwrap() {
            Turn::Text { text, .. } => assert_eq!(text, "Paris."),
            other => panic!("{:?}", other),
        }
        // Văn bản Ollama.
        match t(r#"{"message":{"role":"assistant","content":"Xin chào!"},"done":true}"#).unwrap() {
            Turn::Text { text, .. } => assert_eq!(text, "Xin chào!"),
            other => panic!("{:?}", other),
        }
        // Yêu cầu gọi công cụ: arguments là chuỗi JSON (OpenAI).
        let calls = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_9","type":"function","function":{"name":"bamboo_demo__tinh_toan","arguments":"{\"expression\":\"2+3*4\"}"}},{"type":"function","function":{"name":"bamboo_demo__gio_hien_tai","arguments":{}}}]}}]}"#;
        match t(calls).unwrap() {
            Turn::Tools { calls, .. } => {
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].id, "call_9");
                assert_eq!(calls[0].name, "bamboo_demo__tinh_toan");
                assert_eq!(calls[0].arguments, "{\"expression\":\"2+3*4\"}");
                assert_eq!(calls[1].id, "call_2");
                assert_eq!(calls[1].arguments, "{}");
            }
            other => panic!("{:?}", other),
        }
        // Lỗi dạng chuỗi, dạng đối tượng, content null.
        assert!(t(r#"{"error":"model not found"}"#).unwrap_err().contains("model not found"));
        assert!(t(r#"{"error":{"message":"rate limit exceeded","code":429}}"#).unwrap_err().contains("rate limit exceeded"));
        assert!(t(r#"{"choices":[{"finish_reason":"length","message":{"role":"assistant","content":null,"reasoning":"..."}}]}"#).unwrap_err().contains("không có nội dung"));
        assert!(t("không phải json").is_err());
    }

    #[test]
    fn body_hoi_thoai_co_ket_qua_cong_cu() {
        let cfg = parse_config("https://api.kilo.ai/api/gateway", "m", "", None).unwrap();
        let msgs = vec![
            Msg::User("Mấy giờ rồi?".to_string()),
            Msg::AssistantTools(vec![ToolCall { id: "call_1".to_string(), name: "bamboo_demo__gio_hien_tai".to_string(), arguments: "{}".to_string() }]),
            Msg::ToolResult { id: "call_1".to_string(), content: "21:30 28/12/2026".to_string() },
        ];
        let body = request_body(&cfg, "sys", &msgs, &[]);
        assert!(body.contains("\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bamboo_demo__gio_hien_tai\",\"arguments\":\"{}\"}}]"), "body = {}", body);
        assert!(body.contains("\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"21:30 28/12/2026\""), "body = {}", body);
    }

    #[test]
    fn body_anh_dung_chuan_openai_va_ollama() {
        let img = Image { mime: "image/png".to_string(), data: "iVBORw0KGgo=".to_string() };
        let msgs = vec![Msg::UserImages { text: "Ảnh này có gì?".to_string(), images: vec![img.clone()] }];

        // https (chuẩn OpenAI): content dạng mảng text + image_url data URL.
        let cfg = parse_config("https://api.kilo.ai/api/gateway", "vision-model", "", None).unwrap();
        let body = request_body(&cfg, "sys", &msgs, &[]);
        assert!(body.contains("\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Ảnh này có gì?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\",\"detail\":\"high\"}}]"), "body = {}", body);

        // loopback Ollama: content văn bản + mảng images Base64 thuần.
        let local = parse_config("http://127.0.0.1:11434", "llava", "", None).unwrap();
        let body = request_body(&local, "sys", &msgs, &[]);
        assert!(body.contains("\"content\":\"Ảnh này có gì?\",\"images\":[\"iVBORw0KGgo=\"]"), "body = {}", body);

        // Không có ảnh thì giữ nguyên dạng chuỗi như cũ.
        let plain = vec![Msg::User("Xin chào".to_string())];
        assert!(request_body(&cfg, "sys", &plain, &[]).contains("\"role\":\"user\",\"content\":\"Xin chào\""));
    }

    #[test]
    fn cau_hinh_model_xem_anh_mac_dinh_va_ghi_de_bien_moi_truong() {
        // Không đặt biến môi trường → https dùng kilo-auto/small, loopback dùng llava.
        let d = default_model_for("https://api.kilo.ai/api/gateway", Profile::Bamboo1, false);
        assert_eq!(d, "kilo-auto/free");
        assert_eq!(DEFAULT_VISION_MODEL, "kilo-auto/small");
        assert_eq!(DEFAULT_LOCAL_VISION_MODEL, "llava");
        // Ghi chú ảnh có cả 3 ngôn ngữ, nêu rõ có ảnh và cho phép trả lời chi tiết hơn bình thường.
        assert!(image_note(Lang::Vi).contains("ảnh") && image_note(Lang::En).contains("image") && image_note(Lang::Zh).contains("图片"));
        assert!(image_note(Lang::Vi).contains("chi tiết") && image_note(Lang::Vi).contains("ưu tiên hơn giới hạn độ dài"));
        assert!(image_note(Lang::En).contains("overrides the usual brevity limit") && image_note(Lang::Zh).contains("优先于通常的简短限制"));
        // Danh sách model xem ảnh mặc định: model chính đứng đầu, có dự phòng, không trùng lặp.
        assert_eq!(DEFAULT_VISION_MODELS[0], DEFAULT_VISION_MODEL);
        assert!(DEFAULT_VISION_MODELS.len() >= 2);
        for (i, a) in DEFAULT_VISION_MODELS.iter().enumerate() {
            assert!(!a.trim().is_empty());
            assert!(DEFAULT_VISION_MODELS.iter().skip(i + 1).all(|b| b != a), "trùng model xem ảnh: {}", a);
        }
        // Mặc định https: ít nhất có model chính (khi không đặt biến môi trường).
        if env::var("BAMBOO_VISION_MODELS").is_err() && env::var("BAMBOO_VISION_MODEL").is_err() && env::var("BAMBOO_AI").is_err() {
            let list = vision_configs();
            assert!(list.len() >= 2, "len = {}", list.len());
            assert_eq!(list[0].model, DEFAULT_VISION_MODEL);
            assert!(list.iter().all(|c| c.transport == Transport::Https && c.style == Style::OpenAi));
            assert_eq!(list.first().map(|c| c.model.clone()), Some(DEFAULT_VISION_MODEL.to_string()));
        }
        // Tên model hiển thị cho người dùng không lộ model nền / nhà cung cấp.
        assert_eq!(public_model("kilo-auto/small"), "tự động");
        assert_eq!(public_model("google/gemma-4-26b-a4b-it:free"), "tự động");
        assert_eq!(public_model("llava"), "llava");
        // Dòng trạng thái cho chủ máy cũng không nêu tên gateway / nhà cung cấp.
        let st = format!("{} | {}", status(Profile::Bamboo1), status_vision()).to_lowercase();
        assert!(!st.contains("kilo") && !st.contains("gateway"), "status = {}", st);
    }

    #[test]
    fn goi_server_gia_kiem_tra_khoa_api_va_vong_cong_cu() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut seen: Vec<(String, String)> = Vec::new();
            // Lượt 1: trả tool_calls; lượt 2: trả văn bản cuối cùng.
            for round in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = stream.read(&mut buf).unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                        let len: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                            .unwrap_or(0);
                        if raw.len() >= pos + 4 + len || n == 0 {
                            let body = String::from_utf8_lossy(&raw[pos + 4..]).into_owned();
                            let reply = if round == 0 {
                                r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_7","type":"function","function":{"name":"bamboo_demo__tinh_toan","arguments":"{\"expression\":\"2+3*4\"}"}}]}}]}"#
                            } else {
                                r#"{"choices":[{"message":{"role":"assistant","content":"Kết quả là 14."}}]}"#
                            };
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                reply.len(),
                                reply
                            );
                            stream.write_all(resp.as_bytes()).unwrap();
                            seen.push((head, body));
                            break;
                        }
                    }
                }
            }
            seen
        });
        let cfg = parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-model", "", Some("sk-test-123")).unwrap();
        let tools = vec![ToolSpec { name: "bamboo_demo__tinh_toan".to_string(), description: "Tính toán".to_string(), parameters: "{}".to_string() }];
        let system = build_system_content(Profile::Bamboo2, Lang::Vi, &Context { kb: &[], recent: &[], web: &[], skill: None });
        let mut msgs = vec![Msg::User("2+3*4 bằng mấy?".to_string())];
        let calls = match chat_turn(&cfg, Profile::Bamboo2, &system, &msgs, &tools).unwrap() {
            Turn::Tools { calls, .. } => calls,
            other => panic!("{:?}", other),
        };
        assert_eq!(calls[0].name, "bamboo_demo__tinh_toan");
        msgs.push(Msg::AssistantTools(calls.clone()));
        msgs.push(Msg::ToolResult { id: calls[0].id.clone(), content: "14".to_string() });
        let final_text = match chat_turn(&cfg, Profile::Bamboo2, &system, &msgs, &tools).unwrap() {
            Turn::Text { text, .. } => text,
            other => panic!("{:?}", other),
        };
        assert_eq!(final_text, "Kết quả là 14.");
        let seen = server.join().unwrap();
        let (head0, body0) = &seen[0];
        assert!(head0.contains("authorization: bearer sk-test-123"), "head = {}", head0);
        assert!(head0.starts_with("post /v1/chat/completions"), "head = {}", head0);
        assert!(body0.contains("\"model\":\"mock-model\"") && body0.contains("\"tools\"") && body0.contains("bamboo_demo__tinh_toan"), "body = {}", body0);
        assert!(body0.contains("BAMBOO-2") && body0.contains("2+3*4 bằng mấy?"), "body = {}", body0);
        let body1 = &seen[1].1;
        assert!(body1.contains("\"tool_call_id\":\"call_7\"") && body1.contains("\"content\":\"14\""), "body = {}", body1);
    }

    #[test]
    fn ma_thiet_bi_gui_trong_truong_user_va_tieu_de_curl() {
        // Làm sạch mã: chỉ giữ chữ/số/'-'/'_'/'.', tối đa 64 ký tự, quá ngắn thì bỏ.
        assert_eq!(sanitize_device_id("  ab12-CD_34.ef  "), Some("ab12-CD_34.ef".to_string()));
        assert_eq!(sanitize_device_id("a b\"c<script>"), None);
        assert_eq!(sanitize_device_id("abc"), None);
        assert_eq!(sanitize_device_id("abcdef"), Some("abcdef".to_string()));
        assert_eq!(sanitize_device_id(&"x".repeat(100)), None);
        // Mã sinh ngẫu nhiên: 32 ký tự hex, hai lần khác nhau.
        let g1 = generate_device_id();
        let g2 = generate_device_id();
        assert_eq!(g1.len(), 32);
        assert!(g1.chars().all(|c| c.is_ascii_hexdigit()), "g1 = {}", g1);
        assert_ne!(g1, g2);

        // request_body (chuẩn OpenAI): có mã → thêm trường "user"; không có mã → không có "user".
        let mut cfg = parse_config("https://api.kilo.ai/api/gateway", "m", "", None).unwrap();
        assert!(cfg.device_id.is_none());
        let msgs = vec![Msg::User("Xin chào".to_string())];
        assert!(!request_body(&cfg, "sys", &msgs, &[]).contains("\"user\":"));
        cfg.device_id = Some("dev-abc123".to_string());
        let body = request_body(&cfg, "sys", &msgs, &[]);
        assert!(body.contains("\"stream\":false,\"user\":\"dev-abc123\""), "body = {}", body);
        // Ollama loopback: không có trường "user".
        let local = parse_config("http://127.0.0.1:11434", "qwen2.5:0.5b", "", None).unwrap();
        assert!(!request_body(&local, "sys", &msgs, &[]).contains("\"user\":"));

        // Tệp cấu hình curl: có tiêu đề X-Device-Id (và Authorization nếu có khoá).
        cfg.api_key = Some("sk-test".to_string());
        let conf = curl_config(&cfg, "C:/tmp/body.json");
        assert!(conf.contains("header = \"X-Device-Id: dev-abc123\"\n"), "conf = {}", conf);
        assert!(conf.contains("header = \"Authorization: Bearer sk-test\"\n"), "conf = {}", conf);
        assert!(conf.contains("url = \"https://api.kilo.ai/api/gateway/chat/completions\"\n"), "conf = {}", conf);
        cfg.device_id = None;
        assert!(!curl_config(&cfg, "C:/tmp/body.json").contains("X-Device-Id"));
    }

    #[test]
    fn thoat_chuoi_cho_cau_hinh_curl() {
        assert_eq!(curl_escape(r#"C:\Users\A"B"#), r#"C:\\Users\\A\"B"#);
    }

    #[test]
    fn muc_suy_luan_low_toi_max_gui_reasoning_effort_va_max_tokens() {
        assert_eq!([
            Reasoning::Minimal, Reasoning::Low, Reasoning::Medium, Reasoning::High,
            Reasoning::VeryHigh, Reasoning::Max, Reasoning::Ultra,
        ].len(), 7);
        assert_eq!(Reasoning::from_id("minimal"), Some(Reasoning::Minimal));
        assert_eq!(Reasoning::from_id("low"), Some(Reasoning::Low));
        assert_eq!(Reasoning::from_id("MAX"), Some(Reasoning::Max));
        assert_eq!(Reasoning::from_id("very-high"), Some(Reasoning::VeryHigh));
        assert_eq!(Reasoning::from_id("ultra"), Some(Reasoning::Ultra));
        assert_eq!(Reasoning::from_id("cao"), Some(Reasoning::High));
        assert!(Reasoning::from_id("extreme").is_none());
        let mut cfg = parse_config("https://api.kilo.ai/api/gateway", "demo", "", None).unwrap();
        let msgs = [Msg::User("xin chào".into())];
        for (level, effort, tokens) in [
            (Reasoning::Minimal, "\"low\"", 500),
            (Reasoning::Low, "\"low\"", 800),
            (Reasoning::Medium, "\"medium\"", 1200),
            (Reasoning::High, "\"high\"", 1800),
            (Reasoning::VeryHigh, "\"high\"", 2400),
            (Reasoning::Max, "\"high\"", 3200),
            (Reasoning::Ultra, "\"high\"", 4096),
        ] {
            cfg.reasoning = Some(level);
            let body = request_body(&cfg, "system", &msgs, &[]);
            assert!(body.contains(&format!("\"reasoning_effort\":{}", effort)), "body = {}", body);
            assert!(body.contains(&format!("\"max_tokens\":{}", tokens)), "body = {}", body);
        }
        cfg.reasoning = None;
        let body = request_body(&cfg, "system", &msgs, &[]);
        assert!(!body.contains("reasoning_effort") && body.contains("\"max_tokens\":900"), "body = {}", body);
        assert!(Reasoning::High.hint(Lang::Vi).contains("HIGH"));
        assert!(Reasoning::Ultra.hint(Lang::En).contains("ULTRA"));
        assert!(rejected_reasoning(&LlmError::plain("LLM trả HTTP 400: unsupported parameter reasoning_effort")));
        assert!(!rejected_reasoning(&LlmError::plain("LLM trả HTTP 429: rate limit")));
    }
}
