//! Bộ điều phối BAMBOO-1: tên → thời gian → trò chuyện → lập trình → toán →
//! truy hồi lai (BM25 + BAM) → từ chối trung thực.
//!
//! Quy trình trả lời một câu hỏi:
//!   1. Người dùng tự giới thiệu tên → ghi nhớ tên và chào lại cho thân mật.
//!   2. Bộ luật thời gian (giờ, ngày, thứ theo giờ Việt Nam).
//!   3. Trò chuyện tự nhiên: chào hỏi, cảm xúc, khen chê, chuyện cười, tóm tắt câu trước...
//!   4. Kỹ năng lập trình: nhận diện ngôn ngữ + bài toán, trả về mẫu code soạn sẵn.
//!   5. Máy tính biểu thức (nếu là câu tính toán).
//!   6. Tách token nội dung, sửa lỗi gõ bằng từ vựng, truy vấn BM25 lấy ứng viên;
//!      điểm cuối = 0,62 × BM25_chuẩn_hóa + 0,38 × BAM_Hamming.
//!   7. Chỉ trả lời khi đủ độ phủ IDF và điểm cuối; nếu không, nói thật là chưa biết.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bm25::Bm25;
use crate::context::ContextMemory;
use crate::hdc::{self, Hv};
use crate::kb::{parse_entries, Entry, SEED_CORPUS, SEED_KB};
use crate::lang::{detect, Lang};
use crate::lexicon::Lexicon;
use crate::ngram::Ngram;
use crate::rng::{hash_bytes, Rng};
use crate::text::{fold_norm, fold_token, is_content, is_stopword, tokenize};
use crate::{chat, chat_multi, code, llm, math, mcp, rules, skills, websearch, world};

pub const W_BM25: f32 = 0.62;
pub const W_HDC: f32 = 0.38;
/// Cửa "khớp rộng": độ phủ IDF cao (≥ 60%) và điểm hợp nhất vừa phải.
pub const MIN_FINAL: f32 = 0.36;
pub const MIN_COVERAGE_STRONG: f32 = 0.64;
/// Cửa "khớp sâu": độ phủ IDF trung bình (≥ 42%) nhưng điểm hợp nhất phải mạnh (≥ 0.53).
pub const MIN_COVERAGE: f32 = 0.41;
pub const MIN_MODERATE: f32 = 0.53;
pub const MIN_UNCERTAIN: f32 = 0.22;
const Q_WEIGHT: f32 = 1.0;
const A_WEIGHT: f32 = 0.35;
const HDC_GAIN: f32 = 2.2;
/// Cộng thêm khi mục tri thức có cùng ngôn ngữ với câu hỏi (ưu tiên trả lời đúng ngôn ngữ).
const LANG_BONUS: f32 = 0.06;
/// Cộng thêm khi câu hỏi trùng khớp nguyên văn (sau khi bỏ dấu/chuẩn hoá) với một câu hỏi
/// mẫu của mục — khớp chính xác phải thắng mục chỉ khớp gần đúng (kể cả khi mục đó ngắn hơn
/// nên điểm BM25/HDC cao hơn).
const EXACT_Q_BONUS: f32 = 0.30;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Rule,
    Chat,
    Code,
    Math,
    Knowledge,
    /// Câu trả lời do LLM chạy cục bộ (Ollama/llama.cpp) qua cầu nối HTTP.
    Llm,
    Uncertain,
    Unknown,
}

impl Kind {
    pub fn label(&self) -> &'static str {
        match self {
            Kind::Rule => "luật",
            Kind::Chat => "trò chuyện",
            Kind::Code => "lập trình",
            Kind::Math => "tính toán",
            Kind::Knowledge => "tri thức",
            Kind::Llm => "AI thay thế",
            Kind::Uncertain => "chưa chắc",
            Kind::Unknown => "chưa biết",
        }
    }
}

pub struct Answer {
    pub text: String,
    pub kind: Kind,
    pub doc_id: Option<String>,
    pub score: f32,
    pub coverage: f32,
    pub detail: String,
}

struct Cand {
    doc: u32,
    fin: f32,
    bm25: f32,
    hdc_sim: f32,
    coverage: f32,
    max_idf: f32,
}

/// Phán quyết khi tự kiểm tra một kiến thức ứng viên (trước khi cho vào kho).
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Chưa có mục nào đủ gần → nhận.
    Accept,
    /// Đã có mục trả lời gần như y hệt (kèm id và độ trùng 0..1) → bỏ qua.
    Duplicate(String, f32),
    /// Có mục khớp chủ đề nhưng nội dung khác hẳn → nghi mâu thuẫn, không tự ghi đè.
    Conflict(String, f32),
    /// Câu trả lời quá ngắn hoặc thiếu thông tin → không đủ tiêu chuẩn.
    LowQuality(String),
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // score/similarity/existing phục vụ chẩn đoán và test, không bắt buộc dùng khi chạy
pub struct Assessment {
    pub verdict: Verdict,
    /// Điểm khớp cao nhất với kho hiện có (0 nếu không có ứng viên).
    pub score: f32,
    /// Độ trùng nội dung câu trả lời với mục gần nhất (Jaccard 0..1).
    pub similarity: f32,
    pub existing: Option<String>,
}

/// Tập token nội dung đã bỏ dấu, dùng để đo độ trùng giữa hai câu trả lời.
fn content_set(s: &str) -> HashSet<String> {
    tokenize(s).iter().filter(|t| is_content(t)).map(|t| fold_token(t)).collect()
}

/// Jaccard giữa hai câu trả lời (0 = không chung từ nội dung nào, 1 = trùng khít).
pub fn answer_similarity(a: &str, b: &str) -> f32 {
    let sa = content_set(a);
    let sb = content_set(b);
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = sa.union(&sb).count() as f32;
    inter / union
}

/// Mức bao phủ: câu trả lời ngắn hơn có bao nhiêu phần trăm từ nội dung nằm trong câu dài hơn.
/// Dùng để phân biệt "câu mới chỉ nói thêm chi tiết" (bao phủ cao) với "mâu thuẫn" (bao phủ thấp).
pub fn answer_containment(a: &str, b: &str) -> f32 {
    let sa = content_set(a);
    let sb = content_set(b);
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    inter / sa.len().min(sb.len()) as f32
}

/// Đường dẫn tệp phụ (phiếu đúng/sai, nguồn web) đi kèm tệp ghi nhớ.
/// Ví dụ: `bamboo_memory.tsv` → `bamboo_memory.truth.tsv`.
fn sidecar_path(memory_path: &Path, suffix: &str) -> PathBuf {
    let stem = memory_path.file_stem().and_then(|s| s.to_str()).unwrap_or("bamboo_memory");
    memory_path.with_file_name(format!("{}.{}.tsv", stem, suffix))
}

/// Đọc tệp TSV hai cột `khoá\tgiá trị`, bỏ qua dòng hỏng thay vì làm sập chương trình.
fn load_pairs(path: &Path) -> Vec<(String, String)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

pub struct Engine {
    pub entries: Vec<Entry>,
    bm25: Bm25,
    hvs: Vec<Hv>,
    pub ngram: Ngram,
    pub memory_path: PathBuf,
    pub trace: bool,
    next_learn_id: u32,
    turn: u64,
    user_name: Option<String>,
    last_q: Option<String>,
    last_a: Option<String>,
    /// Bộ nhớ ngữ cảnh hội thoại — sức chứa 1.000.000 token.
    pub context: ContextMemory,
    /// Từ điển vốn từ 3 ngôn ngữ (hơn 231.000 từ).
    pub lexicon: &'static Lexicon,
    /// Ngôn ngữ của câu hỏi gần nhất.
    pub last_lang: Lang,
    /// Phiếu "đúng/sai" của người dùng theo id mục (điểm < 0 thì mục bị ẩn khi truy hồi).
    truth: HashMap<String, i32>,
    truth_path: PathBuf,
    /// URL nguồn của các mục học từ web.
    sources: HashMap<String, String>,
    sources_path: PathBuf,
    /// Hồ sơ model đang chọn: BAMBOO-1 (miễn phí) hoặc BAMBOO-2 (bản test, thông minh hơn).
    pub model: llm::Profile,
    /// Mức suy luận 7 cấp (Minimal → Ultra, kiểu Codex).
    pub reasoning: llm::Reasoning,
    /// Chế độ tia sét ⚡: dùng hồ sơ model nhanh (~1,5×), bỏ tìm kiếm web/MCP để giữ độ trễ thấp
    /// nhưng ép suy luận Ultra; tính 1 credit / token câu trả lời.
    pub turbo: bool,
    /// Cấu hình LLM thay thế cho từng hồ sơ; `None` nghĩa là tắt (BAMBOO chỉ trả lời từ kho tri thức).
    pub llm_bamboo1: Option<llm::Config>,
    pub llm_bamboo2: Option<llm::Config>,
    /// Danh sách cấu hình model xem ảnh — tự động dùng khi người dùng gửi kèm ảnh (BAMBOO lõi
    /// không xem ảnh). Thử lần lượt: model chính → các model dự phòng (khi model trước bị giới hạn
    /// tần suất / quá tải / lỗi). Rỗng nghĩa là tắt xem ảnh.
    pub llm_vision: Vec<llm::Config>,
    /// Cấu hình dự phòng (tùy chọn, `BAMBOO_BACKUP_*`): câu hỏi chữ được thử gửi sang đây khi hồ sơ
    /// chính bị giới hạn tần suất / lỗi. Không dùng cho ảnh (bản dự phòng có thể không xem được ảnh).
    pub llm_backup: Option<llm::Config>,
    /// `false` (mặc định): model đang chọn (BAMBOO-1/BAMBOO-2) trả lời trực tiếp, không qua kho
    /// tri thức nội bộ; kho chỉ dùng dự phòng khi model tắt / tạm nghỉ / gọi lỗi.
    /// `true`: ưu tiên kho tri thức nội bộ như trước (trả lời tức thì, không cần gọi model).
    /// Đặt `BAMBOO_KB_FIRST=1` để mặc định ưu tiên kho cho mọi phiên.
    pub kb_first: bool,
    /// Có tìm kiếm web trước khi nhờ LLM thay thế không (mặc định bật; `BAMBOO_SEARCH=0` để tắt).
    pub web_search: bool,
    /// Có dùng MCP server trong `mcp.json` không (bật khi tệp cấu hình tồn tại).
    pub mcp_enabled: bool,
    /// Các tiến trình MCP server đang chạy (khởi động lười ở lần nhờ LLM thay thế đầu tiên).
    mcp_hub: Option<mcp::McpHub>,
    /// Tạm nghỉ gọi LLM thay thế theo từng hồ sơ sau một lần lỗi, để câu hỏi ngoài phạm vi không phải chờ mạng.
    llm_fail_until: [Option<Instant>; 2],
    /// Tạm nghỉ gọi từng model xem ảnh (song song với `llm_vision`) sau một lần lỗi.
    vision_fail_until: Vec<Option<Instant>>,
    /// Tạm nghỉ gọi cấu hình dự phòng sau một lần lỗi.
    backup_fail_until: Option<Instant>,
}

/// Kiểm tra câu hỏi có đúng ý định mà nhóm mục sinh tự động phục vụ hay không.
/// `id` có tiền tố: w = từ vựng, c = quốc gia – thủ đô, v = động từ bất quy tắc,
/// e = nguyên tố hoá học, m/a/s = nhân/cộng/trừ, q/k/p = bình phương/lập phương/luỹ thừa 2.
fn world_intent_ok(id: &str, raw: &str, fnorm: &str) -> bool {
    let padded = format!(" {} ", fnorm);
    let has = |p: &str| padded.contains(&format!(" {} ", p));
    let kind = id.split('-').next().unwrap_or("");
    match kind {
        "w" => {
            has("tieng anh")
                || has("tieng viet")
                || has("nghia la gi")
                || has("la gi")
                || has("nghia")
                || has("dich")
                || has("what does")
                || has("how do you say")
                || has("mean")
                || has("in vietnamese")
                || raw.contains("怎么说")
                || raw.contains("是什么意思")
                || raw.contains("英文")
                || raw.contains("中文")
        }
        "c" => has("thu do") || has("capital") || raw.contains("首都"),
        "v" => {
            has("qua khu")
                || has("dong tu")
                || has("phan tu")
                || has("past")
                || has("participle")
                || has("tense")
                || raw.contains("过去式")
                || raw.contains("过去分词")
                || raw.contains("原形")
        }
        "e" => {
            has("nguyen to")
                || has("hoa hoc")
                || has("ki hieu")
                || has("element")
                || has("atomic")
                || raw.contains("元素")
                || raw.contains("原子序数")
        }
        "q" | "k" | "p" => {
            has("binh phuong")
                || has("lap phuong")
                || has("mu")
                || has("luy thua")
                || has("squared")
                || has("cubed")
                || has("power")
                || raw.contains("平方")
                || raw.contains("立方")
                || raw.contains("次方")
        }
        "m" | "a" | "s" => {
            has("nhan")
                || has("cong")
                || has("tru")
                || has("times")
                || has("plus")
                || has("minus")
                || has("multiplied")
                || has("bang may")
                || has("bang bao nhieu")
                || raw.contains("乘")
                || raw.contains("加")
                || raw.contains("减")
                || raw.contains("等于")
        }
        _ => true,
    }
}

/// Loại câu hỏi theo từ để hỏi (tiếng Việt / Anh / Trung), dùng để kiểm tra mục tri thức khớp có
/// đúng loại câu hỏi không — ví dụ câu định nghĩa "vũ trụ là gì" không được trả lời bằng mục
/// "vũ trụ bao nhiêu tuổi". `None` = câu dạng từ khoá, không có từ để hỏi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QKind {
    None,
    Def,
    Why,
    Time,
    Place,
    Who,
    How,
    Quant,
    Which,
    YesNo,
}

/// Nhận diện loại câu hỏi từ câu đã bỏ dấu, chữ thường (kết quả `fold_norm`).
fn question_kind(fnorm: &str) -> QKind {
    let f = format!(" {} ", fnorm.trim());
    let has = |p: &str| f.contains(p);
    let ends = |p: &str| fnorm.trim_end().ends_with(p);
    // Thứ tự ưu tiên: định nghĩa → lý do → thời gian → nơi chốn → người → cách → số lượng → lựa chọn → có/không.
    if has(" la gi") || has(" la j ") || ends(" la j") || has(" la chi") || has(" la gj") || has(" la z") || has(" nghia la gi") || has(" nghia la j") || has(" dinh nghia") || has(" what is") || has(" what are") || has(" what s ") || has(" whats ") || has(" who is") || has(" define ") || has(" 是什么") || has(" 是啥") || has(" 什么叫") || has(" 啥是") || has(" 的定义") || has(" 含义") || has(" 意思") {
        return QKind::Def;
    }
    if has(" vi sao") || has(" tai sao") || has(" vi gi ") || ends(" vi gi") || has(" why ") || f.trim_start().starts_with("why ") || has(" 为什么") || has(" 为何") || has(" 为啥") {
        return QKind::Why;
    }
    if has(" khi nao") || has(" bao gio") || has(" nam nao") || has(" thang nao") || has(" ngay nao") || has(" thoi nao") || has(" cach day bao nhieu") || has(" cach day bao lau") || has(" bao nhieu nam truoc") || has(" bao nhieu nam roi") || has(" bao lau roi") || has(" when ") || f.trim_start().starts_with("when ") || has(" what year") || has(" 何时") || has(" 什么时候") || has(" 哪一年") || has(" 几时") || has(" 哪年") {
        return QKind::Time;
    }
    if has(" o dau") || has(" dau ") || has(" noi nao") || has(" where ") || f.trim_start().starts_with("where ") || has(" 哪里") || has(" 哪儿") || has(" 在哪") || has(" 什么地方") {
        return QKind::Place;
    }
    if has(" ai ") || ends(" ai") || has(" who ") || f.trim_start().starts_with("who ") || has(" 谁") {
        return QKind::Who;
    }
    if has(" nhu the nao") || has(" the nao") || has(" lam sao") || has(" lam the nao") || has(" bang cach nao") || has(" how do ") || has(" how does ") || has(" how can ") || has(" how to ") || has(" how did ") || has(" 怎么") || has(" 怎样") || has(" 如何") {
        return QKind::How;
    }
    if has(" bao nhieu") || has(" bao la") || has(" may ") || ends(" may") || has(" how many") || has(" how much") || has(" how old") || has(" how long") || has(" how far") || has(" how tall") || has(" how big") || has(" how high") || has(" how deep") || has(" 多少") || has(" 几") || has(" 多大") || has(" 多长") || has(" 多高") || has(" 多远") || has(" 多重") {
        return QKind::Quant;
    }
    if has(" nao ") || ends(" nao") || has(" which ") || f.trim_start().starts_with("which ") || has(" 哪个") || has(" 哪一个") || has(" 哪种") {
        return QKind::Which;
    }
    if ends(" khong") || has(" phai khong") || has(" dung khong") || has(" duoc khong") || has(" hay khong") || has(" is ") || has(" are ") || has(" does ") || has(" do ") || has(" did ") || has(" can ") || has(" was ") || has(" were ") || ends("吗") || has(" 是否") || has(" 是不是") {
        return QKind::YesNo;
    }
    QKind::None
}

/// Cụm từ hỏi **đếm số lượng** (đã bỏ dấu) — dùng để tách danh từ được hỏi ngay sau cụm từ này
/// ("vũ trụ có bao nhiêu SAO" → "sao"; "how many STARS" → "stars"). Các cụm hỏi mức độ/thời gian
/// ("bao lâu", "bao xa", "how long"…) không nằm ở đây vì chúng hỏi thuộc tính của chủ thể,
/// không có danh từ đếm đứng sau.
const QUANT_MARKERS: &[&[&str]] = &[
    &["bao", "nhieu"],
    &["may"],
    &["how", "many"],
    &["how", "much"],
    &["多少"],
    &["几"],
];

/// Từ chỉ số lượng / đơn vị đo / mốc thời gian — không phải danh từ được hỏi số lượng, nên được
/// bỏ qua khi tìm danh từ đứng sau cụm hỏi ("dài mấy NGHÌN CÂY SỐ", "cách đây bao nhiêu NĂM",
/// "bao nhiêu KM").
const QUANT_SKIP_WORDS: &[&str] = &[
    // số lượng / mức
    "nghin", "tram", "trieu", "ty", "ti", "muoi", "chuc", "phan", "tu", "doi", "ta",
    // thời gian
    "giay", "phut", "gio", "ngay", "tuan", "thang", "nam", "the", "ky", "thap",
    // đơn vị đo
    "km", "kilomet", "met", "cm", "mm", "dm", "kg", "gam", "tan", "yen", "lit", "ml", "dam",
    "hai", "ly", "do", "kcal", "calo", "w", "kw", "v", "a", "hz", "mhz", "ghz", "bit", "byte",
    "kb", "mb", "gb", "tb", "m2", "m3", "mps", "kmh",
    // đơn vị đếm chung
    "lan", "luot", "so", "nguoi",
];

/// Danh từ/từ khoá nội dung đầu tiên đứng sau cụm hỏi số lượng trong câu (đã bỏ dấu), bỏ qua các
/// từ chỉ số lượng/đơn vị đo. `None` nếu câu không có cụm hỏi đếm hoặc sau nó chỉ còn đơn vị
/// ("kéo dài bao lâu", "dài mấy nghìn cây số", "cách đây bao nhiêu năm").
fn quant_head_token(fnorm: &str) -> Option<String> {
    let toks: Vec<&str> = fnorm.split_whitespace().collect();
    let mut i = 0usize;
    while i < toks.len() {
        let mut matched: Option<usize> = None;
        for m in QUANT_MARKERS {
            if i + m.len() <= toks.len() && m.iter().enumerate().all(|(k, w)| toks[i + k] == *w) {
                // Ưu tiên cụm dài nhất tại cùng vị trí ("bao nhiêu" thay vì "bao").
                matched = Some(matched.map_or(m.len(), |cur: usize| cur.max(m.len())));
            }
        }
        if let Some(len) = matched {
            let mut j = i + len;
            while j < toks.len() {
                let t = toks[j];
                // "cây số" (km) là một đơn vị đo — bỏ cả hai token.
                if t == "cay" && j + 1 < toks.len() && toks[j + 1] == "so" {
                    j += 2;
                    continue;
                }
                if QUANT_SKIP_WORDS.contains(&t) || t.chars().all(|c| c.is_ascii_digit()) {
                    j += 1;
                    continue;
                }
                if is_content(t) {
                    return Some(t.to_string());
                }
                j += 1;
            }
            return None;
        }
        i += 1;
    }
    None
}

/// Token chủ thể của một câu hỏi định nghĩa (đầu vào đã bỏ dấu, chuẩn hoá bằng `fold_norm`):
/// các token nội dung đứng trước từ nối định nghĩa ("là", "what", "is", "是"…), bỏ các từ kiểu
/// "định nghĩa". Ví dụ "hố đen vũ trụ là gì" → ["ho", "den", "vu", "tru"]; "vũ trụ là gì" →
/// ["vu", "tru"]; "what is python" → [] (câu tiếng Anh không tách được chủ thể đứng trước).
fn def_subject_tokens(fnorm: &str) -> Vec<String> {
    let mut out = Vec::new();
    for t in fnorm.split_whitespace() {
        if matches!(t, "la" | "what" | "whats" | "is" | "are" | "define" | "是" | "叫" | "叫做") {
            break;
        }
        if matches!(t, "dinh" | "nghia" | "definition" | "的") {
            continue;
        }
        if is_content(t) {
            out.push(t.to_string());
        }
    }
    out
}

/// So khớp hai token đã bỏ dấu: trùng nguyên vẹn, hoặc số nhiều tiếng Anh đơn giản (stars ↔ star,
/// boxes ↔ box). Không so theo tiền tố để tránh nhầm "trụ" (tru) với "truyền" (truyen).
fn same_word(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let strip = |s: &str| -> String {
        if s.len() > 3 && s.ends_with("es") && (s.ends_with("ses") || s.ends_with("xes") || s.ends_with("ches") || s.ends_with("shes")) {
            s[..s.len() - 2].to_string()
        } else if s.len() > 3 && s.ends_with('s') && !s.ends_with("ss") {
            s[..s.len() - 1].to_string()
        } else {
            s.to_string()
        }
    };
    strip(a) == strip(b)
}

/// Mặc định có ưu tiên kho tri thức nội bộ không: bật khi đặt `BAMBOO_KB_FIRST=1` (hoặc
/// true/yes/on). Mặc định (`false`): model đang chọn trả lời trực tiếp, kho chỉ dự phòng.
pub fn env_kb_first() -> bool {
    matches!(
        std::env::var("BAMBOO_KB_FIRST").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

impl Engine {
    pub fn new(memory_path: PathBuf) -> Self {
        // Tệp phụ đặt cạnh tệp ghi nhớ, lấy theo tên tệp ghi nhớ để các phiên/bài test không đụng nhau.
        let truth_path = sidecar_path(&memory_path, "truth");
        let sources_path = sidecar_path(&memory_path, "sources");
        let truth: HashMap<String, i32> = load_pairs(&truth_path)
            .into_iter()
            .filter_map(|(k, v)| v.parse::<i32>().ok().map(|n| (k, n)))
            .collect();
        let sources: HashMap<String, String> = load_pairs(&sources_path).into_iter().collect();
        let mut e = Engine {
            entries: Vec::new(),
            bm25: Bm25::new(),
            hvs: Vec::new(),
            ngram: Ngram::new(),
            memory_path,
            trace: true,
            next_learn_id: 1,
            turn: 0,
            user_name: None,
            last_q: None,
            last_a: None,
            context: ContextMemory::new(),
            lexicon: Lexicon::shared(),
            last_lang: Lang::Vi,
            truth,
            truth_path,
            sources,
            sources_path,
            // Model mặc định: --model / BAMBOO_MODEL (bamboo-1 hoặc bamboo-2), không đặt thì BAMBOO-1.
            model: std::env::var("BAMBOO_MODEL")
                .ok()
                .and_then(|s| llm::Profile::from_id(&s))
                .unwrap_or(llm::Profile::Bamboo1),
            reasoning: std::env::var("BAMBOO_REASONING")
                .ok()
                .and_then(|s| llm::Reasoning::from_id(&s))
                .unwrap_or(llm::Reasoning::Medium),
            turbo: matches!(
                std::env::var("BAMBOO_TURBO").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
                Some("1") | Some("true") | Some("yes") | Some("on")
            ),
            llm_bamboo1: llm::config(llm::Profile::Bamboo1),
            llm_bamboo2: llm::config(llm::Profile::Bamboo2),
            llm_vision: llm::vision_configs(),
            llm_backup: llm::backup_config(),
            // Mặc định: model trả lời trực tiếp; kho tri thức chỉ dự phòng. `BAMBOO_KB_FIRST=1` để
            // ưu tiên kho tri thức (câu trả lời tức thì, không gọi model).
            kb_first: env_kb_first(),
            web_search: websearch::enabled(),
            mcp_enabled: mcp::config_path().is_some(),
            mcp_hub: None,
            llm_fail_until: [None, None],
            vision_fail_until: Vec::new(),
            backup_fail_until: None,
        };
        // Kho biên soạn tay nạp trước; câu hỏi nào trùng y hệt với kho gốc thì mục sinh tự động
        // nhường lại (ví dụ "thủ đô của Việt Nam là gì" đã có mục geo-01).
        let curated = parse_entries(SEED_KB);
        let mut curated_q: std::collections::HashSet<String> = std::collections::HashSet::new();
        for entry in &curated {
            for q in &entry.questions {
                curated_q.insert(fold_norm(q));
            }
        }
        for entry in curated {
            e.add_entry(entry);
        }
        for mut entry in world::build_entries() {
            entry.questions.retain(|q| !curated_q.contains(&fold_norm(q)));
            if !entry.questions.is_empty() {
                e.add_entry(entry);
            }
        }
        if let Ok(text) = fs::read_to_string(&e.memory_path) {
            for mut entry in parse_entries(&text) {
                entry.learned = true;
                if let Some(num) = entry.id.strip_prefix("hoc-").and_then(|s| s.parse::<u32>().ok()) {
                    e.next_learn_id = e.next_learn_id.max(num + 1);
                }
                e.add_entry(entry);
            }
        }
        e.ngram.train_text(SEED_CORPUS);
        e
    }

    fn add_entry(&mut self, entry: Entry) {
        // BM25: câu hỏi trọng số 1.0, câu trả lời 0.35
        let mut fields: Vec<(String, f32)> = Vec::new();
        for q in &entry.questions {
            fields.push((q.clone(), Q_WEIGHT));
        }
        fields.push((entry.answer.clone(), A_WEIGHT));
        let refs: Vec<(&str, f32)> = fields.iter().map(|(s, w)| (s.as_str(), *w)).collect();
        self.bm25.add_doc(&refs);

        // BAM: mã hóa các câu hỏi (ý định) thành siêu vector; câu trả lời không đưa vào
        // để vector đại diện cho "người dùng đang hỏi gì".
        let mut hd: Vec<(String, f32)> = Vec::new();
        for q in &entry.questions {
            for t in tokenize(q) {
                let ft = fold_token(&t);
                let w = if is_stopword(&ft) { 0.25 } else { 1.0 };
                hd.push((ft, w));
            }
        }
        let hrefs: Vec<(&str, f32)> = hd.iter().map(|(s, w)| (s.as_str(), *w)).collect();
        self.hvs.push(hdc::encode(&hrefs));

        // N-gram: chỉ học từ kho tiếng Việt biên soạn tay và kiến thức người dùng dạy
        // (các mục sinh tự động đa ngôn ngữ không cần cho bộ sinh văn bản Markov).
        if !entry.world {
            for q in &entry.questions {
                self.ngram.train_text(q);
            }
            self.ngram.train_text(&entry.answer);
        }

        self.entries.push(entry);
    }

    /// Nạp lại ngữ cảnh từ lịch sử đã lưu của **một cuộc trò chuyện cụ thể** (mỗi request web).
    /// Gọi trước `ask_with_images`: thay toàn bộ bộ nhớ ngữ cảnh của phiên bằng các lượt hỏi–đáp
    /// của tài khoản/cuộc trò chuyện đang mở, để AI nhớ đúng cuộc trò chuyện, không lẫn acc khác.
    pub fn set_context_from(&mut self, turns: &[(String, String)]) {
        self.context = ContextMemory::new();
        self.last_q = None;
        self.last_a = None;
        for (q, a) in turns {
            self.context.push(q, a, detect(q));
            self.last_q = Some(q.clone());
            self.last_a = Some(a.clone());
        }
    }

    pub fn ask(&mut self, raw: &str) -> Answer {
        self.ask_with_images(raw, &[])
    }

    /// Hỏi BAMBOO; nếu `images` không rỗng thì bỏ qua các tầng tri thức/trò chuyện của lõi và
    /// **tự động định tuyến sang model xem ảnh** (bất kể đang chọn BAMBOO-1 hay BAMBOO-2).
    pub fn ask_with_images(&mut self, raw: &str, images: &[llm::Image]) -> Answer {
        let raw = raw.trim();
        let lang = detect(raw);
        self.last_lang = lang;
        if raw.is_empty() && images.is_empty() {
            let text = match lang {
                Lang::En => "Please type a question.",
                Lang::Zh => "请输入一个问题。",
                Lang::Vi => "Bạn hãy nhập một câu hỏi nhé.",
            };
            return Answer {
                text: text.to_string(),
                kind: Kind::Unknown,
                doc_id: None,
                score: 0.0,
                coverage: 0.0,
                detail: String::new(),
            };
        }
        self.turn += 1;
        let seed = hash_bytes(raw.as_bytes(), 0xBA9B_00) ^ self.turn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rng = Rng::new(seed);
        let ans = if images.is_empty() {
            self.answer_inner(raw, lang, &mut rng)
        } else {
            // Ảnh: lõi BAMBOO không có thị giác → luôn nhờ model xem ảnh trả lời.
            match self.llm_fallback(raw, lang, &[], "gửi kèm ảnh", images) {
                Some(a) => a,
                None => Answer {
                    text: match lang {
                        Lang::En => "I can't look at images right now. Please try again in a moment.".to_string(),
                        Lang::Zh => "我现在暂时看不了图片，请稍后再试。".to_string(),
                        Lang::Vi => "Tôi chưa xem được ảnh lúc này. Bạn thử lại sau ít phút nhé.".to_string(),
                    },
                    kind: Kind::Llm,
                    doc_id: None,
                    score: 0.0,
                    coverage: 0.0,
                    detail: "không gọi được model xem ảnh".to_string(),
                },
            }
        };
        // Ghi lượt hỏi–đáp vào bộ nhớ ngữ cảnh (tối đa 1.000.000 token)
        let ctx_q = if images.is_empty() { raw.to_string() } else { format!("[{} ảnh] {}", images.len(), raw) };
        self.context.push(&ctx_q, &ans.text, lang);
        self.last_q = Some(ctx_q);
        self.last_a = Some(ans.text.clone());
        ans
    }

    fn plain(text: String, kind: Kind) -> Answer {
        Answer {
            text,
            kind,
            doc_id: None,
            score: 0.0,
            coverage: 0.0,
            detail: String::new(),
        }
    }

    /// Các tầng trả lời theo thứ tự: giới thiệu tên → thời gian → nhắc lại ngữ cảnh → trò chuyện →
    /// lập trình → toán → truy hồi lai (BM25 + BAM) → từ chối trung thực.
    fn answer_inner(&mut self, raw: &str, lang: Lang, rng: &mut Rng) -> Answer {
        // 1. Người dùng tự giới thiệu tên
        let new_name = if lang == Lang::Vi { chat::extract_name(raw) } else { chat_multi::extract_name(raw, lang) };
        if let Some(name) = new_name {
            let text = if lang == Lang::Vi { chat::name_reply(&name, rng) } else { chat_multi::name_reply(&name, lang, rng) };
            self.user_name = Some(name);
            return Self::plain(text, Kind::Chat);
        }

        let fnorm = fold_norm(raw);

        // 2. Luật thời gian (giờ, ngày, thứ) — giờ Việt Nam UTC+7
        if let Some(text) = rules::try_rule_lang(raw, lang) {
            return Self::plain(text, Kind::Rule);
        }

        // 2b. Nhắc lại điều đã nói trước đó theo chủ đề (bộ nhớ ngữ cảnh)
        if let Some(text) = self.try_context_recall(raw, &fnorm, lang) {
            return Self::plain(text, Kind::Chat);
        }

        // 3. Trò chuyện tự nhiên
        if lang == Lang::Vi {
            let ctx = chat::Ctx {
                user_name: self.user_name.as_deref(),
                last_q: self.last_q.as_deref(),
                last_a: self.last_a.as_deref(),
            };
            if let Some(text) = chat::try_chat(&fnorm, rng, &ctx) {
                return Self::plain(text, Kind::Chat);
            }
        } else {
            let ctx = chat_multi::Ctx {
                user_name: self.user_name.as_deref(),
                last_q: self.last_q.as_deref(),
                last_a: self.last_a.as_deref(),
            };
            if let Some(text) = chat_multi::try_chat(raw, lang, rng, &ctx) {
                return Self::plain(text, Kind::Chat);
            }
        }

        // 4. Kỹ năng lập trình: viết code mẫu (giải thích theo ngôn ngữ câu hỏi)
        if let Some(text) = code::try_answer_lang(raw, lang) {
            return Self::plain(text, Kind::Code);
        }

        // 5. Toán
        if let Some(text) = math::try_answer_lang(raw, lang) {
            return Self::plain(text, Kind::Math);
        }

        // 5b. Model đang chọn (BAMBOO-1/BAMBOO-2) trả lời trực tiếp — không qua kho tri thức nội bộ.
        // Kho chỉ dùng dự phòng khi model tắt / đang tạm nghỉ / gọi lỗi (hoặc khi bật ưu tiên kho
        // bằng `BAMBOO_KB_FIRST=1` / nút "Ưu tiên kho tri thức" trên giao diện).
        if !self.kb_first {
            if let Some(ans) = self.llm_fallback(raw, lang, &[], "model trả lời trực tiếp", &[]) {
                return ans;
            }
        }

        // 6. Truy hồi tri thức (ưu tiên kho, hoặc dự phòng khi không gọi được model)
        let (content, cands) = self.retrieve(raw, lang);
        if content.is_empty() {
            let detail = "câu hỏi không có từ khóa nội dung";
            if let Some(ans) = self.llm_fallback(raw, lang, &[], detail, &[]) {
                return ans;
            }
            return self.unknown(raw, detail, lang);
        }

        // Chỉ giữ ứng viên thực sự khớp câu hỏi (đúng loại câu hỏi + đủ từ khoá chính). Ứng viên
        // "lạc đề" bị loại để câu hỏi được chuyển cho model đang chọn (BAMBOO-1/BAMBOO-2) trả lời,
        // thay vì kho tri thức trả lời nhầm bằng một mục chỉ tình cờ trùng vài từ khoá.
        let fnorm_q = fold_norm(raw);
        let q_tokens: Vec<String> = content.iter().map(|t| fold_token(t)).collect();
        let cands: Vec<Cand> = cands
            .into_iter()
            .filter(|c| self.cand_matches_question(&fnorm_q, &q_tokens, &self.entries[c.doc as usize]))
            .collect();

        if let Some(best) = cands.first() {
            let detail = format!(
                "bm25={:.2} hdc={:+.2} phủ={:.2} neo={:.1}",
                best.bm25, best.hdc_sim, best.coverage, best.max_idf
            );
            let strong = best.coverage >= MIN_COVERAGE_STRONG && best.fin >= MIN_FINAL;
            let moderate = best.coverage >= MIN_COVERAGE && best.fin >= MIN_MODERATE;
            if strong || moderate {
                let entry = &self.entries[best.doc as usize];
                return Answer {
                    text: entry.answer.clone(),
                    kind: Kind::Knowledge,
                    doc_id: Some(entry.id.clone()),
                    score: best.fin,
                    coverage: best.coverage,
                    detail,
                };
            }
            // Gần đúng nhưng chưa đủ tự tin: nhờ LLM thay thế (nếu bật), không thì hỏi lại cho chắc
            if best.coverage >= 0.45 && best.fin >= MIN_UNCERTAIN {
                if let Some(ans) = self.llm_fallback(raw, lang, &cands, &detail, &[]) {
                    return ans;
                }
                let entry = &self.entries[best.doc as usize];
                let text = match lang {
                    Lang::Vi => format!(
                        "Tôi chưa đủ tự tin để trả lời. Có phải bạn muốn hỏi: \"{}\"?\n        Nếu đúng, hãy hỏi rõ hơn, hoặc dạy tôi bằng lệnh /hoc.",
                        entry.questions[0]
                    ),
                    Lang::En => format!(
                        "I'm not confident enough to answer that. Did you mean: \"{}\"?\n        If so, please ask more clearly, or teach me with /hoc.",
                        entry.questions[0]
                    ),
                    Lang::Zh => format!("我还不确定答案。你想问的是不是：“{}”？\n        如果是，请说得更清楚一些，或者用 /hoc 教我。", entry.questions[0]),
                };
                return Answer {
                    text,
                    kind: Kind::Uncertain,
                    doc_id: None,
                    score: best.fin,
                    coverage: best.coverage,
                    detail,
                };
            }
            if let Some(ans) = self.llm_fallback(raw, lang, &cands, &detail, &[]) {
                return ans;
            }
            return self.unknown(raw, &detail, lang);
        }
        let detail = "không có ứng viên nào khớp từ khóa";
        if let Some(ans) = self.llm_fallback(raw, lang, &cands, detail, &[]) {
            return ans;
        }
        self.unknown(raw, detail, lang)
    }

    /// Khi kho tri thức không đủ tự tin (hoặc người dùng gửi kèm ảnh): nhờ LLM thay thế trả lời kèm
    /// ngữ cảnh — kho tri thức gần nhất, kết quả tìm kiếm web, kỹ năng khớp câu hỏi và công cụ MCP
    /// (nếu có). Có ảnh thì **luôn** dùng model xem ảnh (`llm_vision`), bỏ qua tìm kiếm web, kho tri
    /// thức và công cụ MCP. Trả `None` khi đang tắt, đang tạm nghỉ vì lỗi trước đó, hoặc gọi lỗi —
    /// khi đó BAMBOO giữ nguyên câu trả lời trung thực của mình.
    fn llm_fallback(&mut self, raw: &str, lang: Lang, cands: &[Cand], detail: &str, images: &[llm::Image]) -> Option<Answer> {
        let profile = self.model;
        let vision = !images.is_empty();
        let turbo = self.turbo && !vision;
        // Chế độ tia sét dùng hồ sơ model nhanh nhất (BAMBOO-2) để rút ngắn độ trễ ~1,5×;
        // bình thường dùng đúng hồ sơ người dùng chọn. Có ảnh thì dùng danh sách model xem ảnh.
        let text_primary: Option<(llm::Config, usize)> = if vision {
            None
        } else if turbo {
            self.llm_bamboo2.clone().map(|c| (c, 1usize))
                .or_else(|| self.llm_bamboo1.clone().map(|c| (c, 0usize)))
        } else {
            Some(match profile {
                llm::Profile::Bamboo1 => (self.llm_bamboo1.clone()?, 0usize),
                llm::Profile::Bamboo2 => (self.llm_bamboo2.clone()?, 1usize),
            })
        };
        let now = Instant::now();
        // Các cấu hình sẽ thử, kèm "ô" tạm nghỉ riêng (`Some(0|1)` = hồ sơ chữ, `Some(2 + i)` = model
        // xem ảnh thứ i, `None` = cấu hình dự phòng chữ). Bỏ qua cấu hình đang tạm nghỉ; nếu tất cả
        // đang tạm nghỉ thì thôi (BAMBOO giữ câu trả lời trung thực của mình, không chờ mạng).
        let cooling = |until: Option<Instant>| matches!(until, Some(t) if now < t);
        let mut attempts: Vec<(llm::Config, Option<usize>)> = Vec::new();
        if vision {
            for (vi, cfg) in self.llm_vision.iter().enumerate() {
                if !cooling(self.vision_fail_until.get(vi).copied().flatten()) {
                    attempts.push((cfg.clone(), Some(2 + vi)));
                }
            }
        } else if let Some((mut cfg, idx)) = text_primary {
            let effort = if turbo { llm::Reasoning::Ultra } else { self.reasoning };
            cfg.reasoning = Some(effort);
            if !cooling(self.llm_fail_until[idx]) {
                attempts.push((cfg, Some(idx)));
            }
            // Cấu hình dự phòng chỉ dành cho câu hỏi chữ (bản dự phòng có thể không xem được ảnh).
            if let Some(b) = self.llm_backup.clone() {
                if !cooling(self.backup_fail_until) {
                    let mut b = b;
                    b.reasoning = Some(effort);
                    attempts.push((b, None));
                }
            }
        }
        if attempts.is_empty() {
            return None;
        }
        let who = if vision { "model xem ảnh" } else if turbo { "tia sét" } else { profile.name() };

        // 1. Tìm kiếm web: chỉ cho câu hỏi chữ; tia sét bỏ qua để phản hồi nhanh hơn.
        let web_items: Vec<(String, String)> = if !vision && !turbo && self.web_search && websearch::enabled() && websearch::should_search(raw) {
            websearch::search_and_read(raw, 3, 1)
        } else {
            Vec::new()
        };

        // 2. Kỹ năng khớp nhất trong thư mục skills/ (ví dụ "tóm tắt ảnh này" khớp kỹ năng tóm tắt).
        let all_skills = skills::load_all();
        let matched = skills::match_skill(&all_skills, raw);

        // 3. Công cụ MCP: khởi động các server trong mcp.json ở lần đầu cần dùng. Không gửi công cụ
        //    cho model xem ảnh (nhiều model thị giác không hỗ trợ tools).
        let tools: Vec<llm::ToolSpec> = if vision || turbo {
            Vec::new()
        } else {
            if self.mcp_enabled && self.mcp_hub.is_none() {
                let hub = mcp::McpHub::start_default();
                if self.trace {
                    for e in &hub.errors {
                        eprintln!("[mcp] {}", e);
                    }
                }
                self.mcp_hub = Some(hub);
            }
            self.mcp_hub.as_ref().map(|h| h.tool_specs()).unwrap_or_default()
        };

        // 4. Ngữ cảnh RAG: mục tri thức gần nhất + hội thoại gần đây.
        let kb: Vec<(String, String)> = if vision {
            Vec::new()
        } else {
            cands
                .iter()
                .take(3)
                .filter_map(|c| {
                    let e = self.entries.get(c.doc as usize)?;
                    Some((e.questions.first()?.clone(), e.answer.clone()))
                })
                .collect()
        };
        let recent = self.context.recent(3);
        let ctx = llm::Context {
            kb: &kb,
            recent: &recent,
            web: &web_items,
            skill: matched.map(|s| (s.name.as_str(), s.instructions.as_str())),
        };
        let mut system = llm::build_system_content(profile, lang, &ctx);
        if vision {
            system.push_str(llm::image_note(lang));
        } else if turbo {
            system.push_str(llm::Reasoning::Ultra.hint(lang));
            system.push_str("\nChế độ TIA SÉT ⚡: suy nghĩ cực sâu nhưng phản hồi nhanh, đi thẳng vào kết luận đã kiểm chứng, không lan man.");
        } else {
            system.push_str(self.reasoning.hint(lang));
        }

        // 5. Lời nhắn đầu tiên. Với câu chữ: đưa các lượt hỏi–đáp gần nhất của cuộc trò chuyện
        //    thành tin nhắn user/assistant thật (không chỉ nhúng vào system prompt) để model nhận
        //    ngữ cảnh rõ ràng. Với ảnh: người dùng không gõ chữ thì dùng câu mô tả mặc định.
        let mut base_msgs: Vec<llm::Msg> = if vision {
            Vec::new()
        } else {
            self.context.recent(6).into_iter()
                .flat_map(|(q, a)| vec![llm::Msg::User(q), llm::Msg::Assistant(a)])
                .collect()
        };
        if vision {
            let q = if raw.trim().is_empty() {
                llm::default_image_question(lang).to_string()
            } else {
                raw.trim().to_string()
            };
            base_msgs.push(llm::Msg::UserImages { text: q, images: images.to_vec() });
        } else {
            base_msgs.push(llm::Msg::User(raw.trim().to_string()));
        }

        let mut total_ms = 0.0f64;
        for (cfg, slot) in &attempts {
            let is_backup = slot.is_none();
            // 6. Vòng hội thoại với LLM: nếu model yêu cầu gọi công cụ MCP thì thực thi rồi gửi kết quả
            //    lại (tối đa 4 lượt; lượt cuối không gửi công cụ để buộc model trả lời bằng văn bản).
            let mut msgs = base_msgs.clone();
            let can_tools = !tools.is_empty() && cfg.style == llm::Style::OpenAi;
            let max_rounds: usize = if can_tools { 4 } else { 1 };
            let mut failure: Option<llm::LlmError> = None;
            for round in 0..max_rounds {
                let offer: &[llm::ToolSpec] = if !can_tools || round + 1 == max_rounds { &[] } else { &tools };
                match llm::chat_turn(cfg, profile, &system, &msgs, offer) {
                    Ok(llm::Turn::Text { text, model, ms }) => {
                        total_ms += ms;
                        self.note_fail(*slot, None);
                        if self.trace {
                            eprintln!(
                                "[llm] {} trả lời ({} · {:.0} ms){}",
                                who,
                                llm::public_model(&model),
                                total_ms,
                                if is_backup { " · dự phòng" } else { "" }
                            );
                        }
                        // Chi tiết công khai chỉ nêu tên model BAMBOO đang chọn (BAMBOO-1/BAMBOO-2);
                        // khi có ảnh ghi rõ "(xem ảnh)"; không lộ model nền hay nhà cung cấp.
                        let mut d = format!("{} · {} {:.0} ms", detail, profile.name(), total_ms);
                        if vision {
                            d.push_str(" (xem ảnh)");
                        }
                        if turbo {
                            d.push_str(" · tia sét");
                        }
                        if is_backup || matches!(slot, Some(s) if *s >= 3) {
                            d.push_str(" · dự phòng");
                        }
                        if let Some(s) = matched {
                            d.push_str(&format!(" · kỹ năng={}", s.name));
                        }
                        if !web_items.is_empty() {
                            d.push_str(&format!(" · web={} nguồn", web_items.len()));
                        }
                        if !tools.is_empty() && !is_backup {
                            d.push_str(&format!(" · mcp={} công cụ", tools.len()));
                        }
                        return Some(Answer { text, kind: Kind::Llm, doc_id: None, score: 0.0, coverage: 0.0, detail: d });
                    }
                    Ok(llm::Turn::Tools { calls, model, ms }) => {
                        total_ms += ms;
                        if self.trace {
                            eprintln!("[mcp] {} yêu cầu {} công cụ: {}", llm::public_model(&model), calls.len(), calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", "));
                        }
                        msgs.push(llm::Msg::AssistantTools(calls.clone()));
                        for c in &calls {
                            let out = match self.mcp_hub.as_mut() {
                                Some(h) => h.call(&c.name, &c.arguments),
                                None => format!("LỖI: chưa kết nối MCP server nào để gọi '{}'", c.name),
                            };
                            msgs.push(llm::Msg::ToolResult { id: c.id.clone(), content: out });
                        }
                    }
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
            }
            // Cấu hình vừa thử thất bại (lỗi, hoặc chỉ đòi gọi công cụ): tạm nghỉ theo thời gian dịch
            // vụ gợi ý (`Retry-After` khi bị giới hạn tần suất), rồi thử cấu hình kế tiếp nếu có.
            let cooldown = failure.as_ref().map(|e| e.cooldown()).unwrap_or_else(|| Duration::from_secs(20));
            let until = Some(Instant::now() + cooldown);
            self.note_fail(*slot, until);
            if self.trace {
                let tag = if is_backup || matches!(slot, Some(s) if *s >= 3) { " (dự phòng)" } else { "" };
                match &failure {
                    Some(e) => eprintln!("[llm] không gọi được {}{}: {}", who, tag, e),
                    None => eprintln!("[llm] {} chỉ yêu cầu gọi công cụ mà không trả lời văn bản", who),
                }
            }
        }
        None
    }

    /// Ghi nhớ thời điểm tạm nghỉ gọi model: `Some(0|1)` = hồ sơ chữ BAMBOO-1/BAMBOO-2,
    /// `Some(2 + i)` = model xem ảnh thứ i, `None` = cấu hình dự phòng.
    fn note_fail(&mut self, slot: Option<usize>, when: Option<Instant>) {
        match slot {
            None => self.backup_fail_until = when,
            Some(i) if i < 2 => self.llm_fail_until[i] = when,
            Some(i) => {
                let vi = i - 2;
                if vi < self.llm_vision.len() {
                    if self.vision_fail_until.len() < self.llm_vision.len() {
                        self.vision_fail_until.resize(self.llm_vision.len(), None);
                    }
                    self.vision_fail_until[vi] = when;
                }
            }
        }
    }

    /// Tra cứu bộ nhớ ngữ cảnh theo chủ đề: "lúc nãy tôi nói gì về X" /
    /// "what did I say about X" / "我之前说了什么关于X".
    fn try_context_recall(&self, raw: &str, fnorm: &str, lang: Lang) -> Option<String> {
        let topic: String = match lang {
            Lang::Vi => {
                let mut found = None;
                for p in ["luc nay toi noi gi ve ", "luc nay toi hoi gi ve ", "toi da noi gi ve ", "nho lai giup toi ve ", "luc truoc toi noi gi ve "] {
                    if let Some(rest) = fnorm.strip_prefix(p) {
                        // Bỏ danh từ đệm phía trước để từ khoá còn lại sắc nét hơn:
                        // "về nước Pháp" → "Pháp", "về chuyện ẩm thực" → "ẩm thực".
                        let mut t = rest.trim();
                        for lead in ["nuoc ", "dat nuoc ", "chuyen ", "cau chuyen ", "van de ", "chu de ", "mon ", "cai "] {
                            if let Some(r) = t.strip_prefix(lead) {
                                t = r.trim();
                                break;
                            }
                        }
                        found = Some(t.to_string());
                        break;
                    }
                }
                found?
            }
            Lang::En => {
                let low = fnorm;
                let mut found = None;
                for p in ["what did i say about ", "what did i ask about ", "what did we talk about ", "what did i mention about "] {
                    if let Some(rest) = low.strip_prefix(p) {
                        found = Some(rest.trim().trim_end_matches('?').to_string());
                        break;
                    }
                }
                found?
            }
            Lang::Zh => {
                let s: String = raw.trim().chars().filter(|c| !c.is_whitespace()).collect();
                let s = s.trim_end_matches(['？', '?', '。', '.', '！', '!']);
                let mut found = None;
                for p in ["我之前说了什么关于", "我刚才说了什么关于", "我之前问了什么关于", "我之前说过什么关于", "我前面说了什么关于"] {
                    if let Some(rest) = s.strip_prefix(p) {
                        found = Some(rest.trim_end_matches('的').to_string());
                        break;
                    }
                }
                found?
            }
        };
        if topic.is_empty() {
            return None;
        }
        match self.context.search(&topic, 1) {
            Some((turn, _)) => Some(match lang {
                Lang::Vi => format!("Lúc nãy bạn có nhắc đến chủ đề này. Bạn hỏi: \"{}\"\nMình đã trả lời: {}", turn.q, turn.a),
                Lang::En => format!("Earlier you asked: \"{}\"\nMy answer was: {}", turn.q, turn.a),
                Lang::Zh => format!("你之前问过：“{}”\n我的回答是：{}", turn.q, turn.a),
            }),
            None => Some(match lang {
                Lang::Vi => format!("Mình chưa thấy chủ đề \"{}\" trong {} lượt hội thoại đã ghi nhớ.", topic, self.context.len()),
                Lang::En => format!("I couldn't find \"{}\" in the {} turns stored in my context memory.", topic, self.context.len()),
                Lang::Zh => format!("在我记住的 {} 轮对话里没有找到“{}”。", self.context.len(), topic),
            }),
        }
    }

    /// Kiểm tra mục tri thức ứng viên có thực sự trả lời đúng câu người dùng hỏi không:
    /// 1) phải chung ít nhất một từ khoá nội dung với câu hỏi mẫu của mục;
    /// 2) câu hỏi **định nghĩa** ("X là gì") hoặc **hỏi số lượng** ("X có bao nhiêu Y") chỉ khớp với
    ///    câu hỏi mẫu cùng loại — câu định nghĩa không được trả lời bằng mục "X bao nhiêu tuổi",
    ///    và ngược lại; các loại khác (khi nào, ở đâu, ai, vì sao…) được nới lỏng vì cùng một sự
    ///    thật có thể hỏi bằng nhiều cách ("ở đâu" ≈ "thành phố nào");
    /// 3) với câu hỏi đếm số lượng, danh từ đứng ngay sau cụm hỏi ("… bao nhiêu SAO") phải có
    ///    trong câu hỏi mẫu — "vũ trụ có bao nhiêu sao" không khớp mục "vũ trụ bao nhiêu tuổi";
    /// 4) câu hỏi mẫu khớp phải đạt ít nhất 3/4 số từ khoá chung của câu hỏi mẫu khớp nhất nói
    ///    chung — tránh việc một câu hỏi mẫu chỉ tình cờ trùng một từ ("vũ trụ" ≈ "vụ nổ") vẫn
    ///    được nhận;
    /// 5) với câu hỏi định nghĩa, chủ thể của câu hỏi mẫu không được rộng hơn chủ thể câu người
    ///    dùng hỏi — "vũ trụ là gì" không khớp "hố đen vũ trụ là gì" hay "vũ trụ nghĩa mặt chữ là gì".
    /// Mục có nhiều câu hỏi mẫu: chỉ cần **một** câu thoả cả 5 điều kiện.
    /// Câu dạng từ khoá (không có từ để hỏi) giữ cách khớp cũ: chỉ cần chung ít nhất một từ khoá.
    fn cand_matches_question(&self, fnorm_q: &str, q_tokens: &[String], entry: &Entry) -> bool {
        if entry.questions.is_empty() || q_tokens.is_empty() {
            return false;
        }
        let qk = question_kind(fnorm_q);
        let head = if qk == QKind::Quant { quant_head_token(fnorm_q) } else { None };
        let def_subject = if qk == QKind::Def { def_subject_tokens(fnorm_q) } else { Vec::new() };
        let mut max_shared = 0usize;
        let mut best_ok = 0usize;
        for q in &entry.questions {
            let fq = fold_norm(q);
            let qt: Vec<String> = tokenize(q).into_iter().filter(|t| is_content(t)).map(|t| fold_token(&t)).collect();
            let shared = q_tokens.iter().filter(|t| qt.iter().any(|x| same_word(t, x))).count();
            if shared == 0 {
                continue;
            }
            if shared > max_shared {
                max_shared = shared;
            }
            let ek = question_kind(&fq);
            if matches!(qk, QKind::Def | QKind::Quant) && ek != QKind::None && ek != qk {
                continue;
            }
            if let Some(h) = &head {
                if !qt.iter().any(|x| same_word(h, x)) {
                    continue;
                }
            }
            // Câu định nghĩa: chủ thể của câu hỏi mẫu không được rộng hơn / khác chủ thể câu
            // người dùng hỏi — "vũ trụ là gì" không khớp mục "hố đen vũ trụ là gì" (thừa "hố đen")
            // hay "vũ trụ nghĩa mặt chữ là gì" (thừa "mặt chữ").
            if !def_subject.is_empty() {
                let se = def_subject_tokens(&fq);
                if !se.is_empty() && !se.iter().all(|x| def_subject.iter().any(|t| same_word(t, x))) {
                    continue;
                }
            }
            if shared > best_ok {
                best_ok = shared;
            }
        }
        max_shared > 0 && best_ok > 0 && best_ok * 4 >= max_shared * 3
    }

    /// Truy hồi ứng viên: BM25 đề xuất, BAM chấm lại, hợp nhất điểm và sắp xếp giảm dần.
    fn retrieve(&self, raw: &str, lang: Lang) -> (Vec<String>, Vec<Cand>) {
        let toks = tokenize(raw);
        let content: Vec<String> = toks.iter().filter(|t| is_content(t)).cloned().collect();
        if content.is_empty() {
            return (content, Vec::new());
        }

        // Sửa lỗi gõ: token không có trong từ vựng được thay bằng từ gần nhất (nếu có).
        // Ưu tiên từ vựng kho tri thức (BM25); nếu không có, thử từ điển vốn từ (lexicon).
        let mut corrected: Vec<String> = Vec::with_capacity(content.len());
        for t in &content {
            let ft = fold_token(t);
            let fix = if self.bm25.has(&ft) {
                None
            } else {
                match self.bm25.suggest(&ft) {
                    Some(fix) => Some(fix),
                    None => {
                        let lower = t.to_lowercase();
                        if self.lexicon.contains(lang, &lower) {
                            None
                        } else {
                            self.lexicon.suggest(lang, &ft)
                        }
                    }
                }
            };
            match fix {
                Some(fix) => corrected.push(fix),
                None => corrected.push(t.clone()),
            }
        }

        let hits = self.bm25.search(&corrected);

        // Siêu vector truy vấn: token nội dung (đã sửa lỗi gõ) trọng số 1.0, từ dừng 0.25
        let mut seq: Vec<(String, f32)> = Vec::with_capacity(toks.len());
        let mut ci = 0usize;
        for t in &toks {
            let ft = fold_token(t);
            let is_c = is_content(t);
            if is_c {
                let ct = corrected.get(ci).cloned().unwrap_or_else(|| t.clone());
                ci += 1;
                seq.push((fold_token(&ct), 1.0));
            } else {
                seq.push((ft, 0.25));
            }
        }
        let srefs: Vec<(&str, f32)> = seq.iter().map(|(s, w)| (s.as_str(), *w)).collect();
        let qv = hdc::encode(&srefs);

        let mut cands: Vec<Cand> = Vec::with_capacity(hits.len());
        let fnorm_raw = fold_norm(raw);
        for h in &hits {
            let entry = &self.entries[h.doc as usize];
            // Người dùng đã đánh dấu mục này là sai → không dùng để trả lời nữa.
            if self.truth.get(&entry.id).copied().unwrap_or(0) < 0 {
                continue;
            }
            // Mục sinh tự động chỉ được xét khi câu hỏi có ý định tương ứng (hỏi nghĩa từ,
            // thủ đô, quá khứ động từ, nguyên tố, số học...) để không trả lời nhầm câu ngoài phạm vi.
            if entry.world && !world_intent_ok(&entry.id, raw, &fnorm_raw) {
                continue;
            }
            let sim = hdc::similarity(&qv, &self.hvs[h.doc as usize]);
            let hdc_s = (((sim + 1.0) * 0.5 - 0.5) * HDC_GAIN).clamp(0.0, 1.0);
            let mut fin = W_BM25 * h.norm + W_HDC * hdc_s;
            if entry.lang == lang {
                fin += LANG_BONUS;
            }
            if entry.questions.iter().any(|q| fold_norm(q) == fnorm_raw) {
                fin += EXACT_Q_BONUS;
            }
            cands.push(Cand {
                doc: h.doc,
                fin,
                bm25: h.norm,
                hdc_sim: sim,
                coverage: h.coverage,
                max_idf: h.max_idf,
            });
        }
        cands.sort_by(|a, b| b.fin.partial_cmp(&a.fin).unwrap_or(Ordering::Equal));
        (content, cands)
    }

    fn unknown(&self, raw: &str, detail: &str, lang: Lang) -> Answer {
        let text = match lang {
            Lang::Vi => format!(
                "Tôi chưa biết câu này. Bạn có thể dạy tôi:\n        /hoc {} => <câu trả lời>",
                raw
            ),
            Lang::En => format!(
                "I don't know this one yet. You can teach me:\n        /hoc {} => <answer>",
                raw
            ),
            Lang::Zh => format!("这个我还不知道。你可以教我：\n        /hoc {} => <答案>", raw),
        };
        Answer {
            text,
            kind: Kind::Unknown,
            doc_id: None,
            score: 0.0,
            coverage: 0.0,
            detail: detail.to_string(),
        }
    }

    /// Dạy kiến thức mới: thêm vào bộ nhớ ngay và ghi nối vào tệp.
    /// Trả về (id, đã_ghi_đĩa_thành_công).
    pub fn teach(&mut self, question: &str, answer: &str) -> Result<(String, bool), String> {
        let q = question.trim();
        let a = answer.replace(['\r', '\n'], " ").replace("=>", "->").replace('|', "/");
        let a = a.trim().to_string();
        if q.is_empty() || a.is_empty() {
            return Err("Câu hỏi và câu trả lời không được để trống.".to_string());
        }
        let id = format!("hoc-{:03}", self.next_learn_id);
        self.next_learn_id += 1;
        let entry = Entry {
            id: id.clone(),
            questions: vec![q.to_string()],
            answer: a.clone(),
            learned: true,
            lang: detect(q),
            world: false,
        };
        self.add_entry(entry);
        let line = format!("{} :: {} => {}\n", id, q, a);
        let saved = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.memory_path)
            .and_then(|mut f| f.write_all(line.as_bytes()))
            .is_ok();
        Ok((id, saved))
    }

    /// Tự kiểm tra một kiến thức ứng viên (thường lấy từ web) trước khi cho vào kho:
    /// quá ngắn → loại; trùng câu hỏi/câu trả lời với mục đã có → bỏ qua; cùng chủ đề nhưng
    /// nội dung khác hẳn → nghi mâu thuẫn, không tự ghi đè.
    pub fn assess_candidate(&self, question: &str, answer: &str) -> Assessment {
        let answer_tokens = content_set(answer);
        if answer.chars().count() < 40 || answer_tokens.len() < 5 {
            return Assessment {
                verdict: Verdict::LowQuality("câu trả lời quá ngắn hoặc thiếu từ nội dung (cần ≥ 40 ký tự và ≥ 5 từ)".to_string()),
                score: 0.0,
                similarity: 0.0,
                existing: None,
            };
        }
        let fq = fold_norm(question);
        if let Some(e) = self.entries.iter().find(|e| e.questions.iter().any(|q| fold_norm(q) == fq)) {
            // Trùng nguyên văn câu hỏi: câu trả lời mới chỉ bổ sung chi tiết hoặc gần giống → đã biết;
            // khác hẳn (không bao phủ được ý cũ) → nghi mâu thuẫn.
            let sim = answer_similarity(answer, &e.answer);
            let covered = answer_containment(answer, &e.answer);
            let verdict = if sim >= 0.45 || covered >= 0.6 {
                Verdict::Duplicate(e.id.clone(), sim)
            } else {
                Verdict::Conflict(e.id.clone(), sim)
            };
            return Assessment {
                verdict,
                score: 1.0,
                similarity: sim,
                existing: Some(e.id.clone()),
            };
        }
        let lang = detect(question);
        let (_, cands) = self.retrieve(question, lang);
        let Some(top) = cands.first() else {
            return Assessment { verdict: Verdict::Accept, score: 0.0, similarity: 0.0, existing: None };
        };
        let entry = &self.entries[top.doc as usize];
        // Chỉ coi là "đã có kiến thức cùng chủ đề" khi điểm khớp đủ mạnh (trên ngưỡng trả lời chắc chắn).
        if top.fin < 0.80 {
            return Assessment { verdict: Verdict::Accept, score: top.fin, similarity: 0.0, existing: None };
        }
        let sim = answer_similarity(answer, &entry.answer);
        let covered = answer_containment(answer, &entry.answer);
        let verdict = if sim >= 0.45 {
            Verdict::Duplicate(entry.id.clone(), sim)
        } else if sim < 0.25 && covered < 0.55 {
            // Vừa ít trùng từ, vừa không bao phủ được ý của mục cũ → nghi mâu thuẫn.
            Verdict::Conflict(entry.id.clone(), sim)
        } else {
            // Trùng một phần hoặc câu mới nói thêm chi tiết bao phủ ý cũ: thông tin bổ sung, không đủ bằng chứng nói mục cũ sai.
            Verdict::Accept
        };
        Assessment {
            verdict,
            score: top.fin,
            similarity: sim,
            existing: Some(entry.id.clone()),
        }
    }

    /// Dạy kiến thức lấy từ web: lưu vào bộ nhớ như `teach` và ghi lại URL nguồn để truy vết.
    pub fn teach_web(&mut self, question: &str, answer: &str, source: &str) -> Result<(String, bool), String> {
        let source = source.trim();
        if !(source.starts_with("http://") || source.starts_with("https://")) {
            return Err("Nguồn phải là URL http(s).".to_string());
        }
        let (id, saved) = self.teach(question, answer)?;
        self.sources.insert(id.clone(), source.to_string());
        let line = format!("{}\t{}\n", id, source.replace(['\r', '\n', '\t'], " "));
        let source_saved = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.sources_path)
            .and_then(|mut f| f.write_all(line.as_bytes()))
            .is_ok();
        Ok((id, saved && source_saved))
    }

    /// URL nguồn của mục học từ web (nếu có).
    pub fn source_of(&self, id: &str) -> Option<&str> {
        self.sources.get(id).map(|s| s.as_str())
    }

    /// Phiếu hiện tại của một mục: 0 là trung tính, < 0 là người dùng đã bảo sai.
    pub fn truth_of(&self, id: &str) -> i32 {
        self.truth.get(id).copied().unwrap_or(0)
    }

    /// Người dùng phán "đúng" (+1) hoặc "sai" (-1) cho một mục; lưu ngay xuống tệp phiếu.
    /// Mục bị đánh sai (điểm < 0) sẽ không còn được dùng khi trả lời.
    pub fn vote(&mut self, id: &str, correct: bool) -> Result<i32, String> {
        if !self.entries.iter().any(|e| e.id == id) {
            return Err(format!("Không tìm thấy mục \"{}\".", id));
        }
        let score = self.truth.get(id).copied().unwrap_or(0) + if correct { 1 } else { -1 };
        self.truth.insert(id.to_string(), score);
        let mut body = String::new();
        for (k, v) in &self.truth {
            body.push_str(&format!("{}\t{}\n", k, v));
        }
        fs::write(&self.truth_path, body).map_err(|e| format!("Không ghi được tệp phiếu: {}", e))?;
        Ok(score)
    }

    /// Viết tiếp văn bản từ cụm từ gợi ý (dùng mô hình n-gram).
    /// Nếu không có gợi ý, chọn ngẫu nhiên một cụm mở đầu quen thuộc.
    pub fn continue_text(&mut self, seed: &str) -> String {
        self.turn += 1;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut rng = Rng::new(nanos ^ (self.turn.wrapping_mul(0x9E37_79B9)));
        let mut seed_toks = tokenize(seed);
        if seed_toks.is_empty() {
            const STARTERS: [&[&str]; 8] = [
                &["hôm", "nay"],
                &["mùa", "xuân"],
                &["buổi", "sáng"],
                &["trong", "vườn"],
                &["tôi", "thích"],
                &["gia", "đình"],
                &["học", "lập", "trình"],
                &["sách", "là"],
            ];
            let pick = STARTERS[(rng.next_u64() % STARTERS.len() as u64) as usize];
            seed_toks = pick.iter().map(|s| s.to_string()).collect();
        }
        self.ngram.generate(&seed_toks, 24, 0.85, &mut rng)
    }

    /// In phân tích chi tiết cách một câu hỏi được xử lý (dùng cho --explain).
    pub fn explain(&self, raw: &str) {
        let toks = tokenize(raw);
        println!("Phân tích câu hỏi: \"{}\"", raw.trim());
        for t in &toks {
            let ft = fold_token(t);
            let content = is_content(t);
            let fix = if content { self.bm25.suggest(&ft) } else { None };
            println!(
                "  token {:<14} bỏ dấu {:<14} nội dung={:<5} trong_từ_vựng={:<5} df={:<4} idf={:.2} sửa_lỗi={}",
                t,
                ft,
                content,
                self.bm25.has(&ft),
                self.bm25.df(&ft),
                self.bm25.idf(&ft),
                fix.map_or_else(|| "-".to_string(), |f| format!("-> {}", f))
            );
        }
        let (content, cands) = self.retrieve(raw, detect(raw));
        if cands.is_empty() {
            println!("  (không có ứng viên nào khớp từ khóa)");
        } else {
            let fnorm_q = fold_norm(raw);
            let q_tokens: Vec<String> = content.iter().map(|t| fold_token(t)).collect();
            println!("  Ứng viên hàng đầu (loại câu hỏi: {:?}):", question_kind(&fnorm_q));
            for c in cands.iter().take(5) {
                let e = &self.entries[c.doc as usize];
                let ok = self.cand_matches_question(&fnorm_q, &q_tokens, e);
                println!(
                    "    {:<9} điểm={:.3} (bm25={:.2} hdc={:+.2} phủ={:.2} neo={:.1})  \"{}\"{}",
                    e.id, c.fin, c.bm25, c.hdc_sim, c.coverage, c.max_idf, e.questions[0],
                    if ok { "" } else { "  [bị lọc: lạc đề / khác loại câu hỏi / thiếu từ khoá]" }
                );
            }
        }
    }

    pub fn learned_count(&self) -> usize {
        self.entries.iter().filter(|e| e.learned).count()
    }

    /// Số mục học từ web có ghi URL nguồn.
    pub fn sourced_count(&self) -> usize {
        self.sources.len()
    }

    /// Số mục đang bị ẩn vì người dùng đã đánh dấu sai.
    pub fn hidden_count(&self) -> usize {
        self.entries.iter().filter(|e| self.truth_of(&e.id) < 0).count()
    }

    pub fn question_count(&self) -> usize {
        self.entries.iter().map(|e| e.questions.len()).sum()
    }

    pub fn vocab_len(&self) -> usize {
        self.bm25.vocab_len()
    }

    /// Số mục tri thức sinh tự động đa ngôn ngữ (từ vựng, quốc gia, động từ, nguyên tố, số học).
    pub fn world_count(&self) -> usize {
        self.entries.iter().filter(|e| e.world).count()
    }

    /// Số mục tri thức biên soạn tay (kho gốc) — không kể mục sinh tự động và mục đã học.
    pub fn curated_count(&self) -> usize {
        self.entries.iter().filter(|e| !e.world && !e.learned).count()
    }

    /// Tổng số từ trong từ điển vốn từ 3 ngôn ngữ.
    pub fn lexicon_total(&self) -> usize {
        self.lexicon.total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("bamboo_test_{}_{}.tsv", name, std::process::id()));
        let _ = fs::remove_file(&p);
        p
    }

    fn engine(name: &str) -> (Engine, PathBuf) {
        let p = temp_path(name);
        let mut e = Engine::new(p.clone());
        // Test không gọi mạng: tắt phần trả lời thay thế, tìm kiếm web và MCP
        // (trừ test riêng tự cấu hình server giả).
        e.llm_bamboo1 = None;
        e.llm_bamboo2 = None;
        e.llm_vision.clear();
        e.llm_backup = None;
        e.web_search = false;
        e.mcp_enabled = false;
        (e, p)
    }

    #[test]
    fn tra_loi_dung_loai_cau_hoi() {
        let (mut e, p) = engine("kinds");
        let a = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(a.kind, Kind::Knowledge);
        assert_eq!(a.doc_id.as_deref(), Some("geo-01"));
        assert!(a.text.contains("Hà Nội"));

        let m = e.ask("2 cộng 3 nhân 4 bằng mấy?");
        assert_eq!(m.kind, Kind::Math);
        assert_eq!(m.text, "2 + 3 * 4 = 14");

        let r = e.ask("Xin chào!");
        assert_eq!(r.kind, Kind::Chat);
        assert!(r.text.starts_with("Chào") || r.text.starts_with("Xin chào"), "text = {}", r.text);

        let t = e.ask("bây giờ là mấy giờ");
        assert_eq!(t.kind, Kind::Rule);
        assert!(t.text.contains("giờ"));
        let _ = fs::remove_file(p);
    }

    #[test]
    fn cau_hoi_khong_dau_van_hieu() {
        let (mut e, p) = engine("nodiacritic");
        let a = e.ask("thu do cua viet nam la gi");
        assert_eq!(a.doc_id.as_deref(), Some("geo-01"));
        let b = e.ask("nuoc soi o bao nhieu do");
        assert_eq!(b.doc_id.as_deref(), Some("sci-01"));
        let _ = fs::remove_file(p);
    }

    #[test]
    fn ngoai_pham_vi_thi_khong_bia() {
        let (mut e, p) = engine("refuse");
        for q in ["giá vàng hôm nay bao nhiêu", "thời tiết ngày mai thế nào", "tổng thống mỹ hiện tại là ai"] {
            let a = e.ask(q);
            assert!(a.doc_id.is_none(), "câu '{}' bị trả lời bằng {} ({:?})", q, a.doc_id.clone().unwrap_or_default(), a.kind);
            assert!(a.kind == Kind::Unknown || a.kind == Kind::Uncertain, "kind = {:?}", a.kind);
        }
        let _ = fs::remove_file(p);
    }

    #[test]
    fn khong_biet_thi_nho_llm_thay_the_con_cau_da_biet_van_tra_loi_ngay() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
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
                        let reply = r#"{"choices":[{"message":{"role":"assistant","content":"Câu trả lời thay thế từ server giả."}}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            reply.len(),
                            reply
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                        return body;
                    }
                }
            }
        });
        let (mut e, p) = engine("llmfallback");
        let cfg = llm::parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-kilo", "", None).unwrap();
        e.llm_bamboo1 = Some(cfg);

        // Câu ngoài kho: nhờ LLM thay thế, nhưng vẫn ghi nhận là AI thay thế ở lớp trong.
        let a = e.ask("zyzzyva thuyết đa vũ trụ lượng tử kỳ dị siêu hình");
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert_eq!(a.text, "Câu trả lời thay thế từ server giả.");
        assert!(a.doc_id.is_none());
        assert!(a.detail.contains("BAMBOO-1"), "detail = {}", a.detail);
        // Chi tiết công khai không lộ tên model nền / nhà cung cấp.
        assert!(!a.detail.to_lowercase().contains("mock-kilo") && !a.detail.to_lowercase().contains("kilo"), "detail = {}", a.detail);

        // Khi bật ưu tiên kho tri thức: câu trong kho trả lời tức thì từ kho, không gọi mạng.
        e.kb_first = true;
        let b = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(b.kind, Kind::Knowledge);
        assert_eq!(b.doc_id.as_deref(), Some("geo-01"));

        let body = server.join().unwrap();
        assert!(body.contains("\"model\":\"mock-kilo\""), "body = {}", body);
        assert!(body.contains("zyzzyva"), "body = {}", body);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn chon_bamboo_2_dung_ho_so_thu_hai_va_bao_dung_ten_model() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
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
                        let reply = r#"{"choices":[{"message":{"role":"assistant","content":"Trả lời từ hồ sơ BAMBOO-2."}}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            reply.len(),
                            reply
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                        return body;
                    }
                }
            }
        });
        let (mut e, p) = engine("bamboo2");
        let cfg = llm::parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-kilo2", "", None).unwrap();
        // Chỉ cấu hình hồ sơ BAMBOO-2: BAMBOO-1 đang tắt.
        e.llm_bamboo1 = None;
        e.llm_bamboo2 = Some(cfg);
        e.model = llm::Profile::Bamboo2;

        let a = e.ask("zyzzyva thuyết đa vũ trụ lượng tử kỳ dị siêu hình");
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert_eq!(a.text, "Trả lời từ hồ sơ BAMBOO-2.");
        assert!(a.detail.contains("BAMBOO-2") && !a.detail.contains("mock-kilo2"), "detail = {}", a.detail);
        assert!(!a.detail.contains("BAMBOO-1"), "detail = {}", a.detail);

        // Khi bật ưu tiên kho tri thức: câu trong kho trả lời từ kho, không gọi model.
        e.kb_first = true;
        let b = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(b.kind, Kind::Knowledge);

        let body = server.join().unwrap();
        assert!(body.contains("\"model\":\"mock-kilo2\""), "body = {}", body);
        // Lời nhắn hệ thống gửi kèm phải nêu lai lịch BAMBOO-2 (test, fork của BAMBOO-1, huấn luyện từ AI).
        assert!(body.contains("BAMBOO-2") && body.contains("fork"), "body = {}", body);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn gui_anh_thi_tu_dong_dinh_tuyen_sang_model_xem_anh() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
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
                        let reply = r#"{"choices":[{"message":{"role":"assistant","content":"Trong ảnh có một bông hoa."}}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            reply.len(),
                            reply
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                        return body;
                    }
                }
            }
        });
        let (mut e, p) = engine("vision");
        let vcfg = llm::parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-vision", "", None).unwrap();
        e.llm_vision = vec![vcfg];
        // Chọn BAMBOO-1 và tắt hồ sơ chữ: ảnh vẫn phải đi đường model xem ảnh, không đụng kho tri thức.
        e.llm_bamboo1 = None;
        e.model = llm::Profile::Bamboo1;
        let img = llm::Image { mime: "image/png".to_string(), data: "iVBORw0KGgo=".to_string() };
        let a = e.ask_with_images("thủ đô của Việt Nam là gì?", &[img]);
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert_eq!(a.doc_id, None, "có ảnh thì không trả lời bằng kho tri thức");
        assert_eq!(a.text, "Trong ảnh có một bông hoa.");
        assert!(a.detail.contains("xem ảnh") && a.detail.contains("BAMBOO-1") && !a.detail.contains("mock-vision"), "detail = {}", a.detail);

        let body = server.join().unwrap();
        assert!(body.contains("\"model\":\"mock-vision\""), "body = {}", body);
        assert!(body.contains("\"type\":\"image_url\""), "body = {}", body);
        assert!(body.contains("\"detail\":\"high\""), "body = {}", body);
        assert!(body.contains("data:image/png;base64,iVBORw0KGgo="), "body = {}", body);
        assert!(body.contains("gửi kèm ảnh") || body.contains("image"), "body = {}", body);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn gui_anh_khi_tat_model_xem_anh_thi_bao_trung_thuc() {
        let (mut e, p) = engine("visionoff");
        let img = llm::Image { mime: "image/png".to_string(), data: "iVBORw0KGgo=".to_string() };
        let a = e.ask_with_images("", &[img]);
        assert!(a.text.contains("chưa xem được ảnh"), "text = {}", a.text);
        assert_eq!(a.doc_id, None);
        // Câu hỏi chữ bình thường (không ảnh) vẫn đi đường kho tri thức như cũ.
        let b = e.ask_with_images("thủ đô của Việt Nam là gì?", &[]);
        assert_eq!(b.kind, Kind::Knowledge);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn bamboo_2_chua_cau_hinh_thi_khong_lay_nham_bamboo_1() {
        let (mut e, p) = engine("b2off");
        let cfg = llm::parse_config("http://127.0.0.1:9/v1", "mock-kilo", "", None).unwrap();
        e.llm_bamboo1 = Some(cfg);
        e.llm_bamboo2 = None;
        e.model = llm::Profile::Bamboo2;
        // BAMBOO-2 tắt → không được âm thầm gọi BAMBOO-1; trả lời trung thực là chưa biết.
        let a = e.ask("zyzzyva thuyết đa vũ trụ lượng tử kỳ dị siêu hình");
        assert!(matches!(a.kind, Kind::Unknown | Kind::Uncertain), "kind = {:?} detail = {}", a.kind, a.detail);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn day_va_nho_lai_sau_khi_khoi_dong_lai() {
        let p = temp_path("teach");
        {
            let mut e = Engine::new(p.clone());
            // Bài test kiểm tra tầng dạy/kho tri thức → tắt model trả lời trực tiếp.
            e.llm_bamboo1 = None;
            e.llm_bamboo2 = None;
            e.llm_vision.clear();
            e.llm_backup = None;
            e.web_search = false;
            e.kb_first = true;
            let (id, saved) = e.teach("thủ đô nước pháp là gì", "Paris là thủ đô của Pháp.").unwrap();
            assert_eq!(id, "hoc-001");
            assert!(saved, "phải ghi được tệp ghi nhớ");
            let a = e.ask("thủ đô nước pháp là gì");
            assert_eq!(a.doc_id.as_deref(), Some("hoc-001"));
            assert!(a.text.contains("Paris"));
        }
        {
            let mut e = Engine::new(p.clone());
            e.llm_bamboo1 = None;
            e.llm_bamboo2 = None;
            e.llm_vision.clear();
            e.llm_backup = None;
            e.web_search = false;
            e.kb_first = true;
            assert_eq!(e.learned_count(), 1);
            let a = e.ask("thủ đô nước pháp là gì");
            assert_eq!(a.doc_id.as_deref(), Some("hoc-001"));
            assert!(a.text.contains("Paris"));
            // dạy tiếp mục thứ hai, id không trùng
            let (id2, _) = e.teach("thành phố nào có tháp eiffel", "Tháp Eiffel nằm ở Paris, Pháp.").unwrap();
            assert_eq!(id2, "hoc-002");
        }
        let _ = fs::remove_file(p);
    }

    #[test]
    fn viet_tiep_tao_ra_van_ban_tu_tu_vung_da_hoc() {
        let (mut e, p) = engine("gen");
        let out = e.continue_text("hôm nay");
        assert!(out.starts_with("Hôm nay"), "out = {}", out);
        assert!(out.ends_with('.'));
        assert!(out.split_whitespace().count() <= 25);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn hoi_rong_khong_panic() {
        let (mut e, p) = engine("empty");
        let a = e.ask("   ");
        assert_eq!(a.kind, Kind::Unknown);
        let b = e.ask("???");
        assert_eq!(b.kind, Kind::Unknown);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn ky_nang_tro_chuyen_va_lap_trinh() {
        let (mut e, p) = engine("skills");
        let hi = e.ask("chào bạn");
        assert_eq!(hi.kind, Kind::Chat);
        let name = e.ask("Tôi tên là Dũng");
        assert_eq!(name.kind, Kind::Chat);
        assert!(name.text.contains("Dũng"));
        let hi2 = e.ask("xin chào");
        assert!(hi2.text.contains("Dũng"), "phải nhớ tên người dùng: {}", hi2.text);
        let code = e.ask("viết hàm fibonacci bằng python");
        assert_eq!(code.kind, Kind::Code);
        assert!(code.text.contains("```python"));
        let shorten = e.ask("nói ngắn hơn");
        assert_eq!(shorten.kind, Kind::Chat);
        assert!(shorten.text.starts_with("Tóm tắt:"), "text = {}", shorten.text);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn da_ngon_ngu_anh_trung_viet_va_bo_nho_ngu_canh() {
        let (mut e, p) = engine("multi");
        // Quy mô dữ liệu
        assert!(e.world_count() >= 3000, "world = {}", e.world_count());
        assert!(e.question_count() >= 6300, "questions = {}", e.question_count());
        assert!(e.lexicon_total() > 100_000, "lexicon = {}", e.lexicon_total());
        assert_eq!(e.context.capacity(), 1_000_000);

        // Tiếng Anh
        let a = e.ask("What is the capital of France?");
        assert_eq!(a.kind, Kind::Knowledge, "a = {:?} {}", a.kind, a.text);
        assert!(a.text.contains("Paris") && a.doc_id.as_deref().unwrap_or("").starts_with("c-002"), "a = {:?} {}", a.doc_id, a.text);
        let w = e.ask("What does apple mean in Vietnamese?");
        assert!(w.text.contains("quả táo"), "w = {}", w.text);
        let v = e.ask("what is the past tense of go");
        assert!(v.text.contains("went"), "v = {}", v.text);
        let el = e.ask("What element has atomic number 26?");
        assert!(el.text.contains("iron"), "el = {}", el.text);
        let sq = e.ask("what is 13 squared");
        assert!(sq.text.contains("169"), "sq = {}", sq.text);
        let m = e.ask("what is 7 times 8");
        assert_eq!(m.kind, Kind::Math);
        assert!(m.text.contains("56"), "m = {}", m.text);
        let code = e.ask("Write a fibonacci function in python");
        assert_eq!(code.kind, Kind::Code);
        assert!(code.text.contains("```python") && code.text.contains("Python code for"), "code = {}", code.text);
        let time = e.ask("What time is it?");
        assert_eq!(time.kind, Kind::Rule);
        assert!(time.text.contains("UTC+7"));
        let hi = e.ask("Hello!");
        assert_eq!(hi.kind, Kind::Chat);
        assert!(hi.text.starts_with("Hello") || hi.text.starts_with("Hi") || hi.text.starts_with("Hey"), "hi = {}", hi.text);
        let nm = e.ask("My name is Dung");
        assert!(nm.text.contains("Dung"), "nm = {}", nm.text);

        // Tiếng Trung
        let z = e.ask("法国的首都是哪里？");
        assert_eq!(z.kind, Kind::Knowledge, "z = {:?} {}", z.kind, z.text);
        assert!(z.text.contains("巴黎") && z.doc_id.as_deref().unwrap_or("").starts_with("c-002"), "z = {:?} {}", z.doc_id, z.text);
        let z2 = e.ask("苹果用英语怎么说");
        assert!(z2.text.contains("apple"), "z2 = {}", z2.text);
        let z3 = e.ask("原子序数26是什么元素");
        assert!(z3.text.contains("铁"), "z3 = {}", z3.text);
        let z4 = e.ask("13的平方是多少");
        assert!(z4.text.contains("169"), "z4 = {}", z4.text);
        let z5 = e.ask("12乘以12等于多少");
        assert_eq!(z5.kind, Kind::Math);
        assert!(z5.text.contains("144"), "z5 = {}", z5.text);
        let z6 = e.ask("用python写斐波那契函数");
        assert_eq!(z6.kind, Kind::Code);
        assert!(z6.text.contains("```python") && z6.text.contains("的 Python 代码"), "z6 = {}", z6.text);
        let z7 = e.ask("你好");
        assert_eq!(z7.kind, Kind::Chat);
        let z8 = e.ask("我叫小明");
        assert!(z8.text.contains("小明"), "z8 = {}", z8.text);

        // Tiếng Việt vẫn trả lời đúng như cũ
        let vi = e.ask("quá khứ của go là gì");
        assert!(vi.text.contains("went"), "vi = {}", vi.text);
        let vi2 = e.ask("nguyên tố 26 là gì");
        assert!(vi2.text.contains("sắt"), "vi2 = {}", vi2.text);
        let vi3 = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(vi3.doc_id.as_deref(), Some("geo-01"));

        // Nhắc lại theo chủ đề từ bộ nhớ ngữ cảnh (1 triệu token)
        let rc = e.ask("What did I say about France?");
        assert_eq!(rc.kind, Kind::Chat);
        assert!(rc.text.contains("France"), "rc = {}", rc.text);
        let rc2 = e.ask("lúc nãy tôi nói gì về nước Việt Nam");
        assert!(rc2.text.contains("Việt Nam"), "rc2 = {}", rc2.text);
        let rc3 = e.ask("我之前说了什么关于法国");
        assert!(rc3.text.contains("法国"), "rc3 = {}", rc3.text);
        assert!(e.context.tokens_used() > 0);
        assert_eq!(e.context.capacity(), 1_000_000);

        // Ngoài phạm vi bằng tiếng Anh / tiếng Trung vẫn từ chối thật thà
        for q in ["What is the weather tomorrow?", "今天天气怎么样？"] {
            let u = e.ask(q);
            assert!(u.doc_id.is_none() && matches!(u.kind, Kind::Unknown | Kind::Uncertain), "q = {} => {:?} {}", q, u.kind, u.text);
        }
        let _ = fs::remove_file(p);
    }

    #[test]
    fn sua_hai_cau_hoi_va_tu_kiem_tra_phieu_dung_sai() {
        let (mut e, p) = engine("autolearn");
        // Lỗi đã báo: "hàm for dùng để làm gì" từng trả nhầm mục hàm thuần (prog-25).
        let f = e.ask("hàm for dùng để làm gì");
        assert_eq!(f.doc_id.as_deref(), Some("prog-40"), "f = {:?}", f.doc_id);
        assert!(f.text.contains("Vòng lặp for"), "f = {}", f.text);
        // Lỗi đã báo: "viết code" / "viết 1 đoạn code" từng trả nhầm mục code sạch (prog-25/prog-33).
        for q in ["viết code", "viết 1 đoạn code"] {
            let c = e.ask(q);
            assert_eq!(c.kind, Kind::Code, "q = {} → {:?} {}", q, c.kind, c.text);
            assert!(c.text.contains("Fibonacci") && c.text.contains("Python"), "q = {} → {}", q, c.text);
            assert!(c.doc_id.is_none());
        }

        // Tự kiểm tra ứng viên: trùng thì bỏ, quá ngắn thì loại, mâu thuẫn thì cảnh báo.
        let prog40_answer = "Vòng lặp for dùng để lặp qua từng phần tử của một dãy (list, tuple, chuỗi, range) hoặc lặp một khối lệnh với số lần đã biết trước. Ví dụ Python: for i in range(5): print(i) in ra 0 1 2 3 4. Trong C, Java hay JavaScript, for thường có ba phần: khởi tạo, điều kiện lặp và bước nhảy, ví dụ for (int i = 0; i < 5; i++). Khi số lần lặp chưa biết trước, nên dùng while.";
        let dup = e.assess_candidate("for dùng để làm gì?", prog40_answer);
        assert!(matches!(dup.verdict, Verdict::Duplicate(ref id, _) if id == "prog-40"), "dup = {:?}", dup);
        let low = e.assess_candidate("Zephyria là gì?", "Ngắn quá.");
        assert!(matches!(low.verdict, Verdict::LowQuality(_)));
        let conflict = e.assess_candidate(
            "thủ đô của Việt Nam là gì?",
            "Mặt trời là ngôi sao ở trung tâm hệ Mặt Trời và chiếm phần lớn khối lượng của cả hệ này.",
        );
        assert!(matches!(conflict.verdict, Verdict::Conflict(ref id, _) if id == "geo-01"), "conflict = {:?}", conflict);

        // Kiến thức mới từ web: nhận, lưu nguồn; phiếu sai thì bị ẩn, phiếu đúng thì hiện lại.
        let q = "Zephyria là gì?";
        let a = "Zephyria là một hành tinh giả tưởng dùng để kiểm thử bộ nhớ tự học của mô hình BAMBOO-1.";
        assert!(matches!(e.assess_candidate(q, a).verdict, Verdict::Accept));
        let (id, saved) = e.teach_web(q, a, "https://example.org/zephyria").unwrap();
        assert!(saved);
        assert_eq!(e.source_of(&id), Some("https://example.org/zephyria"));
        let hit = e.ask(q);
        assert_eq!(hit.doc_id.as_deref(), Some(id.as_str()), "hit = {:?} {}", hit.doc_id, hit.text);
        assert_eq!(e.vote(&id, false).unwrap(), -1);
        assert_ne!(e.ask(q).doc_id.as_deref(), Some(id.as_str()));
        assert_eq!(e.vote(&id, true).unwrap(), 0);
        assert_eq!(e.ask(q).doc_id.as_deref(), Some(id.as_str()));
        // Nguồn không phải http(s) bị từ chối.
        assert!(e
            .teach_web("Y là gì?", "Y là một thứ gì đó đủ dài để vượt qua bộ lọc chất lượng tối thiểu.", "file:///etc/passwd")
            .is_err());

        for ext in ["truth", "sources"] {
            let _ = fs::remove_file(sidecar_path(&p, ext));
        }
        let _ = fs::remove_file(p);
    }
    #[test]
    fn bi_gioi_han_tan_suat_doc_retry_after_va_chuyen_sang_du_phong() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        fn spawn_server(rounds: usize, make_reply: fn(usize) -> String) -> (u16, thread::JoinHandle<Vec<String>>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = thread::spawn(move || {
                let mut seen = Vec::new();
                for round in 0..rounds {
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
                                let reply = make_reply(round);
                                stream.write_all(reply.as_bytes()).unwrap();
                                seen.push(body);
                                break;
                            }
                        }
                    }
                }
                seen
            });
            (port, handle)
        }

        // Hồ sơ chính: HTTP 429 kèm Retry-After: 120.
        let (p_port, primary) = spawn_server(1, |_| {
            let body = r#"{"error":"rate limit exceeded"}"#;
            format!(
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 120\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        // Cấu hình dự phòng: trả lời bình thường (nhận 2 lượt hỏi chữ).
        let (b_port, backup) = spawn_server(2, |_| {
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"Trả lời từ bản dự phòng."}}]}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let (mut e, p) = engine("backup429");
        e.model = llm::Profile::Bamboo1;
        e.llm_bamboo1 = Some(llm::parse_config(&format!("http://127.0.0.1:{}/v1", p_port), "mock-primary", "", None).unwrap());
        e.llm_backup = Some(llm::parse_config(&format!("http://127.0.0.1:{}/v1", b_port), "mock-backup", "", None).unwrap());

        // Lần hỏi đầu: hồ sơ chính bị 429 → tự chuyển sang bản dự phòng, tạm nghỉ đúng Retry-After (120 giây).
        let a = e.ask("zyzzyva thuyết đa vũ trụ lượng tử kỳ dị siêu hình");
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert_eq!(a.text, "Trả lời từ bản dự phòng.");
        assert!(a.detail.contains("BAMBOO-1") && a.detail.contains("dự phòng"), "detail = {}", a.detail);
        assert!(!a.detail.contains("mock-"), "detail không lộ model nền: {}", a.detail);
        let now = Instant::now();
        let until = e.llm_fail_until[0].expect("hồ sơ chính phải tạm nghỉ");
        assert!(until > now + Duration::from_secs(100) && until <= now + Duration::from_secs(125), "until = {:?}", until - now);

        // Lần hỏi hai (ngay sau đó): hồ sơ chính vẫn đang tạm nghỉ → đi thẳng bản dự phòng, không gọi lại
        // hồ sơ chính (nếu gọi lại, thời gian tạm nghỉ sẽ bị ghi đè thành 20 giây).
        let b = e.ask("zyzzyva thuyết đa vũ trụ lượng tử kỳ dị siêu hình");
        assert_eq!(b.text, "Trả lời từ bản dự phòng.");
        let until2 = e.llm_fail_until[0].expect("vẫn tạm nghỉ");
        assert!(until2 > Instant::now() + Duration::from_secs(100), "không được ghi đè thời gian tạm nghỉ: {:?}", until2 - Instant::now());

        // Ảnh không gửi sang bản dự phòng (bản dự phòng có thể không xem được ảnh) → báo trung thực.
        let img = llm::Image { mime: "image/png".to_string(), data: "iVBORw0KGgo=".to_string() };
        let v = e.ask_with_images("", &[img]);
        assert!(v.text.contains("chưa xem được ảnh"), "text = {}", v.text);

        let p_bodies = primary.join().unwrap();
        assert_eq!(p_bodies.len(), 1, "hồ sơ chính chỉ được gọi đúng 1 lần");
        let b_bodies = backup.join().unwrap();
        assert_eq!(b_bodies.len(), 2, "bản dự phòng nhận 2 câu hỏi chữ");
        assert!(b_bodies[0].contains("\"model\":\"mock-backup\"") && b_bodies[0].contains("zyzzyva"), "body = {}", b_bodies[0]);
        assert!(!b_bodies[0].contains("\"user\":"), "loopback không gửi mã thiết bị: {}", b_bodies[0]);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn model_xem_anh_du_phong_khi_model_chinh_loi() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        fn spawn_server(rounds: usize, make_reply: fn() -> String) -> (u16, thread::JoinHandle<Vec<String>>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = thread::spawn(move || {
                let mut seen = Vec::new();
                for _ in 0..rounds {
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
                                let reply = make_reply();
                                stream.write_all(reply.as_bytes()).unwrap();
                                seen.push(body);
                                break;
                            }
                        }
                    }
                }
                seen
            });
            (port, handle)
        }

        // Model xem ảnh chính: HTTP 503 kèm Retry-After: 45.
        let (a_port, primary) = spawn_server(1, || {
            let body = r#"{"error":"upstream overloaded"}"#;
            format!(
                "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 45\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        // Model xem ảnh dự phòng: trả lời bình thường (nhận 2 lượt hỏi ảnh).
        let (b_port, backup) = spawn_server(2, || {
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"Ảnh chụp bảng đơn hàng có 5 mặt hàng và thông báo lỗi 502."}}]}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });

        let (mut e, p) = engine("visionfb");
        e.model = llm::Profile::Bamboo1;
        e.llm_vision = vec![
            llm::parse_config(&format!("http://127.0.0.1:{}/v1", a_port), "mock-vision-a", "", None).unwrap(),
            llm::parse_config(&format!("http://127.0.0.1:{}/v1", b_port), "mock-vision-b", "", None).unwrap(),
        ];
        let img = llm::Image { mime: "image/png".to_string(), data: "iVBORw0KGgo=".to_string() };

        // Lần 1: model chính 503 → tự chuyển model xem ảnh dự phòng; model chính tạm nghỉ theo Retry-After.
        let a = e.ask_with_images("", &[img.clone()]);
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert!(a.text.contains("thông báo lỗi 502"), "text = {}", a.text);
        assert!(a.detail.contains("BAMBOO-1") && a.detail.contains("xem ảnh") && a.detail.contains("dự phòng"), "detail = {}", a.detail);
        assert!(!a.detail.contains("mock-"), "detail không lộ model nền: {}", a.detail);
        let now = Instant::now();
        let until = e.vision_fail_until[0].expect("model xem ảnh chính phải tạm nghỉ");
        assert!(until > now + Duration::from_secs(35) && until <= now + Duration::from_secs(50), "until = {:?}", until - now);
        assert!(e.vision_fail_until.get(1).copied().flatten().is_none(), "model dự phòng không bị tạm nghỉ");

        // Lần 2: model chính vẫn tạm nghỉ → đi thẳng model dự phòng, không gọi lại model chính.
        let b = e.ask_with_images("có bao nhiêu mặt hàng?", &[img]);
        assert!(b.text.contains("thông báo lỗi 502"), "text = {}", b.text);
        let until2 = e.vision_fail_until[0].expect("vẫn tạm nghỉ");
        assert!(until2 > Instant::now() + Duration::from_secs(35), "không được ghi đè thời gian tạm nghỉ: {:?}", until2 - Instant::now());

        let a_bodies = primary.join().unwrap();
        assert_eq!(a_bodies.len(), 1, "model chính chỉ được gọi đúng 1 lần");
        assert!(a_bodies[0].contains("\"model\":\"mock-vision-a\"") && a_bodies[0].contains("\"detail\":\"high\""), "body = {}", a_bodies[0]);
        let b_bodies = backup.join().unwrap();
        assert_eq!(b_bodies.len(), 2, "model dự phòng nhận 2 câu hỏi ảnh");
        assert!(b_bodies[0].contains("\"model\":\"mock-vision-b\""), "body = {}", b_bodies[0]);
        // Câu hỏi trống → gửi câu mô tả mặc định; câu hỏi thứ hai giữ nguyên câu người dùng.
        assert!(b_bodies[0].contains("Hãy mô tả chi tiết nội dung của ảnh này"), "body = {}", b_bodies[0]);
        assert!(b_bodies[1].contains("có bao nhiêu mặt hàng?"), "body = {}", b_bodies[1]);
        // Cả hai đều có ảnh data URL và chỉ dẫn quan sát chi tiết trong lời nhắn hệ thống.
        assert!(b_bodies[0].contains("data:image/png;base64,iVBORw0KGgo="), "body = {}", b_bodies[0]);
        assert!(b_bodies[0].contains("quan sát thật kỹ"), "body = {}", b_bodies[0]);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn phan_loai_cau_hoi_va_danh_tu_sau_tu_hoi_so_luong() {
        let qk = |s: &str| question_kind(&fold_norm(s));
        assert_eq!(qk("vũ trụ là j"), QKind::Def);
        assert_eq!(qk("vũ trụ là gì"), QKind::Def);
        assert_eq!(qk("vũ trụ có bao nhiêu sao"), QKind::Quant);
        assert_eq!(qk("vũ trụ bao nhiêu tuổi"), QKind::Quant);
        assert_eq!(qk("bao lâu có một kỳ world cup"), QKind::Quant);
        assert_eq!(qk("khủng long biến mất cách đây bao nhiêu năm"), QKind::Time);
        assert_eq!(qk("trăng cách chúng ta bao nhiêu km"), QKind::Quant);
        assert_eq!(qk("thủ đô của việt nam là gì"), QKind::Def);
        assert_eq!(qk("thế vận hội mấy năm tổ chức một lần"), QKind::Quant);

        assert_eq!(quant_head_token("vu tru co bao nhieu sao").as_deref(), Some("sao"));
        assert_eq!(quant_head_token("vu tru bao nhieu tuoi").as_deref(), Some("tuoi"));
        assert_eq!(quant_head_token("bo bien nuoc ta dai may nghin cay so"), None);
        assert_eq!(quant_head_token("trang cach chung ta bao nhieu km"), None);
        assert_eq!(quant_head_token("khung long bien mat cach day bao nhieu nam"), None);
        assert_eq!(quant_head_token("bao lau co mot ky world cup"), None);
        assert_eq!(quant_head_token("he mat troi co bao nhieu hanh tinh").as_deref(), Some("hanh"));

        assert!(same_word("stars", "star"));
        assert!(same_word("boxes", "box"));
        assert!(same_word("sao", "sao"));
        assert!(!same_word("tru", "truyen"));
        assert!(!same_word("glass", "glas"));

        // "đen" nằm trong danh sách từ dừng (đến/đen) nên chỉ còn 3 token chủ thể.
        assert_eq!(def_subject_tokens("ho den vu tru la gi"), vec!["ho", "vu", "tru"]);
        assert_eq!(def_subject_tokens("vu tru la gi"), vec!["vu", "tru"]);
        assert_eq!(def_subject_tokens("dinh nghia giai thua la gi"), vec!["giai", "thua"]);
        assert!(def_subject_tokens("what is python").is_empty());
    }

    #[test]
    fn cau_hoi_lech_chu_de_khong_bi_kho_tri_thuc_tra_loi_nham() {
        let (mut e, p) = engine("guard");
        // "vũ trụ có bao nhiêu sao" không được trả lời bằng mục "vũ trụ bao nhiêu tuổi" (sci-15).
        let a = e.ask("vũ trụ có bao nhiêu sao");
        assert_eq!(a.doc_id.as_deref(), None, "doc = {:?} text = {}", a.doc_id, a.text);
        assert_eq!(a.kind, Kind::Unknown, "text = {}", a.text);
        // "vũ trụ là gì" / "vũ trụ là j" không được trả lời bằng sci-15, sci-16 ("hố đen vũ trụ là gì")
        // hay hoc-005 ("Vũ trụ nghĩa mặt chữ là gì?").
        for q in ["vũ trụ là j", "vũ trụ là gì"] {
            let b = e.ask(q);
            assert_eq!(b.doc_id.as_deref(), None, "q = {} doc = {:?} text = {}", q, b.doc_id, b.text);
        }
        // Câu hỏi đúng loại vẫn khớp kho tri thức.
        assert_eq!(e.ask("vũ trụ bao nhiêu tuổi").doc_id.as_deref(), Some("sci-15"));
        assert_eq!(e.ask("vụ nổ big bang là gì").doc_id.as_deref(), Some("sci-15"));
        assert_eq!(e.ask("hố đen vũ trụ là gì").doc_id.as_deref(), Some("sci-16"));
        // Các câu từng bị lọc nhầm khi tinh chỉnh phải khớp lại đúng mục.
        for (q, id) in [
            ("thủ đô nước việt nam tên là gì", "geo-01"),
            ("bờ biển nước ta dài mấy nghìn cây số", "geo-09"),
            ("vận tốc ánh sáng tính ra km mỗi giây là bao nhiêu", "sci-03"),
            ("trăng cách chúng ta bao nhiêu km", "sci-07"),
            ("bao lâu có một kỳ world cup", "sport-02"),
            ("thế vận hội mấy năm tổ chức một lần", "sport-04"),
            ("khủng long biến mất cách đây bao nhiêu năm", "bio-11"),
        ] {
            let r = e.ask(q);
            assert_eq!(r.doc_id.as_deref(), Some(id), "q = {} nhận = {:?} ({})", q, r.doc_id, r.kind.label());
        }
        let _ = fs::remove_file(p);
    }

    #[test]
    fn model_dang_chon_tra_loi_truc_tiep_khong_qua_kho_tri_thuc() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::thread;

        // Server giả kiểu OpenAI: đếm số lần được gọi, luôn trả lời "Đáp án từ model đang chọn.".
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            let mut seen: Vec<String> = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        let mut raw = Vec::new();
                        let mut buf = [0u8; 4096];
                        loop {
                            let n = stream.read(&mut buf).unwrap_or(0);
                            raw.extend_from_slice(&buf[..n]);
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                                let len: usize = head
                                    .lines()
                                    .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                                    .unwrap_or(0);
                                if raw.len() >= pos + 4 + len || n == 0 {
                                    let body = String::from_utf8_lossy(&raw[pos + 4..]).into_owned();
                                    let reply = r#"{"choices":[{"message":{"role":"assistant","content":"Đáp án từ model đang chọn."}}]}"#;
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                        reply.len(),
                                        reply
                                    );
                                    let _ = stream.write_all(resp.as_bytes());
                                    seen.push(body);
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                    Err(_) => break,
                }
            }
            seen
        });

        let (mut e, p) = engine("kb_direct");
        e.model = llm::Profile::Bamboo1;
        e.llm_bamboo1 = Some(llm::parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-bamboo1", "", None).unwrap());
        assert!(!e.kb_first, "mặc định: model trả lời trực tiếp, kho tri thức chỉ dự phòng");

        // 1) Câu kho có sẵn đáp án (geo-01) nhưng model đang bật → model trả lời trực tiếp, không tra kho.
        let a = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(a.kind, Kind::Llm, "detail = {} text = {}", a.detail, a.text);
        assert_eq!(a.text, "Đáp án từ model đang chọn.");
        assert_eq!(a.doc_id.as_deref(), None);
        assert!(a.detail.contains("model trả lời trực tiếp") && a.detail.contains("BAMBOO-1"), "detail = {}", a.detail);
        assert!(!a.detail.contains("mock-"), "detail không lộ model nền: {}", a.detail);

        // 2) Bật ưu tiên kho → kho trả lời tức thì, KHÔNG gọi model.
        e.kb_first = true;
        let b = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(b.kind, Kind::Knowledge, "text = {}", b.text);
        assert_eq!(b.doc_id.as_deref(), Some("geo-01"));
        assert!(b.text.contains("Hà Nội"));

        // 3) Model đang tạm nghỉ (vừa lỗi / bị giới hạn) → tự dự phòng bằng kho tri thức.
        e.kb_first = false;
        e.llm_fail_until[0] = Some(Instant::now() + Duration::from_secs(30));
        let c = e.ask("thủ đô của Việt Nam là gì?");
        assert_eq!(c.kind, Kind::Knowledge, "text = {}", c.text);
        assert_eq!(c.doc_id.as_deref(), Some("geo-01"));

        stop.store(true, Ordering::Relaxed);
        let seen = handle.join().unwrap();
        assert_eq!(seen.len(), 1, "model chỉ được gọi đúng 1 lần (lượt 2 ưu tiên kho, lượt 3 đang tạm nghỉ)");
        assert!(seen[0].contains("mock-bamboo1"), "body = {}", seen[0]);
        let _ = fs::remove_file(p);
    }
}
