//! BAMBOO-1 — mô hình ngôn ngữ đa ngôn ngữ tự chế, viết bằng Rust thuần (0 thư viện ngoài).
//! Chế độ dòng lệnh: REPL, --ask, --teach, --learn, --eval, --bench.

mod accounts;
mod autolearn;
mod b64;
mod bm25;
mod chat;
mod chat_multi;
mod code;
mod context;
mod engine;
mod hdc;
mod json;
mod kb;
mod lang;
mod lexicon;
mod llm;
mod local;
mod math;
mod mcp;
mod ngram;
mod rng;
mod rules;
mod skills;
mod text;
mod web;
mod websearch;
mod world;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use engine::{Engine, Kind};

const VERSION: &str = "0.6.0";
const EVAL_TSV: &str = include_str!("../data/eval_vi.tsv");

fn main() {
    let mut args: Vec<String> = env::args().skip(1).collect();

    // --mcp-demo: chạy chính BAMBOO như một MCP server qua stdio (JSON-RPC 2.0, mỗi dòng một tin).
    // Dùng để thử MCP mà không cần cài server ngoài (xem mcp.json mẫu trong thư mục dự án).
    if args.iter().any(|a| a == "--mcp-demo") {
        mcp::run_demo_server();
        return;
    }

    // --model <bamboo-1|bamboo-2> (hoặc -m): chọn model mặc định cho phiên này (cũng dùng cho --web).
    if let Some(pos) = args.iter().position(|a| a == "--model" || a == "-m") {
        let raw = match args.get(pos + 1) {
            Some(v) => v.clone(),
            None => {
                eprintln!("Thiếu tên model sau --model. Chọn: bamboo-1 (miễn phí) hoặc bamboo-2 (test, khuyến nghị).");
                std::process::exit(2);
            }
        };
        match llm::Profile::from_id(&raw) {
            Some(p) => env::set_var("BAMBOO_MODEL", p.id()),
            None => {
                eprintln!("Model không hợp lệ: '{}'. Chọn: bamboo-1 (miễn phí) hoặc bamboo-2 (test, khuyến nghị).", raw);
                std::process::exit(2);
            }
        }
        args.drain(pos..=pos + 1);
    }

    // --image <đường dẫn> (lặp lại được, tối đa 3): gửi kèm ảnh cho câu hỏi --ask.
    // Có ảnh thì BAMBOO tự định tuyến sang model xem ảnh, bất kể đang chọn BAMBOO-1 hay BAMBOO-2.
    let mut image_paths: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--image" || args[i] == "-i" {
            if i + 1 >= args.len() {
                eprintln!("Thiếu đường dẫn ảnh sau --image. Ví dụ: bamboo --ask \"mô tả ảnh này\" --image anh.png");
                std::process::exit(2);
            }
            image_paths.push(args[i + 1].clone());
            args.drain(i..=i + 1);
        } else {
            i += 1;
        }
    }

    let memory_path = memory_path();
    match args.first().map(|s| s.as_str()) {
        None => run_repl(memory_path),
        Some("--help") | Some("-h") => print_help(),
        Some("--version") | Some("-V") => println!("BAMBOO-1 v{}", VERSION),
        Some("--ai") => {
            println!("Model mặc định: {}", default_model_name());
            println!("  BAMBOO-1 (miễn phí)         : {}", llm::status(llm::Profile::Bamboo1));
            println!("  BAMBOO-2 (test, khuyến nghị): {}", llm::status(llm::Profile::Bamboo2));
            println!("  BAMBOO-Local (chạy trên máy): {}", local::status_line());
            println!("  Xem ảnh (tự động có ảnh)    : {}", llm::status_vision());
            println!("  Dự phòng (khi bị giới hạn)  : {}", llm::status_backup());
            println!("  Mã thiết bị ẩn danh         : {}", llm::status_device_id());
            println!("  Trả lời                     : {}",
                if engine::env_kb_first() {
                    "ưu tiên kho tri thức nội bộ (BAMBOO_KB_FIRST=1) — model chỉ dùng khi kho không có mục khớp"
                } else {
                    "model đang chọn trả lời trực tiếp — kho tri thức chỉ dự phòng khi không gọi được model (BAMBOO_KB_FIRST=1 để ưu tiên kho)"
                });
            println!("  BAMBOO_AI=0                 tắt hẳn phần trả lời thay thế (chỉ trả lời từ kho tri thức)");
            println!("  BAMBOO_MODEL                model mặc định: bamboo-1 | bamboo-2");
            println!("  BAMBOO_KB_FIRST=1           ưu tiên kho tri thức nội bộ (trả lời tức thì) thay vì để model trả lời trực tiếp");
            println!("  BAMBOO_REASONING            mức suy luận mặc định cho BAMBOO-1: low | medium | high | max");
            println!("  Tài khoản / lịch sử chat    : {} ({} credits/người dùng/ngày; quản trị tại /admin)",
                accounts::Store::open().dir_display(), accounts::DAILY_CREDITS);
            println!("  BAMBOO_LLM_URL / BAMBOO_LLM_MODEL / BAMBOO_LLM_KEY / BAMBOO_LLM_STYLE   cấu hình BAMBOO-1");
            println!("  BAMBOO2_URL / BAMBOO2_MODEL / BAMBOO2_KEY / BAMBOO2_STYLE               cấu hình BAMBOO-2");
            println!("  BAMBOO_VISION_URL / BAMBOO_VISION_MODEL / BAMBOO_VISION_KEY             model xem ảnh (khi gửi kèm ảnh, cả BAMBOO-1 lẫn BAMBOO-2)");
            println!("  BAMBOO_VISION_MODELS        danh sách model xem ảnh cách nhau bởi dấu phẩy, thử lần lượt khi model trước lỗi");
            println!("  BAMBOO_BACKUP_URL / BAMBOO_BACKUP_MODEL / BAMBOO_BACKUP_KEY             cấu hình dự phòng (thử khi hồ sơ chính bị giới hạn/lỗi)");
            println!("  BAMBOO_DEVICE_ID=0          tắt mã thiết bị ẩn danh (mặc định gửi X-Device-Id + user)");
            println!("  Tìm kiếm web: {} · Kỹ năng: {} · MCP: {}",
                if websearch::enabled() { "bật (BAMBOO_SEARCH=0 để tắt)" } else { "tắt" },
                skills::dir().display(),
                match mcp::config_path() { Some(p) => p.display().to_string(), None => "chưa có mcp.json".to_string() });
        }
        Some("--skills") => {
            let list = skills::load_all();
            println!("{}", skills::format_list(&list));
        }
        Some("--ask") | Some("-a") => {
            let q = args[1..].join(" ");
            if q.trim().is_empty() {
                eprintln!("Thiếu câu hỏi. Ví dụ: bamboo --ask \"thủ đô của Việt Nam là gì?\"");
                std::process::exit(2);
            }
            let images = match load_images(&image_paths) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Lỗi ảnh gửi kèm: {}", e);
                    std::process::exit(1);
                }
            };
            let (mut eng, load_ms) = build_engine(memory_path);
            let t = Instant::now();
            let ans = eng.ask_with_images(&q, &images);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            println!("{}", ans.text);
            if eng.trace {
                eprintln!(
                    "[{} · {} · {:.2} ms · nạp mô hình {:.1} ms]",
                    ans.kind.label(),
                    ans.detail,
                    ms,
                    load_ms
                );
            }
        }
        Some("--explain") | Some("-e") => {
            let q = args[1..].join(" ");
            if q.trim().is_empty() {
                eprintln!("Thiếu câu hỏi. Ví dụ: bamboo --explain \"thủ đô của Việt Nam là gì?\"");
                std::process::exit(2);
            }
            let (mut eng, _) = build_engine(memory_path);
            // --explain là công cụ chẩn đoán tầng truy hồi kho tri thức → tạm bật chế độ ưu tiên kho
            // để xem ứng viên/điểm số, không gọi model.
            eng.kb_first = true;
            eng.explain(&q);
            let t = Instant::now();
            let ans = eng.ask(&q);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            println!("\n{}", ans.text);
            println!(
                "[{} · {} · điểm {:.2} · {:.2} ms]",
                ans.kind.label(),
                ans.detail,
                ans.score,
                ms
            );
        }
        Some("--teach") | Some("-t") => {
            let rest = args[1..].join(" ");
            let Some((q, a)) = rest.split_once("=>") else {
                eprintln!("Cú pháp: bamboo --teach \"câu hỏi => câu trả lời\"");
                std::process::exit(2);
            };
            let (mut eng, _) = build_engine(memory_path);
            match eng.teach(q, a) {
                Ok((id, saved)) => println!(
                    "[Đã học mục {}]{}",
                    id,
                    if saved {
                        format!(" — lưu tại {}", eng.memory_path.display())
                    } else {
                        " — chưa ghi được đĩa, chỉ nhớ trong phiên này".to_string()
                    }
                ),
                Err(e) => {
                    eprintln!("Lỗi: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Some("--learn") | Some("-l") => {
            let rest = &args[1..];
            let (pages, words): (usize, Vec<&str>) = match rest.iter().position(|a| a == "--pages") {
                Some(pos) => {
                    let n = rest.get(pos + 1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(2);
                    let mut words: Vec<&str> = rest[..pos].iter().map(|s| s.as_str()).collect();
                    words.extend(rest[pos + 2..].iter().map(|s| s.as_str()));
                    (n, words)
                }
                None => (2, rest.iter().map(|s| s.as_str()).collect()),
            };
            let input = words.join(" ");
            if input.trim().is_empty() {
                eprintln!("Cú pháp: bamboo --learn \"URL hoặc chủ đề\" [--pages N]");
                std::process::exit(2);
            }
            let (mut eng, _) = build_engine(memory_path);
            let report = autolearn::self_learn(&mut eng, &input, pages);
            print_learn_report(&report);
        }
        Some("--eval") => {
            let (mut eng, load_ms) = build_engine(memory_path);
            run_eval(&mut eng, load_ms);
        }
        Some("--bench") => {
            let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let (mut eng, load_ms) = build_engine(memory_path);
            run_bench(&mut eng, n, load_ms);
        }
        Some("--dump-kb") => {
            // Xuất kho tri thức (kho biên soạn tay + kho sinh từ world_seed, bỏ bảng số học vì
            // bản JS tự tính) ra JSON để nhúng vào Cloudflare Worker (BAMBOO-1 dùng dữ liệu sẵn).
            let curated = kb::parse_entries(kb::SEED_KB);
            let mut curated_q: std::collections::HashSet<String> = std::collections::HashSet::new();
            for e in &curated {
                for q in &e.questions {
                    curated_q.insert(text::fold_norm(q));
                }
            }
            let world = world::build_entries();
            let mut out = String::from("[");
            let mut n = 0usize;
            for e in curated.iter().chain(world.iter()) {
                if e.world {
                    let kind = e.id.split('-').next().unwrap_or("");
                    if !matches!(kind, "w" | "c" | "v" | "e") {
                        continue;
                    }
                    if e.questions.iter().any(|q| curated_q.contains(&text::fold_norm(q))) {
                        continue;
                    }
                }
                if n > 0 {
                    out.push(',');
                }
                n += 1;
                let qs: Vec<String> = e.questions.iter().map(|q| json::quote(q)).collect();
                out.push_str(&format!(
                    "{{\"id\":{},\"l\":{},\"w\":{},\"q\":[{}],\"a\":{}}}",
                    json::quote(&e.id),
                    json::quote(e.lang.code()),
                    if e.world { "true" } else { "false" },
                    qs.join(","),
                    json::quote(&e.answer)
                ));
            }
            out.push(']');
            match args.get(1) {
                Some(path) => {
                    if let Err(err) = std::fs::write(path, &out) {
                        eprintln!("Không ghi được {}: {}", path, err);
                        std::process::exit(1);
                    }
                    println!("Đã ghi {} mục vào {}", n, path);
                }
                None => println!("{}", out),
            }
        }
        Some("--web") | Some("-w") => {
            let port: u16 = match args.get(1) {
                None => web::DEFAULT_PORT,
                Some(raw) => match raw.parse() {
                    Ok(p) if p > 0 => p,
                    _ => {
                        eprintln!("Cổng không hợp lệ: {}. Ví dụ: bamboo --web 8787", raw);
                        std::process::exit(2);
                    }
                },
            };
            web::serve(memory_path, port);
        }
        Some(other) => {
            eprintln!("Tham số lạ: {}\n", other);
            print_help();
            std::process::exit(2);
        }
    }
}

fn memory_path() -> PathBuf {
    if let Ok(p) = env::var("BAMBOO_MEMORY") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("bamboo_memory.tsv")
}

fn build_engine(memory_path: PathBuf) -> (Engine, f64) {
    let t = Instant::now();
    let eng = Engine::new(memory_path);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    (eng, ms)
}

/// Đọc tối đa 3 ảnh từ đĩa cho `--ask --image`: nhận .png/.jpg/.jpeg/.webp/.gif, mỗi ảnh ≤ 3 MB,
/// mã hoá Base64 để gửi cho model xem ảnh.
fn load_images(paths: &[String]) -> Result<Vec<llm::Image>, String> {
    const MAX_IMAGES: usize = 3;
    const MAX_BYTES: usize = 3 * 1024 * 1024;
    if paths.len() > MAX_IMAGES {
        return Err(format!("chỉ gửi tối đa {} ảnh mỗi câu hỏi", MAX_IMAGES));
    }
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let path = PathBuf::from(p);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let mime = match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            _ => return Err(format!("'{}': chỉ hỗ trợ ảnh .png, .jpg, .jpeg, .webp hoặc .gif", p)),
        };
        let meta = std::fs::metadata(&path).map_err(|e| format!("không đọc được '{}': {}", p, e))?;
        if meta.len() as usize > MAX_BYTES {
            return Err(format!("'{}' quá lớn (tối đa {} MB mỗi ảnh)", p, MAX_BYTES / 1024 / 1024));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("không đọc được '{}': {}", p, e))?;
        if bytes.is_empty() {
            return Err(format!("'{}' rỗng", p));
        }
        out.push(llm::Image { mime: mime.to_string(), data: b64::encode(&bytes) });
    }
    Ok(out)
}

fn print_help() {
    println!(
        "BAMBOO-1 v{} — mô hình ngôn ngữ nhỏ gọn (Việt–Anh–Trung), không mạng nơ-ron, viết bằng Rust thuần.\n\n\
Cách dùng:\n  \
bamboo                         Trò chuyện tương tác (REPL)\n  \
bamboo --ask \"câu hỏi\"         Hỏi một câu rồi thoát\n  \
bamboo --ask \"câu hỏi\" --image ảnh.png   Gửi kèm ảnh (tối đa 3) → tự định tuyến sang model xem ảnh\n  \
bamboo --teach \"hỏi => đáp\"    Dạy kiến thức mới (lưu vào bamboo_memory.tsv)\n  \
bamboo --learn \"URL|chủ đề\"    Tự học từ web: tải, tóm tắt, tự kiểm tra rồi lưu (kèm --pages N)\n  \
bamboo --eval                  Chạy bộ kiểm thử độ chính xác\n  \
bamboo --bench [N]             Đo tốc độ trả lời (mặc định 2000 câu)\n  \
bamboo --web [cổng]            Mở giao diện chat web cục bộ (mặc định cổng 8787)\n  \
bamboo --model <tên>           Chọn model: bamboo-1 (miễn phí) | bamboo-2 (test, khuyến nghị)\n  \
bamboo --ai                    Xem trạng thái 2 model, tìm kiếm web, kỹ năng, MCP\n  \
bamboo --skills                Liệt kê kỹ năng trong thư mục skills/\n  \
bamboo --mcp-demo              Chạy BAMBOO như một MCP server qua stdio (để thử MCP)\n  \
bamboo --version | --help\n\n\
Biến môi trường:\n  \
BAMBOO_MEMORY   đường dẫn tệp ghi nhớ (mặc định ./bamboo_memory.tsv)\n  \
BAMBOO_MODEL    model mặc định: bamboo-1 | bamboo-2 (mặc định bamboo-1)\n  \
BAMBOO_AI=0     tắt phần trả lời thay thế, chỉ dùng kho tri thức (giống bản v0.4.0)\n  \
BAMBOO_KB_FIRST=1  ưu tiên kho tri thức nội bộ (trả lời tức thì); mặc định model đang chọn trả lời trực tiếp, kho chỉ dự phòng\n  \
BAMBOO_REASONING   mức suy luận mặc định cho BAMBOO-1: low | medium | high | max (mặc định medium)\n  \
BAMBOO_DATA_DIR    thư mục lưu tài khoản, phiên đăng nhập và lịch sử chat (mặc định %LOCALAPPDATA%\\BAMBOO)\n  \
BAMBOO_ADMIN_PASSWORD  đổi mật khẩu quản trị (/admin)\n  \
BAMBOO_LLM_URL / BAMBOO_LLM_MODEL / BAMBOO_LLM_KEY / BAMBOO_LLM_STYLE  cấu hình BAMBOO-1\n  \
BAMBOO2_URL / BAMBOO2_MODEL / BAMBOO2_KEY / BAMBOO2_STYLE              cấu hình BAMBOO-2\n  \
BAMBOO_VISION_URL / BAMBOO_VISION_MODEL / BAMBOO_VISION_KEY            model xem ảnh khi gửi kèm ảnh\n  \
BAMBOO_VISION_MODELS  danh sách model xem ảnh (cách nhau bởi dấu phẩy) thử lần lượt: chính → dự phòng\n  \
BAMBOO_BACKUP_URL / BAMBOO_BACKUP_MODEL / BAMBOO_BACKUP_KEY / BAMBOO_BACKUP_STYLE  cấu hình dự phòng khi bị giới hạn/lỗi\n  \
BAMBOO_DEVICE_ID=0  tắt mã thiết bị ẩn danh (mặc định gửi X-Device-Id + user; BAMBOO_DEVICE_ID_FILE đổi tệp lưu)\n  \
BAMBOO_SEARCH=0 tắt tìm kiếm web (mặc định bật, dùng DuckDuckGo)\n  \
BAMBOO_MCP_CONFIG  đường dẫn mcp.json (mặc định ./mcp.json nếu có)\n  \
BAMBOO_SKILLS_DIR  thư mục kỹ năng (mặc định ./skills)",
        VERSION
    );
}

/// Tên model mặc định đang chọn (theo --model / BAMBOO_MODEL), dùng cho dòng trạng thái.
fn default_model_name() -> String {
    env::var("BAMBOO_MODEL")
        .ok()
        .and_then(|s| llm::Profile::from_id(&s))
        .unwrap_or(llm::Profile::Bamboo1)
        .name()
        .to_string()
}

fn read_line(reader: &mut impl BufRead, prompt: &str) -> Option<String> {
    print!("{}", prompt);
    io::stdout().flush().ok();
    let mut s = String::new();
    match reader.read_line(&mut s) {
        Ok(0) => None,
        Ok(_) => Some(s.trim().to_string()),
        Err(_) => None,
    }
}

fn print_answer(ans: &engine::Answer, trace: bool, ms: f64) {
    println!("BAMBOO> {}", ans.text);
    if trace {
        let mut meta: Vec<String> = vec![ans.kind.label().to_string()];
        if let Some(id) = &ans.doc_id {
            meta.push(format!("nguồn {}", id));
        }
        if ans.score > 0.0 {
            meta.push(format!("điểm {:.2}", ans.score));
        }
        if !ans.detail.is_empty() {
            meta.push(ans.detail.clone());
        }
        meta.push(format!("{:.2} ms", ms));
        println!("        [{}]", meta.join(" · "));
    }
}

fn run_repl(memory_path: PathBuf) {
    let (mut eng, load_ms) = build_engine(memory_path);
    println!("================================================================");
    println!("  BAMBOO-1 v{} · mô hình ngôn ngữ đa ngôn ngữ (Việt–Anh–Trung) — Rust thuần", VERSION);
    println!("  Bộ nhớ Kết hợp Nhị phân 2048-bit · BM25 · n-gram · bộ luật");
    println!(
        "  {} mục tri thức · {} câu hỏi mẫu · nạp trong {:.1} ms",
        eng.entries.len(),
        eng.question_count(),
        load_ms
    );
    println!(
        "  Model: {} (đổi bằng /model bamboo-1 | bamboo-2) · web search: {} · kỹ năng: {} · MCP: {}",
        eng.model.name(),
        if eng.web_search && websearch::enabled() { "bật" } else { "tắt" },
        skills::load_all().len(),
        if eng.mcp_enabled { "bật" } else { "tắt" }
    );
    println!("  Gõ /help để xem lệnh, /thoat để thoát.");
    println!("================================================================");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        let Some(input) = read_line(&mut reader, "\nBạn> ") else {
            println!();
            break;
        };
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(cmd) = input.strip_prefix('/') {
            let line = format!("/{}", cmd);
            if !handle_command(&line, &mut eng, &mut reader) {
                break;
            }
            continue;
        }
        let t = Instant::now();
        let ans = eng.ask(input);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        print_answer(&ans, eng.trace, ms);
    }
}

fn handle_command(cmd_line: &str, eng: &mut Engine, reader: &mut impl BufRead) -> bool {
    let mut parts = cmd_line.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_lowercase();
    let rest = parts.next().unwrap_or("").trim().to_string();
    match cmd.as_str() {
        "/thoat" | "/quit" | "/exit" | "/q" => {
            println!("Tạm biệt bạn! Hẹn gặp lại.");
            return false;
        }
        "/help" | "/h" | "/?" => println!("{}", rules::HELP_TEXT),
        "/model" | "/chonmodel" => {
            if rest.is_empty() {
                println!(
                    "[Model đang dùng: {}] — đổi bằng /model bamboo-1 (miễn phí) hoặc /model bamboo-2 (test, khuyến nghị)",
                    eng.model.name()
                );
            } else {
                match llm::Profile::from_id(&rest) {
                    Some(p) => {
                        eng.model = p;
                        println!("[Đã chọn {} — {}]", p.name(), if p.is_free() { "model miễn phí" } else { "model test, thông minh hơn" });
                    }
                    None => println!("[Lỗi] Model không hợp lệ '{}'. Chọn: bamboo-1 hoặc bamboo-2.", rest),
                }
            }
        }
        "/ky-nang" | "/skills" => println!("{}", skills::format_list(&skills::load_all())),
        "/nguon" => {
            eng.trace = !eng.trace;
            println!(
                "[Hiển thị nguồn và điểm số: {}]",
                if eng.trace { "BẬT" } else { "TẮT" }
            );
        }
        "/thongke" | "/stats" => print_stats(eng),
        "/luu" => println!("[Kiến thức đã học được lưu tại: {}]", eng.memory_path.display()),
        "/hoc" | "/day" => {
            let (q, a) = if let Some((q, a)) = rest.split_once("=>") {
                (q.trim().to_string(), a.trim().to_string())
            } else {
                let q = if !rest.is_empty() {
                    rest.clone()
                } else {
                    match read_line(reader, "Câu hỏi cần dạy: ") {
                        Some(s) if !s.is_empty() => s,
                        _ => {
                            println!("[Đã huỷ]");
                            return true;
                        }
                    }
                };
                let a = match read_line(reader, "Câu trả lời: ") {
                    Some(s) if !s.is_empty() => s,
                    _ => {
                        println!("[Đã huỷ]");
                        return true;
                    }
                };
                (q, a)
            };
            match eng.teach(&q, &a) {
                Ok((id, saved)) => println!(
                    "[Đã học mục {}]{}",
                    id,
                    if saved {
                        format!(" và lưu vào {}", eng.memory_path.display())
                    } else {
                        " (chưa ghi được đĩa — chỉ nhớ trong phiên này)".to_string()
                    }
                ),
                Err(e) => println!("[Lỗi] {}", e),
            }
        }
        "/hocweb" | "/tuhoc" | "/learn" => {
            if rest.is_empty() {
                println!("[Cú pháp] /hocweb <URL hoặc chủ đề> — ví dụ: /hocweb https://vi.wikipedia.org/wiki/Rust");
            } else {
                let report = autolearn::self_learn(eng, &rest, 2);
                print_learn_report(&report);
            }
        }
        "/dung" | "/sai" => {
            let id = rest.split_whitespace().next().unwrap_or("");
            if id.is_empty() {
                println!("[Cú pháp] {} <id mục> — ví dụ: {} prog-40", cmd, cmd);
            } else {
                let correct = cmd == "/dung";
                match eng.vote(id, correct) {
                    Ok(score) => println!(
                        "[Đã ghi phiếu {} cho mục {} — điểm tin cậy {}]{}",
                        if correct { "đúng" } else { "sai" },
                        id,
                        score,
                        if score < 0 { " Mục này sẽ không còn được dùng để trả lời." } else { "" }
                    ),
                    Err(e) => println!("[Lỗi] {}", e),
                }
            }
        }
        "/viet" => {
            let seed = rest.strip_prefix("tiep ").unwrap_or(&rest).trim();
            let out = eng.continue_text(seed);
            if out.is_empty() {
                println!("[Tôi chưa có đủ mẫu câu để viết tiếp.]");
            } else {
                println!("BAMBOO> {}", out);
            }
        }
        _ => println!("[Không rõ lệnh '{}'. Gõ /help để xem danh sách lệnh.]", cmd),
    }
    true
}

fn print_stats(eng: &Engine) {
    let (uni, bi, tri, total) = eng.ngram.stats();
    let learned = eng.learned_count();
    println!(
        "  Mục tri thức      : {} (biên soạn {}, sinh tự động {}, đã học {})",
        eng.entries.len(),
        eng.curated_count(),
        eng.world_count(),
        learned
    );
    println!("  Câu hỏi mẫu       : {}", eng.question_count());
    println!("  Từ vựng chỉ mục   : {} token (dạng bỏ dấu)", eng.vocab_len());
    println!(
        "  Từ điển vốn từ    : {} từ (Việt {}, Anh {}, Trung {})",
        eng.lexicon_total(),
        eng.lexicon.count(lang::Lang::Vi),
        eng.lexicon.count(lang::Lang::En),
        eng.lexicon.count(lang::Lang::Zh)
    );
    println!(
        "  Ngữ cảnh hội thoại: {} / {} token ({} lượt, đã loại {})",
        eng.context.tokens_used(),
        eng.context.capacity(),
        eng.context.len(),
        eng.context.evicted()
    );
    println!(
        "  Siêu vector BAM   : {} vector × 2048 bit ≈ {} KB",
        eng.entries.len(),
        eng.entries.len() * 256 / 1024
    );
    println!(
        "  Tự học từ web     : {} mục có nguồn · {} mục bị ẩn do phiếu sai",
        eng.sourced_count(),
        eng.hidden_count()
    );
    println!("  Model đang chọn   : {}", eng.model.name());
    println!(
        "  Trả lời thay thế  : BAMBOO-1 {} · BAMBOO-2 {}",
        llm::status(llm::Profile::Bamboo1),
        llm::status(llm::Profile::Bamboo2)
    );
    println!("  Model xem ảnh     : {}", llm::status_vision());
    println!("  Cấu hình dự phòng : {}", llm::status_backup());
    println!("  Mã thiết bị       : {}", llm::status_device_id());
    println!(
        "  Tìm kiếm web      : {} · Kỹ năng: {} · MCP: {}",
        if eng.web_search && websearch::enabled() { "bật" } else { "tắt" },
        skills::load_all().len(),
        if eng.mcp_enabled { "bật" } else { "tắt" }
    );
    println!("  N-gram            : {} unigram, {} bigram, {} trigram ({} lượt đếm)", uni, bi, tri, total);
    println!("  Tệp ghi nhớ       : {}", eng.memory_path.display());
}

/// In báo cáo một lượt tự học web để người dùng biết mô hình đã nhận gì, bỏ gì và vì sao.
fn print_learn_report(r: &autolearn::LearnReport) {
    println!(
        "[Tự học] {} trang có nội dung · nhận {} mục · loại {} mục",
        r.pages,
        r.accepted.len(),
        r.rejected.len()
    );
    for item in &r.accepted {
        println!("  + {}  {}  ← {}", item.id, item.question, item.source);
    }
    for rej in &r.rejected {
        println!("  - Bỏ: {}  ({})", rej.question, rej.reason);
    }
    for e in &r.errors {
        println!("  ! Lỗi: {}", e);
    }
}

fn load_eval() -> Vec<(String, String)> {
    EVAL_TSV
        .lines()
        .filter_map(|l| {
            let l = l.trim();
            if l.is_empty() || l.starts_with('#') {
                None
            } else {
                l.split_once('\t')
                    .map(|(id, q)| (id.trim().to_string(), q.trim().to_string()))
            }
        })
        .collect()
}

fn run_eval(eng: &mut Engine, load_ms: f64) {
    // Chỉ đo năng lực thật của kho tri thức BAMBOO; tắt phần trả lời thay thế để kết quả
    // không phụ thuộc mạng và không bị "che" các câu ngoài phạm vi.
    eng.llm_bamboo1 = None;
    eng.llm_bamboo2 = None;
    eng.llm_vision.clear();
    eng.web_search = false;
    eng.mcp_enabled = false;
    let items = load_eval();
    let mut pos_ok = 0usize;
    let mut pos_total = 0usize;
    let mut neg_total = 0usize;
    let mut neg_ok = 0usize;
    let mut skill_total = 0usize;
    let mut skill_ok = 0usize;
    let mut lats: Vec<f64> = Vec::with_capacity(items.len());
    let mut fails: Vec<String> = Vec::new();
    println!(
        "Đánh giá trên {} câu hỏi (tri thức diễn đạt khác kho gốc, ngoài phạm vi, và câu kỹ năng):",
        items.len()
    );
    for (id, q) in &items {
        let t = Instant::now();
        let a = eng.ask(q);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        lats.push(ms);
        let hit = if id == "-" {
            neg_total += 1;
            let refused = a.doc_id.is_none();
            if refused {
                neg_ok += 1;
            }
            refused
        } else if id == "!" {
            skill_total += 1;
            let answered = a.doc_id.is_none() && !matches!(a.kind, Kind::Unknown | Kind::Uncertain);
            if answered {
                skill_ok += 1;
            }
            answered
        } else {
            pos_total += 1;
            let right = a.doc_id.as_deref() == Some(id.as_str());
            if right {
                pos_ok += 1;
            }
            right
        };
        if !hit {
            fails.push(format!(
                "  - [{}] {}  ->  nhận: {} ({})",
                id,
                q,
                a.doc_id.clone().unwrap_or_else(|| format!("[{}]", a.kind.label())),
                a.detail
            ));
        }
        println!(
            "  {} {:<9} {}  =>  {}  (điểm {:.2} · phủ {:.2})",
            if hit { "OK  " } else { "MISS" },
            id,
            q,
            a.doc_id.clone().unwrap_or_else(|| format!("[{}]", a.kind.label())),
            a.score,
            a.coverage
        );
    }
    let mut sorted = lats.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| sorted[((sorted.len() as f64 - 1.0) * p).round() as usize];
    let avg = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
    println!(
        "\nCâu tri thức (top-1 đúng): {}/{} = {:.1}%",
        pos_ok,
        pos_total,
        100.0 * pos_ok as f64 / pos_total.max(1) as f64
    );
    println!(
        "Câu ngoài phạm vi (không bịa, trả lời không có nguồn tri thức): {}/{} = {:.1}%",
        neg_ok,
        neg_total,
        100.0 * neg_ok as f64 / neg_total.max(1) as f64
    );
    println!(
        "Câu kỹ năng (trò chuyện / lập trình / tính toán trả lời được): {}/{} = {:.1}%",
        skill_ok,
        skill_total,
        100.0 * skill_ok as f64 / skill_total.max(1) as f64
    );
    println!(
        "Độ trễ: trung bình {:.3} ms · p50 {:.3} ms · p95 {:.3} ms · nạp mô hình {:.1} ms",
        avg,
        pct(0.5),
        pct(0.95),
        load_ms
    );
    if !fails.is_empty() {
        println!("Các câu chưa đạt:");
        for f in fails {
            println!("{}", f);
        }
    }
}

fn run_bench(eng: &mut Engine, n: usize, load_ms: f64) {
    let items = load_eval();
    let qs: Vec<String> = items.iter().map(|(_, q)| q.clone()).collect();
    if qs.is_empty() {
        println!("Không có câu hỏi kiểm thử để đo.");
        return;
    }
    for q in qs.iter().cycle().take(200) {
        let _ = eng.ask(q);
    }
    let mut lat: Vec<f64> = Vec::with_capacity(n);
    let t_all = Instant::now();
    for i in 0..n {
        let q = &qs[i % qs.len()];
        let t = Instant::now();
        let _ = eng.ask(q);
        lat.push(t.elapsed().as_secs_f64() * 1e6); // microsecond
    }
    let total = t_all.elapsed().as_secs_f64();
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| lat[((lat.len() as f64 - 1.0) * p).round() as usize];
    let avg = lat.iter().sum::<f64>() / lat.len() as f64;
    println!("Đo tốc độ: {} câu hỏi (luân phiên {} câu kiểm thử, đã khởi động 200 lượt)", n, qs.len());
    println!("  Nạp mô hình : {:.2} ms", load_ms);
    println!("  Tổng thời gian: {:.1} ms", total * 1000.0);
    println!("  Trung bình  : {:.1} µs/câu", avg);
    println!("  p50         : {:.1} µs", pct(0.5));
    println!("  p95         : {:.1} µs", pct(0.95));
    println!("  p99         : {:.1} µs", pct(0.99));
    println!("  Chậm nhất   : {:.1} µs", lat[lat.len() - 1]);
    println!("  Thông lượng : {:.0} câu/giây", n as f64 / total);
}
