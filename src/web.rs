//! Máy chủ web cục bộ cho BAMBOO-1: giao diện chat + API JSON, chỉ dùng thư viện chuẩn.
//!
//! Tuyến:
//!   GET  /            -> giao diện chat (web/index.html nhúng sẵn)
//!   GET  /api/stats   -> thống kê mô hình
//!   GET  /api/models  -> danh sách model chọn được (BAMBOO-1 miễn phí, BAMBOO-2 test/khuyến nghị),
//!                        mức reasoning hỗ trợ và chế độ kho mặc định
//!   GET  /api/auth/me -> thông tin tài khoản đang đăng nhập + credits còn lại hôm nay
//!   POST /api/auth/register | /api/auth/login | /api/auth/logout -> tài khoản & phiên cookie
//!   GET/POST/DELETE /api/chats[/:id] -> lịch sử trò chuyện riêng của từng tài khoản
//!   POST /api/ask     -> {"text": "...", "model": "bamboo-1"|"bamboo-2", "kb": true|false,
//!                         "reasoning": "low"|"medium"|"high"|"max", "chat_id": "...",
//!                         "images": [{"mime","data"}]}
//!                        (`kb` false/mặc định = model trả lời trực tiếp; có ảnh trừ 2 credit/token phản hồi)
//!                        -> câu trả lời kèm chat_id, credits và ngữ cảnh; có ảnh tự định tuyến model xem ảnh
//!   POST /api/teach   -> {"question": "...", "answer": "..."} -> học mục mới
//!   POST /api/learn   -> {"query": "URL hoặc chủ đề", "pages": "2"} -> tự học từ web
//!   POST /api/feedback-> {"id": "prog-40", "verdict": "dung"|"sai"} -> phiếu đúng/sai
//!   POST /api/viet    -> {"seed": "..."} -> viết tiếp văn bản

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::accounts::{self, Store, User};
use crate::autolearn;
use crate::engine::{Engine, Kind};
use crate::llm::Reasoning;

const INDEX_HTML: &str = include_str!("../web/index.html");
const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Câu hỏi chữ nhỏ, nhưng ảnh gửi kèm (Base64) có thể vài MB → nới hạn mức thân yêu cầu.
const MAX_BODY_BYTES: usize = 14 * 1024 * 1024;
const MAX_QUESTION_CHARS: usize = 1000;
const MAX_ANSWER_CHARS: usize = 2000;
/// Số ảnh tối đa mỗi câu hỏi và kích thước giải mã tối đa mỗi ảnh (byte).
const MAX_IMAGES: usize = 3;
const MAX_IMAGE_BYTES: usize = 3 * 1024 * 1024;
const IMAGE_MIMES: [&str; 4] = ["image/png", "image/jpeg", "image/webp", "image/gif"];
const READ_TIMEOUT_SECS: u64 = 15;
/// Tự học có thể tải vài trang mạng (mỗi trang tối đa 15 giây) nên thời gian ghi phải rộng hơn.
const WRITE_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_PORT: u16 = 8787;

struct AppState {
    engine: Mutex<Engine>,
    accounts: Mutex<Store>,
    load_ms: f64,
}

struct Request {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
    cookie: String,
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        HttpError { status, message: message.into() }
    }
}

/// Chạy máy chủ web tại 127.0.0.1:`port` cho tới khi bị dừng.
pub fn serve(memory_path: PathBuf, port: u16) {
    let start = Instant::now();
    let engine = Engine::new(memory_path);
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let state = Arc::new(AppState {
        engine: Mutex::new(engine),
        accounts: Mutex::new(Store::open()),
        load_ms,
    });

    let addr = format!("127.0.0.1:{}", port);
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Không mở được cổng {}: {}", addr, e);
            std::process::exit(1);
        }
    };

    println!("================================================================");
    println!("  BAMBOO-1 v{} · giao diện chat cục bộ", crate::VERSION);
    println!("  Mở trình duyệt tại: http://{}", addr);
    println!("  Mô hình nạp trong {:.1} ms · chỉ nghe trên 127.0.0.1", load_ms);
    println!("  Nhấn Ctrl+C để dừng máy chủ.");
    println!("================================================================");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    if let Err(e) = handle_connection(stream, &state) {
                        eprintln!("[web] lỗi xử lý kết nối: {}", e);
                    }
                });
            }
            Err(e) => eprintln!("[web] lỗi nhận kết nối: {}", e),
        }
    }
}

fn handle_connection(mut stream: TcpStream, state: &AppState) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(WRITE_TIMEOUT_SECS)));

    let (status, content_type, body, cookie) = match read_request(&mut stream) {
        Ok(req) => route(&req, state),
        Err(err) => error_response(err),
    };
    send_response(&mut stream, status, content_type, &body, cookie.as_deref())
}

fn read_request(stream: &mut TcpStream) -> Result<Request, HttpError> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_bytes(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpError::new(431, "Phần đầu yêu cầu quá lớn"));
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|_| HttpError::new(408, "Hết thời gian chờ gửi yêu cầu"))?;
        if n == 0 {
            return Err(HttpError::new(400, "Kết nối rỗng"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("");
    if method.is_empty() || target.is_empty() {
        return Err(HttpError::new(400, "Dòng yêu cầu không hợp lệ"));
    }
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };

    let content_length = parse_content_length(&head)?;
    if content_length > MAX_BODY_BYTES {
        return Err(HttpError::new(413, "Nội dung yêu cầu quá lớn"));
    }

    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        let n = stream
            .read(&mut chunk)
            .map_err(|_| HttpError::new(408, "Hết thời gian chờ gửi nội dung"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);
    let cookie = header_value(&head, "cookie").unwrap_or_default();

    Ok(Request { method, path, query, body, cookie: cookie.to_string() })
}

fn query_param(req: &Request, name: &str) -> Option<String> {
    for part in req.query.split('&') {
        let (k, v) = part.split_once('=')?;
        if k == name {
            return Some(v.replace('+', " "));
        }
    }
    None
}

/// Đọc giá trị một header (không phân biệt hoa/thường).
fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.split("\r\n").skip(1).find_map(|line| {
        let (k, v) = line.split_once(':')?;
        if k.trim().eq_ignore_ascii_case(name) {
            Some(v.trim())
        } else {
            None
        }
    })
}

/// Trích mã phiên từ header Cookie.
fn session_token(req: &Request) -> Option<String> {
    for part in req.cookie.split(';') {
        let (k, v) = part.split_once('=')?;
        if k.trim() == accounts::SESSION_COOKIE {
            let v = v.trim().to_string();
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

/// Trích mã phiên quản trị từ header Cookie.
fn admin_token(req: &Request) -> Option<String> {
    for part in req.cookie.split(';') {
        let (k, v) = part.split_once('=')?;
        if k.trim() == accounts::ADMIN_COOKIE {
            let v = v.trim().to_string();
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn lock_accounts(state: &AppState) -> std::sync::MutexGuard<'_, Store> {
    state.accounts.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn auth_user(req: &Request, state: &AppState) -> Option<User> {
    let token = session_token(req)?;
    lock_accounts(state).session_user(&token)
}

fn parse_content_length(head: &str) -> Result<usize, HttpError> {
    for line in head.split("\r\n").skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                return value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| HttpError::new(400, "Content-Length không hợp lệ"));
            }
        }
    }
    Ok(0)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn route(req: &Request, state: &AppState) -> (u16, &'static str, String, Option<String>) {
    const JSON: &str = "application/json; charset=utf-8";
    let path = req.path.as_str();
    // Các tuyến cần đăng nhập (để lưu lịch sử chat riêng và tính credits theo tài khoản).
    let protected = matches!(path, "/api/ask" | "/api/teach" | "/api/learn" | "/api/feedback" | "/api/viet")
        || path.starts_with("/api/chats");
    if protected && auth_user(req, state).is_none() {
        let body = json_obj(&[
            ("ok", "false".to_string()),
            ("auth_required", "true".to_string()),
            ("error", json_str("Vui lòng đăng nhập hoặc tạo tài khoản để trò chuyện.")),
        ]);
        return (401, JSON, body, None);
    }
    // Tuyến quản trị có phiên riêng, không phụ thuộc đăng nhập người dùng.
    if path.starts_with("/api/admin/") && path != "/api/admin/login" {
        let token = admin_token(req);
        let ok = token.as_deref().map(|t| lock_accounts(state).admin_session(t)).unwrap_or(false);
        if !ok {
            let body = json_obj(&[
                ("ok", "false".to_string()),
                ("admin_required", "true".to_string()),
                ("error", json_str("Vui lòng đăng nhập quản trị.")),
            ]);
            return (401, JSON, body, None);
        }
    }

    let result = match (req.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") | ("GET", "/admin") => Ok((("text/html; charset=utf-8", INDEX_HTML.to_string()), None)),
        ("GET", "/favicon.ico") => return (204, "image/x-icon", String::new(), None),
        ("GET", "/api/stats") => Ok(((JSON, handle_stats(state)), None)),
        ("GET", "/api/models") => Ok(((JSON, handle_models(state)), None)),
        ("GET", "/api/auth/me") => handle_auth_me(req, state).map(|j| ((JSON, j), None)),
        ("POST", "/api/auth/register") => handle_auth_register(state, &req.body).map(|(j, c)| ((JSON, j), c)),
        ("POST", "/api/auth/login") => handle_auth_login(state, &req.body).map(|(j, c)| ((JSON, j), c)),
        ("POST", "/api/auth/logout") => handle_auth_logout(req, state).map(|j| ((JSON, j), Some(logout_cookie()))),
        ("GET", "/api/admin/me") => Ok(((JSON, json_obj(&[("ok", "true".to_string()), ("admin", "true".to_string())])), None)),
        ("POST", "/api/admin/login") => handle_admin_login(state, &req.body).map(|(j, c)| ((JSON, j), c)),
        ("POST", "/api/admin/logout") => handle_admin_logout(req, state).map(|(j, c)| ((JSON, j), c)),
        ("GET", "/api/admin/accounts") => handle_admin_accounts(state).map(|j| ((JSON, j), None)),
        ("POST", "/api/admin/grant") => handle_admin_grant(state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/admin/impersonate") => handle_admin_impersonate(state, &req.body).map(|(j, c)| ((JSON, j), c)),
        ("GET", "/api/admin/chats") => handle_admin_chats(req, state, false).map(|j| ((JSON, j), None)),
        ("GET", "/api/admin/chat") => handle_admin_chats(req, state, true).map(|j| ((JSON, j), None)),
        ("GET", "/api/chats") => handle_chats_list(req, state).map(|j| ((JSON, j), None)),
        ("POST", "/api/chats") => handle_chats_create(req, state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/ask") => handle_ask(req, state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/teach") => handle_teach(state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/learn") => handle_learn(state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/feedback") => handle_feedback(state, &req.body).map(|j| ((JSON, j), None)),
        ("POST", "/api/viet") => handle_viet(state, &req.body).map(|j| ((JSON, j), None)),
        ("GET", p) if p.starts_with("/api/chats/") => {
            let id = &p["/api/chats/".len()..];
            if id.is_empty() || id.contains('/') {
                Err(HttpError::new(404, "Không tìm thấy cuộc trò chuyện"))
            } else {
                handle_chats_get(req, state, id).map(|j| ((JSON, j), None))
            }
        }
        ("DELETE", p) if p.starts_with("/api/chats/") => {
            let id = &p["/api/chats/".len()..];
            if id.is_empty() || id.contains('/') {
                Err(HttpError::new(404, "Không tìm thấy cuộc trò chuyện"))
            } else {
                handle_chats_delete(req, state, id).map(|j| ((JSON, j), None))
            }
        }
        (
            _,
            "/" | "/index.html"
                | "/admin"
                | "/api/stats"
                | "/api/models"
                | "/api/auth/me"
                | "/api/auth/register"
                | "/api/auth/login"
                | "/api/auth/logout"
                | "/api/ask"
                | "/api/teach"
                | "/api/learn"
                | "/api/feedback"
                | "/api/viet"
                | "/api/chats",
        ) => Err(HttpError::new(405, "Phương thức không được hỗ trợ")),
        _ => Err(HttpError::new(404, "Không tìm thấy đường dẫn")),
    };

    match result {
        Ok(((content_type, body), cookie)) => (200, content_type, body, cookie),
        Err(err) => error_response(err),
    }
}

fn error_response(err: HttpError) -> (u16, &'static str, String, Option<String>) {
    let body = json_obj(&[
        ("ok", "false".to_string()),
        ("error", json_str(&err.message)),
    ]);
    (err.status, "application/json; charset=utf-8", body, None)
}

fn user_json(u: &User) -> String {
    json_obj(&[
        ("username", json_str(&u.username)),
        ("day", json_str(&u.day)),
        ("credits_total", accounts::DAILY_CREDITS.to_string()),
        ("credits_used", u.used.to_string()),
        ("credits_bonus", u.bonus.to_string()),
        ("credits_allowance", u.allowance().to_string()),
        ("credits_remaining", u.remaining().to_string()),
    ])
}

fn session_cookie(token: &str) -> String {
    format!("{}={}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000", accounts::SESSION_COOKIE, token)
}

fn logout_cookie() -> String {
    format!("{}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0", accounts::SESSION_COOKIE)
}

fn handle_auth_me(req: &Request, state: &AppState) -> Result<String, HttpError> {
    match auth_user(req, state) {
        Some(u) => Ok(json_obj(&[("ok", "true".to_string()), ("user", user_json(&u))])),
        None => Err(HttpError::new(401, "Chưa đăng nhập.")),
    }
}

fn handle_auth_register(state: &AppState, body: &[u8]) -> Result<(String, Option<String>), HttpError> {
    let fields = parse_fields(body)?;
    let username = field(&fields, "username").unwrap_or("").trim();
    let password = field(&fields, "password").unwrap_or("");
    let (user, token) = {
        let mut acc = lock_accounts(state);
        let user = acc.register(username, password).map_err(|e| HttpError::new(400, e))?;
        let (_, token) = acc.login(username, password).map_err(|e| HttpError::new(400, e))?;
        (user, token)
    };
    Ok((
        json_obj(&[("ok", "true".to_string()), ("user", user_json(&user))]),
        Some(session_cookie(&token)),
    ))
}

fn handle_auth_login(state: &AppState, body: &[u8]) -> Result<(String, Option<String>), HttpError> {
    let fields = parse_fields(body)?;
    let username = field(&fields, "username").unwrap_or("").trim();
    let password = field(&fields, "password").unwrap_or("");
    let (user, token) = lock_accounts(state)
        .login(username, password)
        .map_err(|e| HttpError::new(401, e))?;
    Ok((
        json_obj(&[("ok", "true".to_string()), ("user", user_json(&user))]),
        Some(session_cookie(&token)),
    ))
}

fn handle_auth_logout(req: &Request, state: &AppState) -> Result<String, HttpError> {
    if let Some(token) = session_token(req) {
        lock_accounts(state).logout(&token);
    }
    Ok(json_obj(&[("ok", "true".to_string())]))
}

fn admin_cookie(token: &str) -> String {
    format!("{}={}; HttpOnly; SameSite=Lax; Path=/; Max-Age=43200", accounts::ADMIN_COOKIE, token)
}

fn admin_logout_cookie() -> String {
    format!("{}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0", accounts::ADMIN_COOKIE)
}

fn handle_admin_login(state: &AppState, body: &[u8]) -> Result<(String, Option<String>), HttpError> {
    let fields = parse_fields(body)?;
    let password = field(&fields, "password").unwrap_or("");
    let token = lock_accounts(state).admin_login(password).map_err(|e| HttpError::new(401, e))?;
    Ok((json_obj(&[("ok", "true".to_string())]), Some(admin_cookie(&token))))
}

fn handle_admin_logout(req: &Request, state: &AppState) -> Result<(String, Option<String>), HttpError> {
    if let Some(token) = admin_token(req) {
        lock_accounts(state).admin_logout(&token);
    }
    Ok((json_obj(&[("ok", "true".to_string())]), Some(admin_logout_cookie())))
}

fn handle_admin_accounts(state: &AppState) -> Result<String, HttpError> {
    let mut acc = lock_accounts(state);
    let users = acc.all_users();
    let items: Vec<String> = users.iter().map(|u| {
        let obj = user_json(u);
        // Chèn thêm created và số cuộc trò chuyện vào đối tượng JSON.
        let chats = acc.list_chats(&u.key).len();
        format!("{},\"created\":\"{}\",\"chats\":{}}}", &obj[..obj.len() - 1], u.created, chats)
    }).collect();
    Ok(json_obj(&[("ok", "true".to_string()), ("accounts", format!("[{}]", items.join(",")))]))
}

fn handle_admin_grant(state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let v = crate::json::Json::parse(std::str::from_utf8(body).map_err(|_| HttpError::new(400, "UTF-8 không hợp lệ"))?)
        .map_err(|e| HttpError::new(400, e))?;
    let username = v.get("username").and_then(|x| x.as_str()).unwrap_or("").trim().to_ascii_lowercase();
    let mut acc = lock_accounts(state);
    let action = v.get("action").and_then(|x| x.as_str()).unwrap_or("grant");
    let u = match action {
        "reset" => acc.reset_today(&username).map_err(|e| HttpError::new(400, e))?,
        "grant" | "" => {
            let credits = v.get("credits").map(|x| x.stringify()).and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| HttpError::new(400, "Nhập số credit cần tặng (1–1.000.000)."))?;
            acc.grant_credits(&username, credits).map_err(|e| HttpError::new(400, e))?
        }
        _ => return Err(HttpError::new(400, "Hành động không hợp lệ.")),
    };
    Ok(json_obj(&[("ok", "true".to_string()), ("user", user_json(&u))]))
}

fn handle_admin_impersonate(state: &AppState, body: &[u8]) -> Result<(String, Option<String>), HttpError> {
    let fields = parse_fields(body)?;
    let username = field(&fields, "username").unwrap_or("").trim().to_ascii_lowercase();
    let mut acc = lock_accounts(state);
    let token = acc.impersonate(&username).map_err(|e| HttpError::new(404, e))?;
    let user = acc.get_user(&username).ok_or_else(|| HttpError::new(404, "Không tìm thấy tài khoản."))?;
    Ok((json_obj(&[("ok", "true".to_string()), ("user", user_json(&user))]), Some(session_cookie(&token))))
}

fn handle_admin_chats(req: &Request, state: &AppState, single: bool) -> Result<String, HttpError> {
    let username = query_param(req, "username").unwrap_or_default().to_ascii_lowercase();
    if username.is_empty() {
        return Err(HttpError::new(400, "Thiếu tham số username."));
    }
    let mut acc = lock_accounts(state);
    if acc.get_user(&username).is_none() {
        return Err(HttpError::new(404, "Không tìm thấy tài khoản."));
    }
    if single {
        let id = query_param(req, "id").unwrap_or_default();
        let chat = acc.load_chat(&username, &id).ok_or_else(|| HttpError::new(404, "Không tìm thấy cuộc trò chuyện"))?;
        let msgs: Vec<String> = chat.messages.iter().map(|m| json_obj(&[
            ("role", json_str(&m.role)), ("text", json_str(&m.text)), ("kind", json_str(&m.kind)),
            ("model", json_str(&m.model)), ("reasoning", json_str(&m.reasoning)),
            ("images", m.images.to_string()), ("credits", m.credits.to_string()), ("ts", m.ts.to_string()),
        ])).collect();
        return Ok(json_obj(&[
            ("ok", "true".to_string()), ("chat", meta_json(&chat.meta)),
            ("messages", format!("[{}]", msgs.join(","))),
        ]));
    }
    let list = acc.list_chats(&username);
    let items: Vec<String> = list.iter().map(meta_json).collect();
    Ok(json_obj(&[("ok", "true".to_string()), ("chats", format!("[{}]", items.join(",")))]))
}

fn meta_json(m: &accounts::ChatMeta) -> String {
    json_obj(&[
        ("id", json_str(&m.id)),
        ("title", json_str(&m.title)),
        ("created", m.created.to_string()),
        ("updated", m.updated.to_string()),
    ])
}

fn handle_chats_list(req: &Request, state: &AppState) -> Result<String, HttpError> {
    let user = auth_user(req, state).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
    let list = lock_accounts(state).list_chats(&user.key);
    let items: Vec<String> = list.iter().map(meta_json).collect();
    Ok(json_obj(&[("ok", "true".to_string()), ("chats", format!("[{}]", items.join(",")))]))
}

fn handle_chats_create(req: &Request, state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let user = auth_user(req, state).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
    let v = crate::json::Json::parse(std::str::from_utf8(body).map_err(|_| HttpError::new(400, "UTF-8 không hợp lệ"))?)
        .map_err(|e| HttpError::new(400, e))?;
    let title = v.get("title").and_then(|x| x.as_str()).unwrap_or("Cuộc trò chuyện mới");
    let chat = lock_accounts(state).create_chat(&user.key, title);
    Ok(json_obj(&[("ok", "true".to_string()), ("chat", meta_json(&chat.meta))]))
}

fn handle_chats_get(req: &Request, state: &AppState, id: &str) -> Result<String, HttpError> {
    let user = auth_user(req, state).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
    let acc = lock_accounts(state);
    let chat = acc.load_chat(&user.key, id).ok_or_else(|| HttpError::new(404, "Không tìm thấy cuộc trò chuyện"))?;
    let msgs: Vec<String> = chat.messages.iter().map(|m| json_obj(&[
        ("role", json_str(&m.role)),
        ("text", json_str(&m.text)),
        ("kind", json_str(&m.kind)),
        ("model", json_str(&m.model)),
        ("reasoning", json_str(&m.reasoning)),
        ("images", m.images.to_string()),
        ("credits", m.credits.to_string()),
        ("ts", m.ts.to_string()),
    ])).collect();
    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("chat", meta_json(&chat.meta)),
        ("messages", format!("[{}]", msgs.join(","))),
    ]))
}

fn handle_chats_delete(req: &Request, state: &AppState, id: &str) -> Result<String, HttpError> {
    let user = auth_user(req, state).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
    let deleted = lock_accounts(state).delete_chat(&user.key, id);
    if !deleted {
        return Err(HttpError::new(404, "Không tìm thấy cuộc trò chuyện"));
    }
    Ok(json_obj(&[("ok", "true".to_string())]))
}

fn lock_engine(state: &AppState) -> std::sync::MutexGuard<'_, Engine> {
    state.engine.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn handle_stats(state: &AppState) -> String {
    let engine = lock_engine(state);
    json_obj(&[
        ("ok", "true".to_string()),
        ("version", json_str(crate::VERSION)),
        ("entries", engine.entries.len().to_string()),
        ("curated", engine.curated_count().to_string()),
        ("world", engine.world_count().to_string()),
        ("questions", engine.question_count().to_string()),
        ("vocab", engine.vocab_len().to_string()),
        ("lexicon", engine.lexicon_total().to_string()),
        ("lexicon_vi", engine.lexicon.count(crate::lang::Lang::Vi).to_string()),
        ("lexicon_en", engine.lexicon.count(crate::lang::Lang::En).to_string()),
        ("lexicon_zh", engine.lexicon.count(crate::lang::Lang::Zh).to_string()),
        ("learned", engine.learned_count().to_string()),
        ("context_capacity", engine.context.capacity().to_string()),
        ("context_used", engine.context.tokens_used().to_string()),
        ("context_turns", engine.context.len().to_string()),
        ("load_ms", format!("{:.1}", state.load_ms)),
        ("model", json_str(engine.model.id())),
    ])
}

fn parse_fields(body: &[u8]) -> Result<Vec<(String, String)>, HttpError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| HttpError::new(400, "Nội dung phải là UTF-8 hợp lệ"))?;
    if text.trim().is_empty() {
        return Err(HttpError::new(400, "Thiếu nội dung JSON"));
    }
    parse_json_object(text).map_err(|e| HttpError::new(400, e))
}

fn field<'a>(fields: &'a [(String, String)], name: &str) -> Option<&'a str> {
    fields.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// Danh sách model cho ô chọn model trên giao diện. `active` là model engine đang dùng.
fn handle_models(state: &AppState) -> String {
    let engine = lock_engine(state);
    let mut models = format!(
        "[{},{}",
        json_obj(&[
            ("id", json_str("bamboo-1")),
            ("name", json_str("BAMBOO-1")),
            ("tag", json_str("Miễn phí")),
            ("desc", json_str("Model miễn phí của BAMBOO, được huấn luyện từ AI. Trả lời nhanh, phù hợp câu hỏi thường ngày.")),
            ("recommended", "false".to_string()),
            ("reasoning_supported", "true".to_string()),
        ]),
        json_obj(&[
            ("id", json_str("bamboo-2")),
            ("name", json_str("BAMBOO-2")),
            ("tag", json_str("Test · Khuyến nghị")),
            ("desc", json_str("Model test thông minh hơn và trả lời tự nhiên hơn. BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn; cả hai model đều được huấn luyện từ AI. Chúng tôi khuyên dùng model này.")),
            ("recommended", "true".to_string()),
            ("reasoning_supported", "true".to_string()),
        ])
    );
    // BAMBOO-Local: chỉ xuất hiện khi máy chủ được cấu hình model cục bộ (BAMBOO_LOCAL_MODEL).
    if crate::local::enabled() {
        models.push(',');
        models.push_str(&json_obj(&[
            ("id", json_str(crate::local::LOCAL_MODEL_ID)),
            ("name", json_str(crate::local::LOCAL_MODEL_NAME)),
            ("tag", json_str("Chạy trên máy")),
            ("desc", json_str("Model nhỏ tự train chạy ngay trong BAMBOO trên máy bạn — không cần mạng, không gọi dịch vụ ngoài. Chất lượng phụ thuộc model đã nạp.")),
            ("recommended", "false".to_string()),
            ("reasoning_supported", "false".to_string()),
        ]));
    }
    models.push(']');
    json_obj(&[
        ("ok", "true".to_string()),
        ("default", json_str("bamboo-1")),
        ("active", json_str(engine.model.id())),
        // Mặc định của máy chủ cho chế độ trả lời: false = model trả lời trực tiếp (kho dự phòng).
        ("kb_first", if engine.kb_first { "true" } else { "false" }.to_string()),
        ("daily_credits", accounts::DAILY_CREDITS.to_string()),
        ("models", models),
    ])
}

/// Phân tích & kiểm tra trường `images` của /api/ask: mảng tối đa 3 ảnh, mỗi ảnh
/// `{"mime": "image/png|jpeg|webp|gif", "data": "<Base64>"}` hoặc chuỗi data URL
/// `"data:image/png;base64,..."` (chấp nhận cả data URL đầy đủ trong `data`). Trả lỗi 400 rõ ràng
/// khi ảnh sai định dạng / quá lớn / không phải Base64 hợp lệ.
fn parse_images(v: &crate::json::Json) -> Result<Vec<crate::llm::Image>, HttpError> {
    let Some(arr) = v.get("images") else { return Ok(Vec::new()) };
    if arr.is_null() {
        return Ok(Vec::new());
    }
    let items = arr.as_array().ok_or_else(|| HttpError::new(400, "Trường 'images' phải là một mảng"))?;
    if items.len() > MAX_IMAGES {
        return Err(HttpError::new(400, format!("Gửi tối đa {} ảnh mỗi câu hỏi", MAX_IMAGES)));
    }
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let no = i + 1;
        // Mỗi ảnh có thể là object {"mime","data"} hoặc chuỗi data URL "data:image/png;base64,...".
        let (mut mime, mut data) = if let Some(s) = item.as_str() {
            (String::new(), s.trim().to_string())
        } else {
            (
                item.get("mime").and_then(|m| m.as_str()).unwrap_or("").trim().to_ascii_lowercase(),
                item.get("data").and_then(|d| d.as_str()).unwrap_or("").trim().to_string(),
            )
        };
        // Chấp nhận data URL đầy đủ "data:image/png;base64,...." — tách lấy mime và phần Base64.
        if let Some(rest) = data.strip_prefix("data:") {
            let (meta, payload) = rest
                .split_once(',')
                .ok_or_else(|| HttpError::new(400, format!("Ảnh thứ {} có data URL không hợp lệ", no)))?;
            let meta_low = meta.to_ascii_lowercase();
            if !meta_low.ends_with(";base64") {
                return Err(HttpError::new(400, format!("Ảnh thứ {} phải được mã hoá Base64", no)));
            }
            if mime.is_empty() {
                mime = meta_low.trim_end_matches(";base64").to_string();
            }
            data = payload.trim().to_string();
        }
        if mime == "image/jpg" {
            mime = "image/jpeg".to_string();
        }
        if !IMAGE_MIMES.contains(&mime.as_str()) {
            return Err(HttpError::new(400, format!("Ảnh thứ {}: chỉ hỗ trợ PNG, JPEG, WEBP hoặc GIF", no)));
        }
        if data.is_empty() {
            return Err(HttpError::new(400, format!("Ảnh thứ {} không có dữ liệu", no)));
        }
        // Ước lượng nhanh trước khi giải mã để chặn chuỗi khổng lồ.
        if data.len() > MAX_IMAGE_BYTES / 3 * 4 + 16 {
            return Err(HttpError::new(400, format!("Ảnh thứ {} quá lớn (tối đa {} MB)", no, MAX_IMAGE_BYTES / 1024 / 1024)));
        }
        let decoded = crate::b64::decode(&data).map_err(|e| HttpError::new(400, format!("Ảnh thứ {}: {}", no, e)))?;
        if decoded.is_empty() {
            return Err(HttpError::new(400, format!("Ảnh thứ {} không có dữ liệu", no)));
        }
        if decoded.len() > MAX_IMAGE_BYTES {
            return Err(HttpError::new(400, format!("Ảnh thứ {} quá lớn (tối đa {} MB)", no, MAX_IMAGE_BYTES / 1024 / 1024)));
        }
        // Lưu lại chuỗi Base64 đã chuẩn hoá (bỏ khoảng trắng) để gửi đi gọn và đúng.
        out.push(crate::llm::Image { mime, data: crate::b64::encode(&decoded) });
    }
    Ok(out)
}

fn handle_ask(req: &Request, state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let user = auth_user(req, state).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
    let text = std::str::from_utf8(body).map_err(|_| HttpError::new(400, "Nội dung phải là UTF-8 hợp lệ"))?;
    if text.trim().is_empty() {
        return Err(HttpError::new(400, "Thiếu nội dung JSON"));
    }
    let v = crate::json::Json::parse(text).map_err(|e| HttpError::new(400, e))?;
    if !matches!(v, crate::json::Json::Obj(_)) {
        return Err(HttpError::new(400, "Nội dung phải là một đối tượng JSON"));
    }
    let question = v.get("text").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
    let images = parse_images(&v)?;
    if question.is_empty() && images.is_empty() {
        return Err(HttpError::new(400, "Câu hỏi không được để trống"));
    }
    if question.chars().count() > MAX_QUESTION_CHARS {
        return Err(HttpError::new(400, format!("Câu hỏi dài quá {} ký tự", MAX_QUESTION_CHARS)));
    }
    // Ô chọn model trên giao diện gửi kèm "model": "bamboo-1" | "bamboo-2" | "local" (BAMBOO-Local).
    enum ReqModel {
        Cloud(crate::llm::Profile),
        Local,
    }
    let requested = match v.get("model").and_then(|m| m.as_str()).map(|m| m.trim()).filter(|m| !m.is_empty()) {
        None => None,
        Some(raw) if raw == crate::local::LOCAL_MODEL_ID => {
            if !crate::local::enabled() {
                return Err(HttpError::new(400, "BAMBOO-Local chưa được bật trên máy chủ này (đặt BAMBOO_LOCAL_MODEL=<model.bin>)."));
            }
            Some(ReqModel::Local)
        }
        Some(raw) => Some(ReqModel::Cloud(
            crate::llm::Profile::from_id(raw)
                .ok_or_else(|| HttpError::new(400, "Model không hợp lệ. Chọn 'bamboo-1', 'bamboo-2' hoặc 'local'."))?,
        )),
    };
    let is_local = matches!(requested, Some(ReqModel::Local));
    if is_local && !images.is_empty() {
        return Err(HttpError::new(400, "BAMBOO-Local chưa xem được ảnh — hãy chọn BAMBOO-1 hoặc BAMBOO-2 khi gửi kèm ảnh."));
    }
    // "kb": true = ưu tiên kho tri thức nội bộ; false = model trả lời trực tiếp (kho dự phòng).
    let kb = match v.get("kb") {
        None | Some(crate::json::Json::Null) => None,
        Some(x) => Some(x.as_bool().ok_or_else(|| HttpError::new(400, "Trường 'kb' phải là true hoặc false."))?),
    };
    // "reasoning": minimal | low | medium | high | very-high | max | ultra.
    let reasoning = match v.get("reasoning").and_then(|x| x.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        None => None,
        Some(raw) => Some(Reasoning::from_id(raw).ok_or_else(|| HttpError::new(400,
            "Mức suy luận chỉ nhận: minimal, low, medium, high, very-high, max, ultra."))?),
    };
    // "turbo": bật tia sét ⚡ (nhanh ~1,5× + suy nghĩ cực sâu, 1 credit / token phản hồi).
    let turbo = match v.get("turbo") {
        None | Some(crate::json::Json::Null) => false,
        Some(x) => x.as_bool().ok_or_else(|| HttpError::new(400, "Trường 'turbo' phải là true hoặc false."))?,
    };
    // BAMBOO-Local chạy cục bộ nên "tia sét" không áp dụng (không trừ credit).
    let turbo = turbo && !is_local;
    let chat_id = v.get("chat_id").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();

    // Chữ thường không tốn credit; chỉ ảnh (2× token phản hồi) hoặc tia sét (1× token phản hồi) mới trừ.
    if (!images.is_empty() || turbo) && !lock_accounts(state).has_credits(&user.key) {
        return Err(HttpError::new(402, format!(
            "Đã dùng hết {} credits miễn phí hôm nay. Hạn mức đặt lại vào ngày mai (00:00 giờ địa phương).",
            accounts::DAILY_CREDITS
        )));
    }
    // Nạp lại đúng lịch sử của cuộc trò chuyện đang mở vào bộ nhớ ngữ cảnh (không lẫn acc khác).
    let prior_turns = if chat_id.is_empty() {
        Vec::new()
    } else {
        lock_accounts(state).recent_turns(&user.key, &chat_id, 20)
    };

    let mut engine = lock_engine(state);
    engine.set_context_from(&prior_turns);
    if let Some(ReqModel::Cloud(p)) = requested {
        engine.model = p;
    }
    if let Some(r) = reasoning {
        engine.reasoning = r;
    }
    let model_id: String = if is_local { crate::local::LOCAL_MODEL_ID.to_string() } else { engine.model.id().to_string() };
    // Các chế độ chỉ áp dụng cho riêng câu hỏi này rồi trả lại mặc định của máy chủ.
    let prev_kb = engine.kb_first;
    let prev_turbo = engine.turbo;
    if let Some(k) = kb {
        engine.kb_first = k;
    }
    engine.turbo = turbo;
    let start = Instant::now();
    // BAMBOO-Local: sinh câu trả lời bằng model cục bộ (bamboo-engine, KV cache) — không gọi dịch vụ ngoài.
    // Còn lại: engine tự định tuyến (kho tri thức / luật / model đám mây / model xem ảnh khi có ảnh).
    let answer = if is_local {
        match crate::local::generate(&question) {
            Ok(text) => crate::engine::Answer { text, kind: Kind::Llm, doc_id: None, score: 0.0, coverage: 0.0, detail: String::new() },
            Err(e) => {
                engine.kb_first = prev_kb;
                engine.turbo = prev_turbo;
                return Err(HttpError::new(502, e));
            }
        }
    } else {
        engine.ask_with_images(&question, &images)
    };
    engine.kb_first = prev_kb;
    engine.turbo = prev_turbo;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let context_turns = engine.context.len();
    let context_tokens = engine.context.tokens_used();
    let lang_code = if is_local { crate::lang::detect(&question).code().to_string() } else { engine.last_lang.code().to_string() };

    // (mã kind, nhãn hiển thị, chi tiết) gửi ra giao diện. Câu trả lời thay thế được hiển thị
    // như một câu trả lời bình thường của BAMBOO: không lộ nhãn, không lộ tên model, không lộ chi tiết.
    let (kind_code, label, detail): (&str, &str, &str) = match answer.kind {
        Kind::Rule => ("rule", answer.kind.label(), answer.detail.as_str()),
        Kind::Chat => ("chat", answer.kind.label(), answer.detail.as_str()),
        Kind::Code => ("code", answer.kind.label(), answer.detail.as_str()),
        Kind::Math => ("math", answer.kind.label(), answer.detail.as_str()),
        Kind::Knowledge => ("knowledge", answer.kind.label(), answer.detail.as_str()),
        Kind::Uncertain => ("uncertain", answer.kind.label(), answer.detail.as_str()),
        Kind::Unknown => ("unknown", answer.kind.label(), answer.detail.as_str()),
        Kind::Llm => ("gen", "trả lời", ""),
    };
    let source = answer
        .doc_id
        .as_deref()
        .and_then(|id| engine.source_of(id))
        .map(json_str)
        .unwrap_or_else(|| "null".to_string());
    // Ảnh: 2 credit / token phản hồi · Tia sét ⚡: 1 credit / token phản hồi.
    let image_credits = if images.is_empty() { 0 } else { accounts::image_credits(&answer.text) };
    let turbo_credits = if turbo { accounts::response_tokens(&answer.text) } else { 0 };
    let credits = image_credits.saturating_add(turbo_credits);
    drop(engine);

    let mut acc = lock_accounts(state);
    let (used, remaining) = if credits > 0 {
        acc.charge(&user.key, credits).map_err(|e| HttpError::new(401, e))?
    } else {
        let u = acc.get_user(&user.key).ok_or_else(|| HttpError::new(401, "Chưa đăng nhập."))?;
        (u.used, u.remaining())
    };
    let ts = accounts::now_secs();
    let chat = acc.append_chat(&user.key, &chat_id, &question, &[
        accounts::ChatMsg {
            role: "user".into(), text: question.clone(), kind: "".into(), model: model_id.clone(),
            reasoning: "".into(), images: images.len(), credits: 0, turbo, ts,
        },
        accounts::ChatMsg {
            role: "bot".into(), text: answer.text.clone(), kind: kind_code.into(), model: model_id.clone(),
            reasoning: reasoning.map(|r| r.id()).unwrap_or("").into(), images: images.len(), credits, turbo, ts,
        },
    ]).ok_or_else(|| HttpError::new(500, "Không lưu được lịch sử trò chuyện"))?;

    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("text", json_str(&answer.text)),
        ("lang", json_str(&lang_code)),
        ("kind", json_str(kind_code)),
        ("label", json_str(label)),
        ("doc_id", answer.doc_id.as_deref().map(json_str).unwrap_or_else(|| "null".to_string())),
        ("source", source),
        ("score", format!("{:.3}", answer.score)),
        ("coverage", format!("{:.3}", answer.coverage)),
        ("detail", json_str(detail)),
        ("ms", format!("{:.3}", ms)),
        ("chat_id", json_str(&chat.meta.id)),
        ("credits", credits.to_string()),
        ("image_credits", image_credits.to_string()),
        ("turbo_credits", turbo_credits.to_string()),
        ("turbo", if turbo { "true" } else { "false" }.to_string()),
        ("credits_used", used.to_string()),
        ("credits_remaining", remaining.to_string()),
        ("context_turns", context_turns.to_string()),
        ("context_tokens", context_tokens.to_string()),
    ]))
}

fn handle_teach(state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let fields = parse_fields(body)?;
    let question = field(&fields, "question").unwrap_or("").trim();
    let answer = field(&fields, "answer").unwrap_or("").trim();
    if question.is_empty() || answer.is_empty() {
        return Err(HttpError::new(400, "Cần nhập cả câu hỏi và câu trả lời"));
    }
    if question.chars().count() > MAX_QUESTION_CHARS {
        return Err(HttpError::new(400, format!("Câu hỏi dài quá {} ký tự", MAX_QUESTION_CHARS)));
    }
    if answer.chars().count() > MAX_ANSWER_CHARS {
        return Err(HttpError::new(400, format!("Câu trả lời dài quá {} ký tự", MAX_ANSWER_CHARS)));
    }

    let mut engine = lock_engine(state);
    let (id, saved) = engine.teach(question, answer).map_err(|e| HttpError::new(400, e))?;
    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("id", json_str(&id)),
        ("saved", saved.to_string()),
        ("entries", engine.entries.len().to_string()),
        ("learned", engine.learned_count().to_string()),
    ]))
}

fn handle_learn(state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let fields = parse_fields(body)?;
    let query = field(&fields, "query").or_else(|| field(&fields, "url")).unwrap_or("").trim();
    if query.is_empty() {
        return Err(HttpError::new(400, "Cần nhập URL hoặc chủ đề cần học"));
    }
    if query.chars().count() > 300 {
        return Err(HttpError::new(400, "Nội dung dài quá 300 ký tự"));
    }
    let pages = field(&fields, "pages")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 5);

    // Tải và tóm tắt ngoài khoá engine để câu hỏi khác không phải chờ mạng.
    let gathered = autolearn::gather(query, pages);
    let mut engine = lock_engine(state);
    let report = autolearn::apply_gathered(&mut engine, gathered);

    let accepted: Vec<String> = report
        .accepted
        .iter()
        .map(|it| {
            json_obj(&[
                ("id", json_str(&it.id)),
                ("question", json_str(&it.question)),
                ("answer", json_str(&it.answer)),
                ("source", json_str(&it.source)),
            ])
        })
        .collect();
    let rejected: Vec<String> = report
        .rejected
        .iter()
        .map(|it| {
            json_obj(&[
                ("question", json_str(&it.question)),
                ("source", json_str(&it.source)),
                ("reason", json_str(&it.reason)),
            ])
        })
        .collect();
    let errors: Vec<String> = report.errors.iter().map(|e| json_str(e)).collect();
    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("pages", report.pages.to_string()),
        ("accepted", format!("[{}]", accepted.join(","))),
        ("rejected", format!("[{}]", rejected.join(","))),
        ("errors", format!("[{}]", errors.join(","))),
        ("entries", engine.entries.len().to_string()),
        ("learned", engine.learned_count().to_string()),
    ]))
}

fn handle_feedback(state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let fields = parse_fields(body)?;
    let id = field(&fields, "id").unwrap_or("").trim();
    if id.is_empty() {
        return Err(HttpError::new(400, "Thiếu id mục tri thức"));
    }
    let correct = match field(&fields, "verdict").unwrap_or("").trim().to_lowercase().as_str() {
        "dung" | "đúng" | "true" | "up" => true,
        "sai" | "false" | "down" => false,
        _ => return Err(HttpError::new(400, "verdict phải là \"dung\" hoặc \"sai\"")),
    };
    let mut engine = lock_engine(state);
    let score = engine.vote(id, correct).map_err(|e| HttpError::new(404, e))?;
    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("id", json_str(id)),
        ("score", score.to_string()),
        ("hidden", (score < 0).to_string()),
    ]))
}

fn handle_viet(state: &AppState, body: &[u8]) -> Result<String, HttpError> {
    let fields = parse_fields(body)?;
    let seed = field(&fields, "seed").unwrap_or("").trim();
    if seed.chars().count() > 300 {
        return Err(HttpError::new(400, "Cụm từ mồi dài quá 300 ký tự"));
    }
    let mut engine = lock_engine(state);
    let text = engine.continue_text(seed);
    Ok(json_obj(&[
        ("ok", "true".to_string()),
        ("text", json_str(&text)),
    ]))
}

fn send_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    cookie: Option<&str>,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Error",
    };
    let cookie_line = cookie.map(|c| format!("Set-Cookie: {}\r\n", c)).unwrap_or_default();
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len(),
        cookie_line
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_obj(pairs: &[(&str, String)]) -> String {
    let parts: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("{}:{}", json_str(k), v))
        .collect();
    format!("{{{}}}", parts.join(","))
}

/// Bộ phân tích JSON tối giản: chỉ nhận object phẳng với giá trị chuỗi.
fn parse_json_object(input: &str) -> Result<Vec<(String, String)>, String> {
    let mut parser = JsonParser {
        chars: input.chars().collect(),
        pos: 0,
    };
    parser.skip_ws();
    parser.expect('{')?;
    let mut fields = Vec::new();
    parser.skip_ws();
    if parser.peek() == Some('}') {
        parser.pos += 1;
    } else {
        loop {
            parser.skip_ws();
            let key = parser.parse_string()?;
            parser.skip_ws();
            parser.expect(':')?;
            parser.skip_ws();
            let value = parser.parse_value_as_string()?;
            fields.push((key, value));
            parser.skip_ws();
            match parser.next() {
                Some(',') => continue,
                Some('}') => break,
                _ => return Err("JSON không hợp lệ: thiếu dấu phẩy hoặc ngoặc đóng".to_string()),
            }
        }
    }
    parser.skip_ws();
    if parser.pos != parser.chars.len() {
        return Err("JSON không hợp lệ: còn ký tự thừa".to_string());
    }
    Ok(fields)
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
}

impl JsonParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let ch = self.peek();
        if ch.is_some() {
            self.pos += 1;
        }
        ch
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), String> {
        if self.next() == Some(expected) {
            Ok(())
        } else {
            Err(format!("JSON không hợp lệ: thiếu '{}'", expected))
        }
    }

    fn parse_value_as_string(&mut self) -> Result<String, String> {
        if self.peek() == Some('"') {
            self.parse_string()
        } else {
            Err("JSON không hợp lệ: giá trị phải là chuỗi".to_string())
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            let ch = self
                .next()
                .ok_or_else(|| "JSON không hợp lệ: chuỗi chưa đóng".to_string())?;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = self
                        .next()
                        .ok_or_else(|| "JSON không hợp lệ: dấu thoát bị cụt".to_string())?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => out.push(self.parse_unicode_escape()?),
                        _ => return Err("JSON không hợp lệ: dấu thoát lạ".to_string()),
                    }
                }
                c if (c as u32) < 0x20 => {
                    return Err("JSON không hợp lệ: ký tự điều khiển chưa thoát".to_string())
                }
                c => out.push(c),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..4 {
            let ch = self
                .next()
                .ok_or_else(|| "JSON không hợp lệ: mã \\u bị cụt".to_string())?;
            let digit = ch
                .to_digit(16)
                .ok_or_else(|| "JSON không hợp lệ: mã \\u sai định dạng".to_string())?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, String> {
        let high = self.parse_hex4()?;
        let code = if (0xD800..=0xDBFF).contains(&high) {
            if self.next() != Some('\\') || self.next() != Some('u') {
                return Err("JSON không hợp lệ: thiếu cặp surrogate".to_string());
            }
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err("JSON không hợp lệ: surrogate thấp sai".to_string());
            }
            0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
        } else {
            high
        };
        char::from_u32(code).ok_or_else(|| "JSON không hợp lệ: mã ký tự không hợp lệ".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_store(name: &str) -> (Store, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("bamboo_webacc_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (Store::with_dir(dir.clone()), dir)
    }

    fn test_req(body: &[u8], token: Option<&str>) -> Request {
        Request {
            method: "POST".into(),
            path: "/api/ask".into(),
            query: String::new(),
            body: body.to_vec(),
            cookie: token.map(|t| format!("{}={}", accounts::SESSION_COOKIE, t)).unwrap_or_default(),
        }
    }

    #[test]
    fn json_co_ban_va_dau_tieng_viet() {
        let fields = parse_json_object(r#"{"text":"Thủ đô của Việt Nam là gì?"}"#).unwrap();
        assert_eq!(field(&fields, "text"), Some("Thủ đô của Việt Nam là gì?"));
    }

    #[test]
    fn json_giai_ma_dau_thoat_va_unicode() {
        let fields =
            parse_json_object(r#"{"a":"dòng 1\n\"trích\" \\ \u0041 \u1ee7"}"#).unwrap();
        assert_eq!(field(&fields, "a"), Some("dòng 1\n\"trích\" \\ A ủ"));
    }

    #[test]
    fn json_tu_choi_gia_tri_khong_phai_chuoi_va_json_hong() {
        assert!(parse_json_object(r#"{"text":123}"#).is_err());
        assert!(parse_json_object(r#"{"text":"abc"#).is_err());
        assert!(parse_json_object(r#"{"text":"abc"} thừa"#).is_err());
        assert!(parse_json_object("[]").is_err());
    }

    #[test]
    fn json_escape_bo_ky_tu_dieu_khien() {
        assert_eq!(json_str("a\"b\nc\u{0001}"), "\"a\\\"b\\nc\\u0001\"");
    }

    #[test]
    fn giao_dien_nhung_san_co_ma_html() {
        assert!(INDEX_HTML.contains("<!DOCTYPE html>"));
        assert!(INDEX_HTML.contains("BAMBOO-1"));
        assert!(INDEX_HTML.contains("/api/ask"));
        assert!(INDEX_HTML.contains("renderRichText"));
        assert!(INDEX_HTML.contains(".kind-code"));
        assert!(INDEX_HTML.contains(".kind-chat"));
        assert!(INDEX_HTML.contains("/api/learn") && INDEX_HTML.contains("/api/feedback"));
        assert!(INDEX_HTML.contains("learnModal") && INDEX_HTML.contains("buildFeedback"));
        // Nút + bảng chọn model trong khung chat + lời giới thiệu 2 model (đều huấn luyện từ AI,
        // BAMBOO-2 là fork thông minh hơn).
        assert!(INDEX_HTML.contains("modelBtn") && INDEX_HTML.contains("modelMenu") && INDEX_HTML.contains("/api/models"));
        assert!(INDEX_HTML.contains("bamboo-2") && INDEX_HTML.contains("khuyên dùng"));
        assert!(INDEX_HTML.contains("fork của BAMBOO-1") && INDEX_HTML.contains("huấn luyện từ AI"));
        assert!(!INDEX_HTML.contains("modelSelect"), "ô chọn cũ trong thanh bên phải được thay bằng bảng chọn trong khung chat");
        // Đính kèm ảnh trong khung chat: nút kẹp giấy + ô chọn tệp + dải xem trước, gửi ảnh qua /api/ask.
        assert!(INDEX_HTML.contains("attachBtn") && INDEX_HTML.contains("fileInput") && INDEX_HTML.contains("attachStrip"));
        assert!(INDEX_HTML.contains("payload.images") && INDEX_HTML.contains("Đang xem ảnh"));
        // Ảnh gửi đi được giữ nét tới 1600px (chất lượng 0.90) để model đọc rõ chữ nhỏ/số liệu;
        // lời giới thiệu BAMBOO-1 nói rõ gửi kèm ảnh để BAMBOO xem và đọc chi tiết.
        assert!(INDEX_HTML.contains("shrinkImage(img, 1600, 0.90)"));
        assert!(INDEX_HTML.contains("Gửi kèm ảnh"));
        // Nút gạt "Ưu tiên kho tri thức nội bộ": mặc định tắt (model trả lời trực tiếp), gửi kèm "kb".
        assert!(INDEX_HTML.contains("kbToggle") && INDEX_HTML.contains("Ưu tiên kho tri thức nội bộ"));
        assert!(INDEX_HTML.contains("kb: kbFirst") && INDEX_HTML.contains("applyKbMode"));
        // Tài khoản/login, lịch sử chat thay đề xuất bên trái, reasoning slider, admin panel.
        assert!(INDEX_HTML.contains("authModal") && INDEX_HTML.contains("/api/auth/register"));
        assert!(INDEX_HTML.contains("chatHistory") && !INDEX_HTML.contains("sideSuggest"));
        assert!(INDEX_HTML.contains("reasoningRange") && INDEX_HTML.contains("reasoning: REASONING_NAMES[reasoningLevel]"));
        assert!(INDEX_HTML.contains("max=\"6\"") && INDEX_HTML.contains("'ultra'"), "phải đủ 7 mức reasoning Minimal → Ultra");
        assert!(INDEX_HTML.contains("reasoningTurbo") && INDEX_HTML.contains("reason-pop-in") && INDEX_HTML.contains("--reasoning-pct"));
        assert!(INDEX_HTML.contains("chat_id: activeChatId") && INDEX_HTML.contains("context_turns"));
        assert!(INDEX_HTML.contains("adminModal") && INDEX_HTML.contains("/api/admin/accounts") && INDEX_HTML.contains("/api/admin/grant"));
        assert!(!INDEX_HTML.contains("fireflystillbest"), "không nhúng mật khẩu quản trị vào HTML");
        // Giao diện không lộ bất kỳ thông tin nào về gateway / nhà cung cấp.
        let low = INDEX_HTML.to_lowercase();
        assert!(!low.contains("kilo") && !low.contains("gateway") && !low.contains("openrouter"), "giao diện còn lộ tên gateway/nhà cung cấp");
    }

    #[test]
    fn danh_sach_model_co_du_hai_model_va_khuyen_nghi_bamboo_2() {
        let engine = Engine::new(std::env::temp_dir().join(format!("bamboo_test_models_{}.tsv", std::process::id())));
        let (acc, acc_dir) = test_store("models");
        let state = AppState { engine: Mutex::new(engine), accounts: Mutex::new(acc), load_ms: 0.0 };
        let json = handle_models(&state);
        let v = crate::json::Json::parse(&json).expect("JSON hợp lệ");
        assert_eq!(v.get("default").and_then(|x| x.as_str()), Some("bamboo-1"));
        // Mặc định của máy chủ: model trả lời trực tiếp (kho tri thức chỉ dự phòng).
        assert_eq!(v.get("kb_first").and_then(|x| x.as_bool()), Some(false));
        let models = v.get("models").and_then(|m| m.as_array()).expect("có mảng models");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].get("id").and_then(|x| x.as_str()), Some("bamboo-1"));
        assert_eq!(models[0].get("recommended").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(models[1].get("id").and_then(|x| x.as_str()), Some("bamboo-2"));
        assert_eq!(models[1].get("recommended").and_then(|x| x.as_bool()), Some(true));
        let desc = models[1].get("desc").and_then(|x| x.as_str()).unwrap_or("");
        assert!(desc.contains("fork") && desc.contains("huấn luyện từ AI"), "desc = {}", desc);
        // Không lộ bất kỳ thông tin nào về gateway/nhà cung cấp cho người dùng cuối.
        let low = json.to_lowercase();
        assert!(!low.contains("kilo") && !low.contains("gateway") && !low.contains("openrouter"), "json = {}", json);
        let _ = std::fs::remove_file(state.engine.lock().unwrap().memory_path.clone());
        let _ = std::fs::remove_dir_all(acc_dir);
    }

    #[test]
    fn kiem_tra_anh_gui_kem_trong_api_ask() {
        let ok = r#"{"text":"xem ảnh","images":[{"mime":"image/png","data":"iVBORw0KGgo="},{"data":"data:image/jpeg;base64,/9j/4AAQ"}]}"#;
        let v = crate::json::Json::parse(ok).unwrap();
        let imgs = parse_images(&v).unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0].mime, "image/png");
        assert_eq!(imgs[0].data, "iVBORw0KGgo=");
        // Data URL đầy đủ: tự tách mime, chuẩn hoá Base64 (giữ nguyên nội dung sau khi giải mã lại).
        assert_eq!(imgs[1].mime, "image/jpeg");
        assert_eq!(crate::b64::decode(&imgs[1].data).unwrap(), crate::b64::decode("/9j/4AAQ").unwrap());
        // Không có ảnh / null → danh sách rỗng.
        assert!(parse_images(&crate::json::Json::parse(r#"{"text":"x"}"#).unwrap()).unwrap().is_empty());
        assert!(parse_images(&crate::json::Json::parse(r#"{"images":null}"#).unwrap()).unwrap().is_empty());
        // Ảnh dạng chuỗi data URL thuần cũng được chấp nhận.
        let str_url = r#"{"images":["data:image/png;base64,iVBORw0KGgo="]}"#;
        let imgs = parse_images(&crate::json::Json::parse(str_url).unwrap()).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].mime, "image/png");
        assert_eq!(imgs[0].data, "iVBORw0KGgo=");
        // Từ chối: quá 3 ảnh, mime lạ, Base64 hỏng, ảnh rỗng.
        let four = r#"{"images":[{"mime":"image/png","data":"AAAA"},{"mime":"image/png","data":"AAAA"},{"mime":"image/png","data":"AAAA"},{"mime":"image/png","data":"AAAA"}]}"#;
        assert_eq!(parse_images(&crate::json::Json::parse(four).unwrap()).err().unwrap().status, 400);
        let bad_mime = r#"{"images":[{"mime":"image/svg+xml","data":"AAAA"}]}"#;
        assert!(parse_images(&crate::json::Json::parse(bad_mime).unwrap()).is_err());
        let bad_b64 = r#"{"images":[{"mime":"image/png","data":"@@@@"}]}"#;
        assert!(parse_images(&crate::json::Json::parse(bad_b64).unwrap()).is_err());
        let empty = r#"{"images":[{"mime":"image/png","data":""}]}"#;
        assert!(parse_images(&crate::json::Json::parse(empty).unwrap()).is_err());
        let not_arr = r#"{"images":"abc"}"#;
        assert!(parse_images(&crate::json::Json::parse(not_arr).unwrap()).is_err());
        // Ảnh vượt hạn mức kích thước bị chặn trước khi giải mã.
        let huge = format!(r#"{{"images":[{{"mime":"image/png","data":"{}"}}]}}"#, "A".repeat(MAX_IMAGE_BYTES / 3 * 4 + 64));
        let err = parse_images(&crate::json::Json::parse(&huge).unwrap()).err().unwrap();
        assert!(err.message.contains("quá lớn"), "err = {}", err.message);
    }

    #[test]
    fn api_ask_truong_kb_chon_model_hoac_kho_tra_loi() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;

        // Server giả: nhận đúng 1 lượt gọi model rồi trả lời.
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
                        let reply = r#"{"choices":[{"message":{"role":"assistant","content":"Câu trả lời từ model."}}]}"#;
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

        let mem = std::env::temp_dir().join(format!("bamboo_test_web_kb_{}.tsv", std::process::id()));
        let _ = std::fs::remove_file(&mem);
        let mut engine = Engine::new(mem.clone());
        engine.web_search = false;
        engine.mcp_enabled = false;
        engine.model = crate::llm::Profile::Bamboo1;
        engine.llm_bamboo1 = Some(crate::llm::parse_config(&format!("http://127.0.0.1:{}/v1", port), "mock-web", "", None).unwrap());
        engine.llm_bamboo2 = None;
        engine.llm_vision.clear();
        engine.llm_backup = None;
        // Mặc định của máy chủ trong bài test: ưu tiên kho.
        engine.kb_first = true;
        let (mut acc, acc_dir) = test_store("webkb");
        let _ = acc.register("alice", "matkhau1").unwrap();
        let (_, token) = acc.login("alice", "matkhau1").unwrap();
        let state = AppState { engine: Mutex::new(engine), accounts: Mutex::new(acc), load_ms: 0.0 };

        // Chưa đăng nhập → 401.
        let unauth_body = r#"{"text":"xin chào"}"#;
        let unauth = handle_ask(&test_req(unauth_body.as_bytes(), None), &state, unauth_body.as_bytes()).err().unwrap();
        assert_eq!(unauth.status, 401);

        // "kb": false → model trả lời trực tiếp dù máy chủ đang mặc định ưu tiên kho.
        let body1 = r#"{"text":"thủ đô của Việt Nam là gì?","model":"bamboo-1","kb":false}"#;
        let a = handle_ask(&test_req(body1.as_bytes(), Some(&token)), &state, body1.as_bytes()).expect("200");
        let va = crate::json::Json::parse(&a).expect("JSON hợp lệ");
        assert_eq!(va.get("kind").and_then(|x| x.as_str()), Some("gen"), "resp = {}", a);
        assert_eq!(va.get("text").and_then(|x| x.as_str()), Some("Câu trả lời từ model."));
        assert!(va.get("doc_id").map(|x| x.is_null()).unwrap_or(false), "resp = {}", a);
        assert_eq!(va.get("credits").map(|x| x.stringify()).as_deref(), Some("0"), "chữ không tốn credit: {}", a);
        let chat_id = va.get("chat_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
        assert!(!chat_id.is_empty(), "phải lưu lịch sử chat: {}", a);
        // Chế độ chỉ áp dụng cho riêng câu hỏi đó: mặc định máy chủ được trả lại.
        assert!(state.engine.lock().unwrap().kb_first, "phải trả lại kb_first mặc định của máy chủ");

        // Không gửi "kb" → theo mặc định máy chủ (ưu tiên kho) → kho trả lời geo-01, không gọi model.
        let body2 = format!(r#"{{"text":"thủ đô của Việt Nam là gì?","model":"bamboo-1","chat_id":"{}"}}"#, chat_id);
        let b = handle_ask(&test_req(body2.as_bytes(), Some(&token)), &state, body2.as_bytes()).expect("200");
        let vb = crate::json::Json::parse(&b).expect("JSON hợp lệ");
        assert_eq!(vb.get("kind").and_then(|x| x.as_str()), Some("knowledge"), "resp = {}", b);
        assert_eq!(vb.get("doc_id").and_then(|x| x.as_str()), Some("geo-01"));
        assert_eq!(vb.get("context_turns").map(|x| x.stringify()).as_deref(), Some("2"), "phải nạp lượt ngữ cảnh từ lịch sử + lượt hiện tại: {}", b);
        assert_eq!(state.accounts.lock().unwrap().load_chat("alice", &chat_id).unwrap().messages.len(), 4);

        // "kb" sai kiểu → 400 rõ ràng.
        let bad_body = r#"{"text":"thủ đô của Việt Nam là gì?","kb":"yes"}"#;
        let bad = handle_ask(&test_req(bad_body.as_bytes(), Some(&token)), &state, bad_body.as_bytes()).err().expect("phải lỗi 400");
        assert_eq!(bad.status, 400);
        assert!(bad.message.contains("kb"), "message = {}", bad.message);

        let body = server.join().unwrap();
        assert!(body.contains("\"model\":\"mock-web\""), "body = {}", body);
        let _ = std::fs::remove_file(mem);
        let _ = std::fs::remove_dir_all(acc_dir);
    }

    #[test]
    fn api_quan_tri_dang_nhap_tang_credit_va_xem_chat() {
        let (mut acc, acc_dir) = test_store("adminapi");
        acc.register("bob", "matkhau1").unwrap();
        let (_, bob_token) = acc.login("bob", "matkhau1").unwrap();
        let mut eng = Engine::new(std::env::temp_dir().join("bamboo_test_adminapi_engine.tsv"));
        eng.llm_bamboo1 = None;
        eng.llm_bamboo2 = None;
        eng.llm_vision.clear();
        eng.llm_backup = None;
        eng.web_search = false;
        eng.mcp_enabled = false;
        let state = AppState { engine: Mutex::new(eng), accounts: Mutex::new(acc), load_ms: 0.0 };
        let q = r#"{"text":"Tôi tên là Bò","model":"bamboo-1"}"#;
        let ans = handle_ask(&test_req(q.as_bytes(), Some(&bob_token)), &state, q.as_bytes()).expect("200");
        let va = crate::json::Json::parse(&ans).unwrap();
        let chat_id = va.get("chat_id").and_then(|x| x.as_str()).unwrap_or("").to_string();

        // Chưa đăng nhập quản trị → 401.
        let r = Request { method: "GET".into(), path: "/api/admin/accounts".into(), query: String::new(), body: Vec::new(), cookie: String::new() };
        assert_eq!(route(&r, &state).0, 401);
        // Sai mật khẩu → 401.
        let bad = handle_admin_login(&state, br#"{"password":"sai"}"#).err().unwrap();
        assert_eq!(bad.status, 401);
        let (_, cookie) = handle_admin_login(&state, br#"{"password":"fireflystillbest"}"#).expect("đăng nhập được");
        let cookie = cookie.expect("có cookie quản trị");
        let admin_req = |method: &str, path: &str, query: &str, body: &[u8]| Request {
            method: method.into(), path: path.into(), query: query.into(), body: body.to_vec(), cookie: cookie.clone(),
        };

        let list = handle_admin_accounts(&state).expect("200");
        assert!(list.contains("\"username\":\"bob\"") && list.contains("\"chats\":1"), "list = {}", list);
        let granted = handle_admin_grant(&state, br#"{"username":"bob","credits":2500}"#).expect("200");
        assert!(granted.contains("\"credits_bonus\":2500"), "granted = {}", granted);
        let imp = handle_admin_impersonate(&state, br#"{"username":"bob"}"#).expect("200");
        assert!(imp.0.contains("\"username\":\"bob\""), "imp = {}", imp.0);
        let bob_cookie = imp.1.expect("có cookie phiên bob");
        assert!(bob_cookie.contains(accounts::SESSION_COOKIE));
        let seen = handle_admin_chats(&admin_req("GET", "/api/admin/chat", &format!("username=bob&id={}", chat_id), &[]), &state, true).expect("200");
        assert!(seen.contains("Tôi tên là Bò"), "seen = {}", seen);
        let _ = std::fs::remove_dir_all(acc_dir);
        let _ = std::fs::remove_file("bamboo_test_adminapi_engine.tsv");
    }
}
