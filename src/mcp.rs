//! MCP (Model Context Protocol) client tối giản qua stdio — 0 crate.
//!
//! Đọc `mcp.json` (hoặc `BAMBOO_MCP_CONFIG`) dạng:
//! ```json
//! { "servers": [ { "name": "bamboo-demo", "command": "./target/release/bamboo.exe", "args": ["--mcp-demo"] } ] }
//! ```
//! Với mỗi server: khởi chạy tiến trình, bắt tay `initialize`, lấy danh sách công cụ `tools/list`.
//! Khi LLM (phần trả lời thay thế) yêu cầu gọi công cụ, BAMBOO gọi `tools/call` và trả kết quả
//! lại cho LLM. Giao thức: JSON-RPC 2.0, mỗi thông điệp một dòng JSON (stdio, chuẩn MCP).
//!
//! Bản thân BAMBOO cũng đóng vai một MCP server demo (`bamboo --mcp-demo`) với 3 công cụ:
//! `gio_hien_tai`, `tinh_toan`, `dem_tu` — đủ để thử ngay mà không cần cài thêm gì.

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Thời gian chờ tối đa cho mỗi dòng phản hồi của MCP server (tránh treo cả máy chủ web nếu
/// server con không trả lời).
const REPLY_TIMEOUT: Duration = Duration::from_secs(20);

use crate::json::Json;
use crate::llm::ToolSpec;

#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
}

/// Đường dẫn tệp cấu hình MCP: `BAMBOO_MCP_CONFIG` nếu có, ngược lại `./mcp.json` (nếu tồn tại).
pub fn config_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("BAMBOO_MCP_CONFIG") {
        if !p.trim().is_empty() {
            return Some(PathBuf::from(p.trim()));
        }
    }
    let default = env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join("mcp.json");
    if default.is_file() {
        Some(default)
    } else {
        None
    }
}

/// Phân tích nội dung `mcp.json`. Bỏ qua mục thiếu `name` hoặc `command`.
pub fn parse_servers(json_text: &str) -> Result<Vec<ServerConfig>, String> {
    let v = Json::parse(json_text).map_err(|e| format!("mcp.json không hợp lệ: {}", e))?;
    let arr = v
        .get("servers")
        .and_then(|s| s.as_array())
        .ok_or_else(|| "mcp.json: thiếu mảng \"servers\"".to_string())?;
    let mut out = Vec::new();
    for item in arr {
        let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
        let command = item.get("command").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
        if name.is_empty() || command.is_empty() {
            continue;
        }
        let args = item
            .get("args")
            .and_then(|a| a.as_array())
            .map(|list| list.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        out.push(ServerConfig { name, command, args });
    }
    Ok(out)
}

/// Nạp danh sách server từ tệp cấu hình (lỗi được in ra stderr, không làm dừng chương trình).
pub fn load_servers() -> Vec<ServerConfig> {
    let Some(path) = config_path() else { return Vec::new() };
    match fs::read_to_string(&path) {
        Ok(text) => match parse_servers(&text) {
            Ok(list) => list,
            Err(e) => {
                eprintln!("[mcp] {}: {}", path.display(), e);
                Vec::new()
            }
        },
        Err(e) => {
            eprintln!("[mcp] không đọc được {}: {}", path.display(), e);
            Vec::new()
        }
    }
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect()
}

/// Tên công cụ gửi cho LLM: `<server>__<tool>` chỉ gồm chữ thường, số, gạch dưới; tối đa 64 ký tự.
pub fn full_name(server: &str, tool: &str) -> String {
    let mut n = format!("{}__{}", sanitize(server), sanitize(tool));
    if n.len() > 64 {
        n.truncate(64);
    }
    n
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{}…", cut.trim_end())
}

/// Một tiến trình MCP server đang chạy (stdio JSON-RPC). Một luồng riêng đọc stdout và chuyển
/// từng dòng qua kênh `rx` để `request` có thể chờ có giới hạn thời gian.
pub struct McpClient {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
    reply_timeout: Duration,
    pub server: String,
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl McpClient {
    pub fn start(cfg: &ServerConfig) -> Result<McpClient, String> {
        Self::start_with_timeout(cfg, REPLY_TIMEOUT)
    }

    fn start_with_timeout(cfg: &ServerConfig, reply_timeout: Duration) -> Result<McpClient, String> {
        let mut child = Command::new(&cfg.command)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("MCP '{}': không chạy được '{}': {}", cfg.name, cfg.command, e))?;
        let stdin = child.stdin.take().ok_or_else(|| format!("MCP '{}': thiếu stdin", cfg.name))?;
        let stdout = child.stdout.take().ok_or_else(|| format!("MCP '{}': thiếu stdout", cfg.name))?;
        // Luồng đọc stdout: kết thúc khi server đóng kết nối (hoặc khi client bị huỷ → tiến trình
        // con bị kill → ống đóng). Gửi lỗi thì dừng, không panic.
        let (tx, rx) = mpsc::channel::<String>();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx.send(line.clone()).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let mut client = McpClient { child, stdin, rx, next_id: 1, reply_timeout, server: cfg.name.clone() };
        client.initialize()?;
        Ok(client)
    }

    fn send(&mut self, msg: &Json) -> Result<(), String> {
        let line = msg.stringify();
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("MCP '{}': không gửi được JSON-RPC: {}", self.server, e))
    }

    fn request(&mut self, method: &str, params: Json) -> Result<Json, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = Json::Obj(vec![
            ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
            ("id".to_string(), Json::Num(id as f64)),
            ("method".to_string(), Json::Str(method.to_string())),
            ("params".to_string(), params),
        ]);
        self.send(&msg)?;
        for _ in 0..200 {
            // Mỗi dòng chờ tối đa REPLY_TIMEOUT giây; server treo → báo lỗi thay vì chặn mãi.
            let line = match self.rx.recv_timeout(self.reply_timeout) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "MCP '{}': quá {:.1} giây không phản hồi {}",
                        self.server,
                        self.reply_timeout.as_secs_f64(),
                        method
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("MCP '{}': server đóng kết nối", self.server));
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = Json::parse(trimmed) else { continue };
            // Bỏ qua notification của server (không có id) và phản hồi của yêu cầu khác.
            let Some(rid) = v.get("id") else { continue };
            let matched = match rid {
                Json::Num(n) => (*n - id as f64).abs() < 0.5,
                _ => false,
            };
            if !matched {
                continue;
            }
            if let Some(err) = v.get("error") {
                let msg = err.get("message").and_then(|m| m.as_str()).unwrap_or("lỗi không rõ");
                return Err(format!("MCP '{}' báo lỗi ở {}: {}", self.server, method, msg));
            }
            return Ok(v.get("result").cloned().unwrap_or(Json::Null));
        }
        Err(format!("MCP '{}': không có phản hồi cho {}", self.server, method))
    }

    fn notify(&mut self, method: &str) -> Result<(), String> {
        let msg = Json::Obj(vec![
            ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
            ("method".to_string(), Json::Str(method.to_string())),
        ]);
        self.send(&msg)
    }

    fn initialize(&mut self) -> Result<(), String> {
        let params = Json::parse(r#"{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"bamboo","version":"0.6.0"}}"#)
            .map_err(|e| e.to_string())?;
        self.request("initialize", params)?;
        self.notify("notifications/initialized")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct McpTool {
    pub full_name: String,
    pub raw_name: String,
    pub server: String,
    pub description: String,
    pub parameters: String,
}

/// Tập hợp các MCP server + công cụ của chúng.
pub struct McpHub {
    entries: Vec<(String, McpClient)>,
    pub tools: Vec<McpTool>,
    pub errors: Vec<String>,
}

impl McpHub {
    pub fn start_default() -> McpHub {
        Self::start_with(&load_servers())
    }

    pub fn start_with(servers: &[ServerConfig]) -> McpHub {
        let mut hub = McpHub { entries: Vec::new(), tools: Vec::new(), errors: Vec::new() };
        for s in servers {
            let mut client = match McpClient::start(s) {
                Ok(c) => c,
                Err(e) => {
                    hub.errors.push(e);
                    continue;
                }
            };
            match client.request("tools/list", Json::Obj(vec![])) {
                Ok(result) => {
                    if let Some(arr) = result.get("tools").and_then(|t| t.as_array()) {
                        for t in arr {
                            let raw = t.get("name").and_then(|n| n.as_str()).unwrap_or("");
                            if raw.is_empty() {
                                continue;
                            }
                            let description = t.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
                            let parameters = t
                                .get("inputSchema")
                                .map(|s| s.stringify())
                                .unwrap_or_else(|| r#"{"type":"object","properties":{}}"#.to_string());
                            hub.tools.push(McpTool {
                                full_name: full_name(&s.name, raw),
                                raw_name: raw.to_string(),
                                server: s.name.clone(),
                                description,
                                parameters,
                            });
                        }
                    }
                    hub.entries.push((s.name.clone(), client));
                }
                Err(e) => hub.errors.push(e),
            }
        }
        hub
    }

    /// Danh sách công cụ dạng gửi cho LLM.
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        self.tools
            .iter()
            .map(|t| ToolSpec {
                name: t.full_name.clone(),
                description: truncate(&t.description, 300),
                parameters: t.parameters.clone(),
            })
            .collect()
    }

    /// Gọi công cụ theo tên đầy đủ; luôn trả về chuỗi (kể cả khi lỗi) để LLM đọc được kết quả.
    pub fn call(&mut self, tool_full_name: &str, arguments_json: &str) -> String {
        let Some(tool) = self.tools.iter().find(|t| t.full_name == tool_full_name).cloned() else {
            return format!("LỖI: không có công cụ '{}'", tool_full_name);
        };
        let parsed = Json::parse(arguments_json.trim()).ok();
        let args = match parsed {
            Some(obj @ Json::Obj(_)) => obj,
            _ => Json::Obj(vec![]),
        };
        let Some((_, client)) = self.entries.iter_mut().find(|(n, _)| n == &tool.server) else {
            return format!("LỖI: MCP server '{}' không chạy", tool.server);
        };
        let params = Json::Obj(vec![
            ("name".to_string(), Json::Str(tool.raw_name.clone())),
            ("arguments".to_string(), args),
        ]);
        match client.request("tools/call", params) {
            Ok(result) => {
                let mut parts: Vec<String> = Vec::new();
                if let Some(arr) = result.get("content").and_then(|c| c.as_array()) {
                    for item in arr {
                        if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                            parts.push(t.to_string());
                        }
                    }
                }
                let text = if parts.is_empty() { result.stringify() } else { parts.join("\n") };
                let text = truncate(&text, 3000);
                if result.get("isError").and_then(|b| b.as_bool()).unwrap_or(false) {
                    format!("LỖI: {}", text)
                } else {
                    text
                }
            }
            Err(e) => format!("LỖI: {}", e),
        }
    }
}

fn tool_text(text: &str) -> Json {
    Json::Obj(vec![(
        "content".to_string(),
        Json::Arr(vec![Json::Obj(vec![
            ("type".to_string(), Json::Str("text".to_string())),
            ("text".to_string(), Json::Str(text.to_string())),
        ])]),
    )])
}

fn tool_error_text(text: &str) -> Json {
    Json::Obj(vec![
        (
            "content".to_string(),
            Json::Arr(vec![Json::Obj(vec![
                ("type".to_string(), Json::Str("text".to_string())),
                ("text".to_string(), Json::Str(text.to_string())),
            ])]),
        ),
        ("isError".to_string(), Json::Bool(true)),
    ])
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Giờ Việt Nam (UTC+7) dạng "HH:MM:SS ngày DD/MM/YYYY".
pub fn vietnam_now_string() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let local = secs + 7 * 3600;
    let days = local.div_euclid(86400);
    let sod = local.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!("{:02}:{:02}:{:02} ngày {:02}/{:02}/{} (giờ Việt Nam, UTC+7)", sod / 3600, (sod % 3600) / 60, sod % 60, d, m, y)
}

/// Chạy BAMBOO ở vai trò MCP server demo qua stdio (`bamboo --mcp-demo`): JSON-RPC 2.0, mỗi dòng một thông điệp.
pub fn run_demo_server() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = Json::parse(trimmed) else { continue };
        let method = v.get("method").and_then(|m| m.as_str()).unwrap_or("");
        // Notification (không có id) thì không trả lời.
        let Some(id) = v.get("id").cloned() else { continue };
        let result: Result<Json, String> = match method {
            "initialize" => Ok(Json::Obj(vec![
                ("protocolVersion".to_string(), Json::Str("2024-11-05".to_string())),
                ("capabilities".to_string(), Json::Obj(vec![("tools".to_string(), Json::Obj(vec![]))])),
                (
                    "serverInfo".to_string(),
                    Json::Obj(vec![
                        ("name".to_string(), Json::Str("bamboo-demo".to_string())),
                        ("version".to_string(), Json::Str(crate::VERSION.to_string())),
                    ]),
                ),
            ])),
            "ping" => Ok(Json::Obj(vec![])),
            "tools/list" => {
                let tool = |name: &str, desc: &str, params: &str| -> Json {
                    Json::Obj(vec![
                        ("name".to_string(), Json::Str(name.to_string())),
                        ("description".to_string(), Json::Str(desc.to_string())),
                        ("inputSchema".to_string(), Json::parse(params).unwrap_or(Json::Obj(vec![]))),
                    ])
                };
                Ok(Json::Obj(vec![(
                    "tools".to_string(),
                    Json::Arr(vec![
                        tool("gio_hien_tai", "Xem giờ và ngày hiện tại theo giờ Việt Nam (UTC+7).", r#"{"type":"object","properties":{}}"#),
                        tool(
                            "tinh_toan",
                            "Tính biểu thức số học đơn giản (+, -, *, /, %, ^, ngoặc), ví dụ 2+3*4.",
                            r#"{"type":"object","properties":{"expression":{"type":"string","description":"Biểu thức cần tính"}},"required":["expression"]}"#,
                        ),
                        tool(
                            "dem_tu",
                            "Đếm số từ và số ký tự của một đoạn văn bản.",
                            r#"{"type":"object","properties":{"text":{"type":"string","description":"Đoạn văn bản"}},"required":["text"]}"#,
                        ),
                    ]),
                )]))
            }
            "tools/call" => {
                let params = v.get("params");
                let name = params.and_then(|p| p.get("name")).and_then(|n| n.as_str()).unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                match name {
                    "gio_hien_tai" => Ok(tool_text(&vietnam_now_string())),
                    "tinh_toan" => {
                        let expr = args.and_then(|a| a.get("expression")).and_then(|e| e.as_str()).unwrap_or("");
                        match crate::math::try_answer(expr) {
                            Some(ans) => Ok(tool_text(&ans)),
                            None => Ok(tool_error_text("Không tính được biểu thức này. Ví dụ hợp lệ: 2+3*4, 10% của 200.")),
                        }
                    }
                    "dem_tu" => {
                        let text = args.and_then(|a| a.get("text")).and_then(|e| e.as_str()).unwrap_or("");
                        let words = text.split_whitespace().count();
                        Ok(tool_text(&format!("{} từ, {} ký tự.", words, text.chars().count())))
                    }
                    other => Err(format!("không có công cụ '{}'", other)),
                }
            }
            other => Err(format!("không hỗ trợ phương thức '{}'", other)),
        };
        let resp = match result {
            Ok(res) => Json::Obj(vec![
                ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
                ("id".to_string(), id),
                ("result".to_string(), res),
            ]),
            Err(msg) => Json::Obj(vec![
                ("jsonrpc".to_string(), Json::Str("2.0".to_string())),
                ("id".to_string(), id),
                (
                    "error".to_string(),
                    Json::Obj(vec![
                        ("code".to_string(), Json::Num(-32601.0)),
                        ("message".to_string(), Json::Str(msg)),
                    ]),
                ),
            ]),
        };
        let _ = writeln!(out, "{}", resp.stringify());
        let _ = out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_cau_hinh_mcp_va_bo_qua_muc_thieu() {
        let cfg = r#"{"servers":[
            {"name":"bamboo-demo","command":"./target/release/bamboo.exe","args":["--mcp-demo"]},
            {"name":"","command":"x"},
            {"name":"thieu-command"},
            {"name":"fs","command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","C:/tmp"]}
        ]}"#;
        let list = parse_servers(cfg).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "bamboo-demo");
        assert_eq!(list[0].args, vec!["--mcp-demo"]);
        assert_eq!(list[1].args.len(), 3);
        assert!(parse_servers("{}").is_err());
        assert!(parse_servers("không phải json").is_err());
        // Server không có args vẫn hợp lệ.
        let list2 = parse_servers(r#"{"servers":[{"name":"a","command":"b"}]}"#).unwrap();
        assert!(list2[0].args.is_empty());
    }

    #[test]
    fn server_treo_thi_het_gio_va_bao_loi() {
        // Tiến trình không đọc/ghi JSON-RPC: phải bị cắt sau thời gian chờ, không treo mãi.
        let (cmd, args): (&str, Vec<&str>) = if cfg!(windows) {
            ("cmd", vec!["/c", "ping -n 20 127.0.0.1 > nul"])
        } else {
            ("sleep", vec!["20"])
        };
        let sc = ServerConfig {
            name: "treo".to_string(),
            command: cmd.to_string(),
            args: args.into_iter().map(String::from).collect(),
        };
        let t = std::time::Instant::now();
        let err = match McpClient::start_with_timeout(&sc, Duration::from_millis(400)) {
            Ok(_) => panic!("server treo không được khởi tạo thành công"),
            Err(e) => e,
        };
        assert!(err.contains("không phản hồi"), "err = {}", err);
        assert!(t.elapsed() < Duration::from_secs(5), "phải hết giờ nhanh, mất {:?}", t.elapsed());
    }

    #[test]
    fn ten_cong_cu_duoc_lam_sach_va_gio_viet_nam_dung() {
        assert_eq!(full_name("bamboo-demo", "gio_hien_tai"), "bamboo_demo__gio_hien_tai");
        assert_eq!(full_name("My Server!", "Do-Thing.2"), "my_server___do_thing_2");
        assert!(full_name("x", &"a".repeat(100)).len() <= 64);
        // civil_from_days: mốc đã biết.
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20089), (2025, 1, 1));
        assert_eq!(civil_from_days(19723), (2024, 1, 1)); // 2024 là năm nhuận, kiểm tra 29/2:
        assert_eq!(civil_from_days(19723 + 59), (2024, 2, 29));
        let now = vietnam_now_string();
        assert!(now.contains("giờ Việt Nam, UTC+7") && now.contains("ngày "), "now = {}", now);
    }
}
