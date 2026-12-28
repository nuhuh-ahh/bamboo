//! Tài khoản cục bộ, đăng nhập, hạn mức credits/ngày và lịch sử trò chuyện theo từng tài khoản.
//! 100% Rust thuần (không crate): SHA-256 + PBKDF2-HMAC-SHA256 tự cài đặt, lưu tệp TSV/JSON cục bộ.
//!
//! Mọi tài khoản được miễn phí **10.000 credits/ngày** (đặt lại theo ngày địa phương, mặc định
//! UTC+7, đổi bằng `BAMBOO_TZ_OFFSET_HOURS`). Chữ thường (BAMBOO-1/BAMBOO-2) không tốn credit;
//! chỉ khi gửi kèm ảnh mới trừ `2 × số token trong câu trả lời của AI`.

use std::fs;
use std::path::{PathBuf, Path};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{Json, quote};

/// Hạn mức miễn phí mỗi tài khoản mỗi ngày.
pub const DAILY_CREDITS: u64 = 10_000;
/// Tên cookie giữ phiên đăng nhập (HttpOnly, SameSite=Lax).
pub const SESSION_COOKIE: &str = "bamboo_session";
/// Tên cookie phiên quản trị (tách riêng với phiên người dùng).
pub const ADMIN_COOKIE: &str = "bamboo_admin";
/// Băm PBKDF2-HMAC-SHA256 (20.000 vòng, salt "bamboo-admin-static-salt-v1") của mật khẩu quản trị
/// mặc định; không lưu mật khẩu thô trong mã nguồn. Đổi bằng `BAMBOO_ADMIN_PASSWORD` nếu cần.
const ADMIN_PASSWORD_HASH: &str = "8bd1df745a93d9470b9258c7e6330f22d3de6d5872fe079e31ff0c3247274baf";
const ADMIN_SALT: &[u8] = b"bamboo-admin-static-salt-v1";
/// Số vòng lặp PBKDF2-HMAC-SHA256 khi băm mật khẩu.
const PBKDF2_ROUNDS: u32 = 20_000;
/// Thời hạn phiên đăng nhập: 30 ngày.
const SESSION_TTL_SECS: u64 = 30 * 24 * 3600;
/// Giới hạn số lượt lưu trong một cuộc trò chuyện và số cuộc trò chuyện mỗi tài khoản.
const MAX_CHAT_MESSAGES: usize = 400;
const MAX_CHATS_PER_USER: usize = 100;

/* ---------- SHA-256 / HMAC / PBKDF2 (không crate) ---------- */

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&sha256(key));
    } else {
        // HMAC: khoá ngắn được đệm số 0 ở **bên phải** cho đủ 64 byte.
        k[..key.len()].copy_from_slice(key);
    }
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    let mut inner = ipad;
    inner.extend_from_slice(msg);
    let ih = sha256(&inner);
    let mut outer = opad;
    outer.extend_from_slice(&ih);
    sha256(&outer)
}

fn pbkdf2_sha256(password: &[u8], salt: &[u8], rounds: u32) -> [u8; 32] {
    let mut u = hmac_sha256(password, &[salt, &1u32.to_be_bytes()].concat());
    let mut out = u;
    for _ in 1..rounds {
        u = hmac_sha256(password, &u);
        for i in 0..32 {
            out[i] ^= u[i];
        }
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

/// Nguồn ngẫu nhiên cục bộ (đủ cho ứng dụng chạy trên máy người dùng, không công khai ra internet).
fn entropy() -> [u8; 32] {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let mut buf = Vec::new();
    buf.extend_from_slice(&now.as_secs().to_be_bytes());
    buf.extend_from_slice(&now.subsec_nanos().to_be_bytes());
    buf.extend_from_slice(&std::process::id().to_le_bytes());
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(&(&buf as *const Vec<u8> as usize).to_le_bytes());
    buf.extend_from_slice(b"bamboo-local-account-salt-v1");
    sha256(&buf)
}

/* ---------- Thời gian & ngày địa phương ---------- */

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn tz_offset_secs() -> i64 {
    std::env::var("BAMBOO_TZ_OFFSET_HOURS")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(7)
        .clamp(-12, 14)
        * 3600
}

/// Ngày địa phương dạng `YYYY-MM-DD` để đặt lại hạn mức credits đúng nửa đêm.
pub fn local_day(secs: u64) -> String {
    let days = (secs as i64 + tz_offset_secs()).div_euclid(86400);
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}", y, m, d)
}

/* ---------- Cấu trúc dữ liệu ---------- */

#[derive(Clone, Debug)]
pub struct User {
    /// Tên hiển thị (giữ nguyên hoa/thường lúc đăng ký).
    pub username: String,
    /// Khoá thường hoá để đặt tên tệp/đối chiếu không phân biệt hoa/thường.
    pub key: String,
    pub day: String,
    pub used: u64,
    /// Credit tặng thêm từ quản trị (cộng vào hạn mức, không bị xoá khi sang ngày mới).
    pub bonus: u64,
    pub created: u64,
}

impl User {
    /// Hạn mức ngày nay = miễn phí 10.000 + credit được tặng.
    pub fn allowance(&self) -> u64 {
        DAILY_CREDITS.saturating_add(self.bonus)
    }

    pub fn remaining(&self) -> u64 {
        self.allowance().saturating_sub(self.used)
    }
}

struct Account {
    user: User,
    salt: String,
    hash: String,
}

#[derive(Clone, Debug)]
struct Session {
    token: String,
    key: String,
    expires: u64,
}

#[derive(Clone, Debug)]
pub struct ChatMeta {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
}

#[derive(Clone, Debug)]
pub struct ChatMsg {
    pub role: String,
    pub text: String,
    pub kind: String,
    pub model: String,
    pub reasoning: String,
    pub images: usize,
    pub credits: u64,
    pub turbo: bool,
    pub ts: u64,
}

#[derive(Clone, Debug)]
pub struct Chat {
    pub meta: ChatMeta,
    pub messages: Vec<ChatMsg>,
}

pub struct Store {
    dir: PathBuf,
    accounts: Vec<Account>,
    sessions: Vec<Session>,
    admin_sessions: Vec<Session>,
}

/* ---------- Đường dẫn & I/O ---------- */

fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("BAMBOO_DATA_DIR") {
        if !p.trim().is_empty() {
            return PathBuf::from(p.trim());
        }
    }
    if let Ok(app) = std::env::var("LOCALAPPDATA") {
        if !app.trim().is_empty() {
            return PathBuf::from(app.trim()).join("BAMBOO");
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".bamboo");
    }
    std::env::temp_dir().join("bamboo_data")
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)?;
    fs::rename(&tmp, path)
}

/// Lọc ký tự an toàn cho tên thư mục/tệp tài khoản.
fn safe_key(key: &str) -> String {
    let mut out = String::new();
    for c in key.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        }
    }
    if out.is_empty() { "user".to_string() } else { out }
}

fn valid_username(u: &str) -> bool {
    let n = u.chars().count();
    (3..=32).contains(&n) && u.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/* ---------- Cửa hàng tài khoản ---------- */

impl Store {
    pub fn open() -> Self {
        Self::with_dir(data_dir())
    }

    /// Mở cửa hàng tại thư mục chỉ định (dùng cho kiểm thử tách biệt / tệp dữ liệu tuỳ chọn).
    pub fn with_dir(dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(dir.join("chats"));
        let today = local_day(now_secs());
        let mut accounts = Vec::new();
        let acc_path = dir.join("accounts.tsv");
        if let Ok(text) = fs::read_to_string(&acc_path) {
            for line in text.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 7 {
                    continue;
                }
                let created = cols[4].parse::<u64>().unwrap_or(0);
                let day = cols[5].to_string();
                let used = if day == today { cols[6].parse::<u64>().unwrap_or(0) } else { 0 };
                let bonus = cols.get(7).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                accounts.push(Account {
                    user: User {
                        username: cols[1].to_string(),
                        key: cols[0].to_string(),
                        day: today.clone(),
                        used,
                        bonus,
                        created,
                    },
                    salt: cols[2].to_string(),
                    hash: cols[3].to_string(),
                });
            }
        }
        let mut sessions = Vec::new();
        let now = now_secs();
        if let Ok(text) = fs::read_to_string(dir.join("sessions.tsv")) {
            for line in text.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() >= 3 {
                    if let Ok(expires) = cols[2].parse::<u64>() {
                        if expires > now {
                            sessions.push(Session { token: cols[0].to_string(), key: cols[1].to_string(), expires });
                        }
                    }
                }
            }
        }
        let mut admin_sessions = Vec::new();
        if let Ok(text) = fs::read_to_string(dir.join("admin_sessions.tsv")) {
            for line in text.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() >= 3 {
                    if let Ok(expires) = cols[2].parse::<u64>() {
                        if expires > now {
                            admin_sessions.push(Session { token: cols[0].to_string(), key: "admin".into(), expires });
                        }
                    }
                }
            }
        }
        let mut s = Store { dir, accounts, sessions, admin_sessions };
        s.sync_day();
        s
    }

    fn save_accounts(dir: &Path, accounts: &[Account]) -> std::io::Result<()> {
        let mut out = String::new();
        for a in accounts {
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                a.user.key, a.user.username, a.salt, a.hash, a.user.created, a.user.day, a.user.used, a.user.bonus
            ));
        }
        write_atomic(&dir.join("accounts.tsv"), &out)
    }

    fn save_sessions(&self) -> std::io::Result<()> {
        let mut out = String::new();
        for s in &self.sessions {
            out.push_str(&format!("{}\t{}\t{}\n", s.token, s.key, s.expires));
        }
        write_atomic(&self.dir.join("sessions.tsv"), &out)
    }

    fn save_admin_sessions(&self) -> std::io::Result<()> {
        let mut out = String::new();
        for s in &self.admin_sessions {
            out.push_str(&format!("{}\t{}\t{}\n", s.token, s.key, s.expires));
        }
        write_atomic(&self.dir.join("admin_sessions.tsv"), &out)
    }

    fn sync_day(&mut self) {
        let today = local_day(now_secs());
        let mut changed = false;
        for a in &mut self.accounts {
            if a.user.day != today {
                a.user.day = today.clone();
                a.user.used = 0;
                changed = true;
            }
        }
        if changed {
            let _ = Self::save_accounts(&self.dir, &self.accounts);
        }
    }

    fn find_mut(&mut self, key: &str) -> Option<&mut Account> {
        self.accounts.iter_mut().find(|a| a.user.key == key)
    }

    pub fn get_user(&mut self, key: &str) -> Option<User> {
        self.sync_day();
        self.accounts.iter().find(|a| a.user.key == key).map(|a| a.user.clone())
    }

    /// Đăng ký tài khoản mới; trả lỗi rõ ràng nếu tên không hợp lệ, mật khẩu ngắn hoặc đã tồn tại.
    pub fn register(&mut self, username: &str, password: &str) -> Result<User, String> {
        let u = username.trim();
        if !valid_username(u) {
            return Err("Tên đăng nhập phải 3–32 ký tự, chỉ gồm chữ cái, số, _, - hoặc .".to_string());
        }
        if password.len() < 6 || password.len() > 128 {
            return Err("Mật khẩu phải từ 6 đến 128 ký tự.".to_string());
        }
        let key = u.to_ascii_lowercase();
        self.sync_day();
        if self.accounts.iter().any(|a| a.user.key == key) {
            return Err("Tên đăng nhập này đã được dùng. Hãy chọn tên khác hoặc đăng nhập.".to_string());
        }
        let salt = hex(&entropy());
        let hash = hex(&pbkdf2_sha256(password.as_bytes(), salt.as_bytes(), PBKDF2_ROUNDS));
        let account = Account {
            user: User { username: u.to_string(), key: key.clone(), day: local_day(now_secs()), used: 0, bonus: 0, created: now_secs() },
            salt,
            hash,
        };
        self.accounts.push(account);
        Self::save_accounts(&self.dir, &self.accounts).map_err(|e| format!("Không lưu được tài khoản: {}", e))?;
        Ok(self.accounts.iter().find(|a| a.user.key == key).unwrap().user.clone())
    }

    /// Đăng nhập; trả `(người dùng, mã phiên)` để đặt cookie.
    pub fn login(&mut self, username: &str, password: &str) -> Result<(User, String), String> {
        let key = username.trim().to_ascii_lowercase();
        self.sync_day();
        let (salt, hash, user) = {
            let a = self.accounts.iter().find(|a| a.user.key == key)
                .ok_or_else(|| "Sai tên đăng nhập hoặc mật khẩu.".to_string())?;
            (a.salt.clone(), a.hash.clone(), a.user.clone())
        };
        let got = hex(&pbkdf2_sha256(password.as_bytes(), salt.as_bytes(), PBKDF2_ROUNDS));
        if !constant_eq(&got, &hash) {
            return Err("Sai tên đăng nhập hoặc mật khẩu.".to_string());
        }
        let token = hex(&entropy());
        let now = now_secs();
        self.sessions.retain(|s| s.expires > now);
        self.sessions.push(Session { token: token.clone(), key: key.clone(), expires: now + SESSION_TTL_SECS });
        let _ = self.save_sessions();
        Ok((user, token))
    }

    pub fn session_user(&mut self, token: &str) -> Option<User> {
        let now = now_secs();
        let key = self.sessions.iter().find(|s| s.token == token && s.expires > now)?.key.clone();
        self.get_user(&key)
    }

    pub fn logout(&mut self, token: &str) {
        let before = self.sessions.len();
        self.sessions.retain(|s| s.token != token);
        if self.sessions.len() != before {
            let _ = self.save_sessions();
        }
    }

    /// Kiểm tra còn credit trong ngày và trừ số credit vừa dùng (chỉ gọi cho câu có ảnh).
    pub fn charge(&mut self, key: &str, amount: u64) -> Result<(u64, u64), String> {
        self.sync_day();
        let (used, remaining) = {
            let a = self.find_mut(key).ok_or_else(|| "Chưa đăng nhập.".to_string())?;
            a.user.used = a.user.used.saturating_add(amount);
            (a.user.used, a.user.remaining())
        };
        let _ = Self::save_accounts(&self.dir, &self.accounts);
        Ok((used, remaining))
    }

    pub fn has_credits(&mut self, key: &str) -> bool {
        self.get_user(key).map(|u| u.remaining() > 0).unwrap_or(false)
    }

    /* ---------- Quản trị ---------- */

    /// Đăng nhập quản trị bằng mật khẩu riêng (`BAMBOO_ADMIN_PASSWORD` hoặc băm mặc định).
    pub fn admin_login(&mut self, password: &str) -> Result<String, String> {
        let ok = if let Ok(env_pw) = std::env::var("BAMBOO_ADMIN_PASSWORD") {
            constant_eq(password, env_pw.trim())
        } else {
            let got = hex(&pbkdf2_sha256(password.as_bytes(), ADMIN_SALT, PBKDF2_ROUNDS));
            constant_eq(&got, ADMIN_PASSWORD_HASH)
        };
        if !ok {
            return Err("Mật khẩu quản trị không đúng.".to_string());
        }
        let token = hex(&entropy());
        let now = now_secs();
        self.admin_sessions.retain(|s| s.expires > now);
        self.admin_sessions.push(Session { token: token.clone(), key: "admin".into(), expires: now + 12 * 3600 });
        let _ = self.save_admin_sessions();
        Ok(token)
    }

    pub fn admin_session(&mut self, token: &str) -> bool {
        let now = now_secs();
        self.admin_sessions.retain(|s| s.expires > now);
        self.admin_sessions.iter().any(|s| s.token == token)
    }

    pub fn admin_logout(&mut self, token: &str) {
        let before = self.admin_sessions.len();
        self.admin_sessions.retain(|s| s.token != token);
        if self.admin_sessions.len() != before {
            let _ = self.save_admin_sessions();
        }
    }

    pub fn all_users(&mut self) -> Vec<User> {
        self.sync_day();
        self.accounts.iter().map(|a| a.user.clone()).collect()
    }

    /// Tặng thêm credit cho tài khoản (cộng vào hạn mức, giữ qua các ngày).
    pub fn grant_credits(&mut self, key: &str, amount: u64) -> Result<User, String> {
        if amount == 0 || amount > 1_000_000 {
            return Err("Số credit tặng phải từ 1 đến 1.000.000.".to_string());
        }
        self.sync_day();
        let a = self.find_mut(key).ok_or_else(|| "Không tìm thấy tài khoản.".to_string())?;
        a.user.bonus = a.user.bonus.saturating_add(amount);
        let u = a.user.clone();
        let _ = Self::save_accounts(&self.dir, &self.accounts);
        Ok(u)
    }

    /// Đặt lại phần credit đã dùng trong ngày của tài khoản.
    pub fn reset_today(&mut self, key: &str) -> Result<User, String> {
        self.sync_day();
        let a = self.find_mut(key).ok_or_else(|| "Không tìm thấy tài khoản.".to_string())?;
        a.user.used = 0;
        let u = a.user.clone();
        let _ = Self::save_accounts(&self.dir, &self.accounts);
        Ok(u)
    }

    /// Tạo phiên đăng nhập thật cho một tài khoản bất kỳ (admin "vào" tài khoản để trò chuyện).
    pub fn impersonate(&mut self, key: &str) -> Result<String, String> {
        let key = key.trim().to_ascii_lowercase();
        self.sync_day();
        if !self.accounts.iter().any(|a| a.user.key == key) {
            return Err("Không tìm thấy tài khoản.".to_string());
        }
        let token = hex(&entropy());
        let now = now_secs();
        self.sessions.retain(|s| s.expires > now);
        self.sessions.push(Session { token: token.clone(), key, expires: now + SESSION_TTL_SECS });
        let _ = self.save_sessions();
        Ok(token)
    }

    /* ---------- Lịch sử trò chuyện theo tài khoản ---------- */

    fn user_dir(&self, key: &str) -> PathBuf {
        self.dir.join("chats").join(safe_key(key))
    }

    fn index_path(&self, key: &str) -> PathBuf {
        self.user_dir(key).join("index.json")
    }

    fn chat_path(&self, key: &str, id: &str) -> PathBuf {
        self.user_dir(key).join(format!("{}.json", safe_key(id)))
    }

    pub fn list_chats(&self, key: &str) -> Vec<ChatMeta> {
        let Ok(text) = fs::read_to_string(self.index_path(key)) else { return Vec::new() };
        let Ok(v) = Json::parse(&text) else { return Vec::new() };
        let Some(arr) = v.as_array() else { return Vec::new() };
        arr.iter().filter_map(|item| Some(ChatMeta {
            id: item.get("id")?.as_str()?.to_string(),
            title: item.get("title")?.as_str()?.to_string(),
            created: item.get("created").and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0),
            updated: item.get("updated").and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0),
        })).collect()
    }

    fn save_index(&self, key: &str, list: &[ChatMeta]) -> std::io::Result<()> {
        let items: Vec<String> = list.iter().map(|m| format!(
            "{{\"id\":{},\"title\":{},\"created\":\"{}\",\"updated\":\"{}\"}}",
            quote(&m.id), quote(&m.title), m.created, m.updated
        )).collect();
        write_atomic(&self.index_path(key), &format!("[{}]", items.join(",")))
    }

    fn save_chat(&self, key: &str, chat: &Chat) -> std::io::Result<()> {
        let msgs: Vec<String> = chat.messages.iter().map(|m| format!(
            "{{\"role\":{},\"text\":{},\"kind\":{},\"model\":{},\"reasoning\":{},\"images\":{},\"credits\":{},\"turbo\":{},\"ts\":\"{}\"}}",
            quote(&m.role), quote(&m.text), quote(&m.kind), quote(&m.model),
            quote(&m.reasoning), m.images, m.credits, if m.turbo { "true" } else { "false" }, m.ts
        )).collect();
        let body = format!(
            "{{\"id\":{},\"title\":{},\"created\":\"{}\",\"updated\":\"{}\",\"messages\":[{}]}}",
            quote(&chat.meta.id), quote(&chat.meta.title), chat.meta.created, chat.meta.updated, msgs.join(",")
        );
        write_atomic(&self.chat_path(key, &chat.meta.id), &body)
    }

    pub fn load_chat(&self, key: &str, id: &str) -> Option<Chat> {
        let text = fs::read_to_string(self.chat_path(key, id)).ok()?;
        let v = Json::parse(&text).ok()?;
        let meta = ChatMeta {
            id: v.get("id")?.as_str()?.to_string(),
            title: v.get("title")?.as_str()?.to_string(),
            created: v.get("created")?.as_str()?.parse().unwrap_or(0),
            updated: v.get("updated")?.as_str()?.parse().unwrap_or(0),
        };
        let messages = v.get("messages")?.as_array()?.iter().filter_map(|m| Some(ChatMsg {
            role: m.get("role")?.as_str()?.to_string(),
            text: m.get("text")?.as_str()?.to_string(),
            kind: m.get("kind").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            model: m.get("model").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            reasoning: m.get("reasoning").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            images: m.get("images").and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0),
            credits: m.get("credits").and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0),
            turbo: m.get("turbo").and_then(|x| x.as_bool()).unwrap_or(false),
            ts: m.get("ts").and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0),
        })).collect();
        Some(Chat { meta, messages })
    }

    pub fn create_chat(&mut self, key: &str, title: &str) -> Chat {
        let now = now_secs();
        let id = hex(&entropy())[..16].to_string();
        let title = title.trim().chars().take(60).collect::<String>();
        let title = if title.is_empty() { "Cuộc trò chuyện mới".to_string() } else { title };
        let meta = ChatMeta { id: id.clone(), title, created: now, updated: now };
        let chat = Chat { meta: meta.clone(), messages: Vec::new() };
        let _ = self.save_chat(key, &chat);
        let mut list = self.list_chats(key);
        list.insert(0, meta);
        list.truncate(MAX_CHATS_PER_USER);
        let _ = self.save_index(key, &list);
        chat
    }

    /// Nối thêm một hoặc nhiều lượt vào cuộc trò chuyện; nếu `id` rỗng/tồn tại không rõ thì tạo mới.
    pub fn append_chat(&mut self, key: &str, id: &str, title_hint: &str, new_msgs: &[ChatMsg]) -> Option<Chat> {
        let mut chat = if id.is_empty() {
            self.create_chat(key, title_hint)
        } else {
            self.load_chat(key, id).unwrap_or_else(|| self.create_chat(key, title_hint))
        };
        let now = now_secs();
        for m in new_msgs {
            chat.messages.push(m.clone());
        }
        if chat.messages.len() > MAX_CHAT_MESSAGES {
            let drop = chat.messages.len() - MAX_CHAT_MESSAGES;
            chat.messages.drain(..drop);
        }
        chat.meta.updated = now;
        let _ = self.save_chat(key, &chat);
        let mut list = self.list_chats(key);
        if let Some(item) = list.iter_mut().find(|m| m.id == chat.meta.id) {
            item.updated = now;
            if new_msgs.iter().any(|m| m.role == "user") && chat.messages.len() <= 2 {
                item.title = chat.meta.title.clone();
            }
        } else {
            list.insert(0, chat.meta.clone());
        }
        list.sort_by(|a, b| b.updated.cmp(&a.updated));
        list.truncate(MAX_CHATS_PER_USER);
        let _ = self.save_index(key, &list);
        Some(chat)
    }

    pub fn delete_chat(&mut self, key: &str, id: &str) -> bool {
        let _ = fs::remove_file(self.chat_path(key, id));
        let mut list = self.list_chats(key);
        let before = list.len();
        list.retain(|m| m.id != id);
        if list.len() == before {
            return false;
        }
        let _ = self.save_index(key, &list);
        true
    }

    /// Lấy các cặp hỏi–đáp gần nhất của một cuộc trò chuyện để nạp lại vào bộ nhớ ngữ cảnh.
    pub fn recent_turns(&self, key: &str, id: &str, limit: usize) -> Vec<(String, String)> {
        let Some(chat) = self.load_chat(key, id) else { return Vec::new() };
        let mut turns: Vec<(String, String)> = Vec::new();
        let mut pending: Option<String> = None;
        for m in chat.messages {
            if m.role == "user" {
                pending = Some(m.text);
            } else if m.role == "bot" {
                if let Some(q) = pending.take() {
                    turns.push((q, m.text));
                }
            }
        }
        let skip = turns.len().saturating_sub(limit);
        turns.into_iter().skip(skip).collect()
    }

    /// Đường dẫn thư mục dữ liệu (dùng cho "--ai" / thông báo).
    pub fn dir_display(&self) -> String {
        self.dir.display().to_string()
    }
}

fn constant_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Ước lượng số "token" của câu trả lời AI để tính credit ảnh: mỗi từ tiếng Việt/Anh hoặc mỗi
/// chữ Hán là 1 token, tối thiểu 1. Credit ảnh = `2 × số token này`.
pub fn response_tokens(text: &str) -> u64 {
    crate::context::count_tokens(text).max(1) as u64
}

pub fn image_credits(response_text: &str) -> u64 {
    response_tokens(response_text).saturating_mul(2)
}

/* ---------- Kiểm thử ---------- */

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!("bamboo_acc_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        (Store::with_dir(dir.clone()), dir)
    }

    #[test]
    fn sha256_pbkdf2_va_ngay_dia_phuong_dung() {
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&hmac_sha256(b"key", b"The quick brown fox jumps over the lazy dog")),
            "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8");
        assert_eq!(hex(&pbkdf2_sha256(b"fireflystillbest", b"bamboo-admin-static-salt-v1", PBKDF2_ROUNDS)),
            ADMIN_PASSWORD_HASH);
        // 1970-01-01 00:00 UTC + 7h = 1970-01-01 (07:00)
        assert_eq!(local_day(0), "1970-01-01");
        assert_eq!(local_day(86400), "1970-01-02");
        assert_eq!(image_credits("Xin chào thế giới"), 8);
    }

    #[test]
    fn dang_ky_dang_nhap_va_han_muc_10000_credits_moi_ngay() {
        let (mut s, dir) = temp_store("auth");
        assert!(s.register("ab", "123456").is_err(), "tên quá ngắn bị từ chối");
        assert!(s.register("alice", "123").is_err(), "mật khẩu quá ngắn bị từ chối");
        let u = s.register("Alice", "matkhau123").unwrap();
        assert_eq!(u.key, "alice");
        assert_eq!(u.remaining(), DAILY_CREDITS);
        assert!(s.register("alice", "khac123456").is_err(), "trùng tên bị từ chối");
        assert!(s.login("Alice", "sai123456").is_err());
        let (_, token) = s.login("ALICE", "matkhau123").unwrap();
        assert_eq!(s.session_user(&token).unwrap().username, "Alice");
        let (used, rem) = s.charge("alice", 1200).unwrap();
        assert_eq!((used, rem), (1200, DAILY_CREDITS - 1200));
        assert!(s.session_user(&token).unwrap().remaining() == DAILY_CREDITS - 1200);
        s.logout(&token);
        assert!(s.session_user(&token).is_none());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn luu_lich_su_chat_theo_tung_tai_khoan_va_doc_lai_context() {
        let (mut s, dir) = temp_store("chats");
        s.register("user1", "matkhau1").unwrap();
        s.register("user2", "matkhau2").unwrap();
        let now = now_secs();
        let c = s.append_chat("user1", "", "Tôi tên là Nam", &[
            ChatMsg { role: "user".into(), text: "Tôi tên là Nam".into(), kind: "chat".into(), model: "bamboo-1".into(), reasoning: "medium".into(), images: 0, credits: 0, turbo: false, ts: now },
            ChatMsg { role: "bot".into(), text: "Chào Nam!".into(), kind: "chat".into(), model: "bamboo-1".into(), reasoning: "medium".into(), images: 0, credits: 0, turbo: false, ts: now },
        ]).unwrap();
        assert_eq!(s.list_chats("user1").len(), 1);
        assert!(s.list_chats("user2").is_empty(), "tài khoản khác không thấy lịch sử");
        let turns = s.recent_turns("user1", &c.meta.id, 5);
        assert_eq!(turns, vec![("Tôi tên là Nam".to_string(), "Chào Nam!".to_string())]);
        // Đọc lại sau khi mở lại cửa hàng (giả lập khởi động lại máy chủ).
        drop(s);
        let mut s2 = Store::with_dir(dir.clone());
        assert_eq!(s2.list_chats("user1").len(), 1);
        assert_eq!(s2.recent_turns("user1", &c.meta.id, 5).len(), 1);
        assert!(s2.delete_chat("user1", &c.meta.id));
        assert!(s2.list_chats("user1").is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn quan_tri_dang_nhap_tang_credit_va_vao_tai_khoan() {
        let (mut s, dir) = temp_store("admin");
        s.register("bob", "matkhau1").unwrap();
        assert!(s.admin_login("sai").is_err());
        let admin = s.admin_login("fireflystillbest").unwrap();
        assert!(s.admin_session(&admin));
        assert_eq!(s.all_users().len(), 1);
        let u = s.grant_credits("bob", 5000).unwrap();
        assert_eq!(u.bonus, 5000);
        assert_eq!(u.allowance(), DAILY_CREDITS + 5000);
        assert_eq!(u.remaining(), DAILY_CREDITS + 5000);
        s.charge("bob", 300).unwrap();
        let u = s.reset_today("bob").unwrap();
        assert_eq!(u.used, 0);
        assert_eq!(u.bonus, 5000);
        let user_token = s.impersonate("bob").unwrap();
        assert_eq!(s.session_user(&user_token).unwrap().username, "bob");
        s.admin_logout(&admin);
        assert!(!s.admin_session(&admin));
        let _ = fs::remove_dir_all(dir);
    }
}
