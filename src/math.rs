//! Máy tính biểu thức: trả lời tức thời các câu hỏi tính toán bằng tiếng Việt.
//! Bộ phân tích cú pháp rơi xuống đệ quy (recursive descent) tự viết, không thư viện.

use crate::text::fold;

#[derive(Debug, Clone, Copy, PartialEq)]
enum PErr {
    Syntax,
    DivZero,
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Parser { b: s.as_bytes(), i: 0 }
    }

    fn skip(&mut self) {
        while self.i < self.b.len() && self.b[self.i] == b' ' {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.b.get(self.i).copied()
    }

    fn expr(&mut self) -> Result<f64, PErr> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.i += 1;
                    v += self.term()?;
                }
                Some(b'-') => {
                    self.i += 1;
                    v -= self.term()?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<f64, PErr> {
        let mut v = self.power()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.i += 1;
                    v *= self.power()?;
                }
                Some(b'/') => {
                    self.i += 1;
                    let d = self.power()?;
                    if d == 0.0 {
                        return Err(PErr::DivZero);
                    }
                    v /= d;
                }
                Some(b'%') => {
                    self.i += 1;
                    let d = self.power()?;
                    if d == 0.0 {
                        return Err(PErr::DivZero);
                    }
                    v %= d;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn power(&mut self) -> Result<f64, PErr> {
        let base = self.unary()?;
        if self.peek() == Some(b'^') {
            self.i += 1;
            let e = self.power()?;
            Ok(base.powf(e))
        } else {
            Ok(base)
        }
    }

    fn unary(&mut self) -> Result<f64, PErr> {
        match self.peek() {
            Some(b'-') => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some(b'+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<f64, PErr> {
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let v = self.expr()?;
                if self.peek() != Some(b')') {
                    return Err(PErr::Syntax);
                }
                self.i += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.i;
                let mut dots = 0;
                while self.i < self.b.len() && (self.b[self.i].is_ascii_digit() || self.b[self.i] == b'.') {
                    if self.b[self.i] == b'.' {
                        dots += 1;
                    }
                    self.i += 1;
                }
                if dots > 1 {
                    return Err(PErr::Syntax);
                }
                std::str::from_utf8(&self.b[start..self.i])
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or(PErr::Syntax)
            }
            _ => Err(PErr::Syntax),
        }
    }
}

fn eval_expr(s: &str) -> Result<f64, PErr> {
    let mut p = Parser::new(s);
    let v = p.expr()?;
    p.skip();
    if p.i != p.b.len() {
        return Err(PErr::Syntax);
    }
    if !v.is_finite() {
        return Err(PErr::Syntax);
    }
    Ok(v)
}

fn group_i64(n: i64) -> String {
    let neg = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push('.');
        }
        out.push(c);
    }
    if neg {
        format!("-{}", out)
    } else {
        out
    }
}

/// Định dạng số kiểu Việt Nam: 1.234.567 và 3,14.
pub fn fmt_num(x: f64) -> String {
    if !x.is_finite() {
        return "không xác định".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let ax = x.abs();
    if ax >= 1e15 || ax < 1e-6 {
        return format!("{:e}", x);
    }
    let r = (x * 1e6).round() / 1e6;
    if (r - r.round()).abs() < 1e-9 && r.abs() < 9e15 {
        return group_i64(r.round() as i64);
    }
    let s = format!("{:.6}", r);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.replace('.', ",")
}

fn num(s: &str) -> Option<f64> {
    let t = s.trim().replace(',', ".");
    if t.is_empty() {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn split_once_any<'a>(s: &'a str, pats: &[&str]) -> Option<(&'a str, &'a str)> {
    for p in pats {
        if let Some((a, b)) = s.split_once(p) {
            return Some((a, b));
        }
    }
    None
}

fn value_of(s: &str) -> Option<f64> {
    let t = s.trim();
    num(t).or_else(|| {
        let compact: String = t.chars().filter(|c| !c.is_whitespace()).collect();
        if compact.chars().all(|c| c.is_ascii_digit() || "+-*/^().,".contains(c)) && !compact.is_empty() {
            eval_expr(&compact.replace(',', ".")).ok()
        } else {
            None
        }
    })
}

fn sqrt_answer(v: f64, lang: crate::lang::Lang) -> String {
    if v < 0.0 {
        match lang {
            crate::lang::Lang::En => "Negative numbers have no real square root.".to_string(),
            crate::lang::Lang::Zh => "负数没有实数平方根。".to_string(),
            crate::lang::Lang::Vi => "Không có căn bậc hai thực của số âm.".to_string(),
        }
    } else {
        format!("√{} = {}", fmt_num(v), fmt_num(v.sqrt()))
    }
}

/// Chuẩn hoá phép toán dạng chữ của tiếng Anh / tiếng Trung về ký hiệu + - * /.
fn normalize_ops(raw: &str, lang: crate::lang::Lang) -> String {
    let mut t = raw.trim().to_lowercase();
    while t.ends_with('?') || t.ends_with('？') || t.ends_with('.') || t.ends_with('。') || t.ends_with('=') || t.ends_with('!') {
        t.pop();
    }
    t = t.trim().to_string();
    match lang {
        crate::lang::Lang::Vi => {}
        crate::lang::Lang::En => {
            for p in ["what is ", "what's ", "whats ", "calculate ", "compute ", "how much is ", "solve ", "evaluate "] {
                if let Some(r) = t.strip_prefix(p) {
                    t = r.trim().to_string();
                }
            }
            for tail in [" equals", " equal", " is equal to"] {
                if let Some(r) = t.strip_suffix(tail) {
                    t = r.trim().to_string();
                }
            }
            for (w, op) in [(" multiplied by ", " * "), (" divided by ", " / "), (" plus ", " + "), (" minus ", " - "), (" times ", " * ")] {
                t = t.replace(w, op);
            }
            let parts: Vec<&str> = t.split_whitespace().collect();
            let mut out: Vec<String> = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                let between_numbers = i > 0
                    && i + 1 < parts.len()
                    && !parts[i - 1].is_empty()
                    && !parts[i + 1].is_empty()
                    && parts[i - 1].chars().all(|c| c.is_ascii_digit())
                    && parts[i + 1].chars().all(|c| c.is_ascii_digit());
                if *p == "x" && between_numbers {
                    out.push("*".to_string());
                } else {
                    out.push(p.to_string());
                }
            }
            t = out.join(" ");
        }
        crate::lang::Lang::Zh => {
            for p in ["请问", "请计算", "计算", "算一下", "求"] {
                if let Some(r) = t.strip_prefix(p) {
                    t = r.trim().to_string();
                }
            }
            for tail in ["等于多少", "等于几", "是多少", "得多少", "等于", "是几"] {
                if let Some(r) = t.strip_suffix(tail) {
                    t = r.trim().to_string();
                }
            }
            for (w, op) in [("乘以", "*"), ("除以", "/"), ("加", "+"), ("减", "-"), ("乘", "*"), ("除", "/")] {
                t = t.replace(w, op);
            }
        }
    }
    t
}

/// Thử trả lời một câu hỏi tính toán. Trả None nếu không phải câu tính toán.
#[allow(dead_code)]
pub fn try_answer(raw: &str) -> Option<String> {
    try_answer_lang(raw, crate::lang::Lang::Vi)
}

/// Như `try_answer`, có chuẩn hoá phép toán dạng chữ tiếng Anh / tiếng Trung.
pub fn try_answer_lang(raw: &str, lang: crate::lang::Lang) -> Option<String> {
    let mut s = fold(&normalize_ops(raw, lang));
    s = s.trim().to_string();
    while s.ends_with('=') || s.ends_with('?') || s.ends_with('.') || s.ends_with('!') {
        s.pop();
    }
    s = s.trim().to_string();
    for tail in [" bang may", " bang bao nhieu", " la bao nhieu", " la may", " ket qua la gi", " ra bao nhieu", " nhe", " a"] {
        if let Some(t) = s.strip_suffix(tail) {
            s = t.trim().to_string();
        }
    }
    if s.is_empty() {
        return None;
    }

    // 1. "x phần trăm của y" / "x% của y"
    if let Some((x, y)) = split_once_any(&s, &[" phan tram cua ", "% cua "]) {
        if let (Some(a), Some(b)) = (value_of(x), value_of(y)) {
            return Some(format!("{}% của {} = {}", fmt_num(a), fmt_num(b), fmt_num(a * b / 100.0)));
        }
    }

    // 2. "x%" đứng một mình
    if let Some(rest) = s.strip_suffix('%') {
        if let Some(a) = value_of(rest) {
            return Some(format!("{}% = {}", fmt_num(a), fmt_num(a / 100.0)));
        }
    }

    // 3. căn bậc hai
    if let Some(rest) = s.strip_prefix("sqrt(").and_then(|r| r.strip_suffix(')')) {
        if let Some(v) = value_of(rest) {
            return Some(sqrt_answer(v, lang));
        }
    }
    for p in ["can bac hai cua ", "can bac 2 cua ", "can bac hai ", "can bac 2 ", "sqrt cua "] {
        if let Some(rest) = s.strip_prefix(p) {
            if let Some(v) = value_of(rest) {
                return Some(sqrt_answer(v, lang));
            }
        }
    }

    // 4. bình phương / lập phương
    let mut sq: Option<f64> = None;
    if let Some(rest) = s.strip_prefix("binh phuong cua ") {
        sq = value_of(rest);
    } else if let Some(rest) = s.strip_suffix(" binh phuong") {
        sq = value_of(rest);
    }
    if let Some(v) = sq {
        return Some(format!("{}² = {}", fmt_num(v), fmt_num(v * v)));
    }
    let mut cu: Option<f64> = None;
    if let Some(rest) = s.strip_prefix("lap phuong cua ") {
        cu = value_of(rest);
    } else if let Some(rest) = s.strip_suffix(" lap phuong") {
        cu = value_of(rest);
    }
    if let Some(v) = cu {
        return Some(format!("{}³ = {}", fmt_num(v), fmt_num(v * v * v)));
    }

    // 5. giai thừa
    let mut fac: Option<&str> = None;
    if let Some(rest) = s.strip_prefix("giai thua cua ") {
        fac = Some(rest);
    } else if let Some(rest) = s.strip_suffix(" giai thua") {
        fac = Some(rest);
    } else if let Some(rest) = s.strip_suffix('!') {
        fac = Some(rest);
    }
    if let Some(rest) = fac {
        if let Some(v) = value_of(rest) {
            if v >= 0.0 && v <= 20.0 && (v - v.round()).abs() < 1e-9 {
                let n = v.round() as u64;
                let mut r: u128 = 1;
                for k in 2..=n {
                    r *= k as u128;
                }
                return Some(format!("{}! = {}", n, group_i64(r as i64)));
            }
        }
    }

    // 6. trung bình cộng
    if let Some(rest) = s.strip_prefix("trung binh cong cua ") {
        let mut nums = Vec::new();
        let mut ok = true;
        for part in rest.split(" va ").flat_map(|p| p.split(" voi ")).flat_map(|p| p.split(',')) {
            match num(part) {
                Some(v) => nums.push(v),
                None if part.trim().is_empty() => {}
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && nums.len() >= 2 {
            let mean = nums.iter().sum::<f64>() / nums.len() as f64;
            let list: Vec<String> = nums.iter().map(|v| fmt_num(*v)).collect();
            return Some(format!("Trung bình cộng của {} = {}", list.join(", "), fmt_num(mean)));
        }
    }

    // 7. biểu thức số học (hỗ trợ cả từ khóa cộng/trừ/nhân/chia/mũ)
    let mut e = s.clone();
    for (w, op) in [(" cong ", " + "), (" tru ", " - "), (" nhan ", " * "), (" chia ", " / "), (" mu ", " ^ ")] {
        e = e.replace(w, op);
    }
    let compact: String = e.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    let has_digit = compact.chars().any(|c| c.is_ascii_digit());
    let has_op = compact.chars().any(|c| "+-*/^%".contains(c));
    let valid = compact.chars().all(|c| c.is_ascii_digit() || "+-*/^%().,".contains(c));
    if !has_digit || !has_op || !valid {
        return None;
    }
    // tránh nhầm ngày tháng kiểu 2/9/1945 với phép chia
    if compact.matches('/').count() >= 2 {
        return None;
    }
    let expr = compact.replace(',', ".");
    match eval_expr(&expr) {
        Ok(v) => Some(format!("{} = {}", e.trim(), fmt_num(v))),
        Err(PErr::DivZero) => Some(
            match lang {
                crate::lang::Lang::En => "Cannot divide by zero.".to_string(),
                crate::lang::Lang::Zh => "不能除以零。".to_string(),
                crate::lang::Lang::Vi => "Không thể chia cho 0.".to_string(),
            },
        ),
        Err(PErr::Syntax) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thu_tu_phep_tinh() {
        assert_eq!(try_answer("2 + 3 * 4").unwrap(), "2 + 3 * 4 = 14");
        assert_eq!(try_answer("(2 + 3) * 4").unwrap(), "(2 + 3) * 4 = 20");
        assert_eq!(try_answer("2 ^ 10").unwrap(), "2 ^ 10 = 1.024");
        assert_eq!(try_answer("-5 + 12").unwrap(), "-5 + 12 = 7");
        assert_eq!(try_answer("10 / 4").unwrap(), "10 / 4 = 2,5");
        assert_eq!(try_answer("7 % 3").unwrap(), "7 % 3 = 1");
    }

    #[test]
    fn cau_hoi_tieng_viet() {
        assert_eq!(try_answer("2 cộng 3 nhân 4 bằng mấy?").unwrap(), "2 + 3 * 4 = 14");
        assert_eq!(try_answer("10% của 200 là bao nhiêu").unwrap(), "10% của 200 = 20");
        assert_eq!(try_answer("căn bậc hai của 16").unwrap(), "√16 = 4");
        assert_eq!(try_answer("bình phương của 7").unwrap(), "7² = 49");
        assert_eq!(try_answer("5 giai thừa").unwrap(), "5! = 120");
        assert_eq!(try_answer("trung bình cộng của 2, 4, 6").unwrap(), "Trung bình cộng của 2, 4, 6 = 4");
        assert_eq!(try_answer("3,5 + 1,25").unwrap(), "3,5 + 1,25 = 4,75");
    }

    #[test]
    fn chia_cho_khong() {
        assert_eq!(try_answer("5 / 0").unwrap(), "Không thể chia cho 0.");
    }

    #[test]
    fn khong_phai_toan_thi_tra_none() {
        assert!(try_answer("thủ đô của việt nam là gì").is_none());
        assert!(try_answer("ngày 2/9/1945 là ngày gì").is_none());
        assert!(try_answer("").is_none());
        assert!(try_answer("năm 2026").is_none());
        assert!(try_answer("2 + ").is_none());
    }

    #[test]
    fn toan_tieng_anh_va_tieng_trung() {
        use crate::lang::Lang;
        assert_eq!(try_answer_lang("What is 3 plus 4?", Lang::En).unwrap(), "3 + 4 = 7");
        assert_eq!(try_answer_lang("what is 7 times 8", Lang::En).unwrap(), "7 * 8 = 56");
        assert_eq!(try_answer_lang("10 minus 4", Lang::En).unwrap(), "10 - 4 = 6");
        assert_eq!(try_answer_lang("20 divided by 4", Lang::En).unwrap(), "20 / 4 = 5");
        assert_eq!(try_answer_lang("calculate 3 x 4", Lang::En).unwrap(), "3 * 4 = 12");
        assert_eq!(try_answer_lang("5 / 0", Lang::En).unwrap(), "Cannot divide by zero.");
        assert_eq!(try_answer_lang("12乘以12等于多少", Lang::Zh).unwrap(), "12*12 = 144");
        assert_eq!(try_answer_lang("3加4等于几？", Lang::Zh).unwrap(), "3+4 = 7");
        assert_eq!(try_answer_lang("10减3等于多少", Lang::Zh).unwrap(), "10-3 = 7");
        assert_eq!(try_answer_lang("20除以4", Lang::Zh).unwrap(), "20/4 = 5");
        assert_eq!(try_answer_lang("5除以0", Lang::Zh).unwrap(), "不能除以零。");
        assert!(try_answer_lang("法国的首都是哪里", Lang::Zh).is_none());
        assert!(try_answer_lang("what is the capital of france", Lang::En).is_none());
    }
}
