//! Bộ đọc/ghi JSON tối giản bằng thư viện chuẩn (không crate) — dùng cho phản hồi có
//! `tool_calls` của LLM, cấu hình MCP và giao thức JSON-RPC qua stdio.
//!
//! Chỉ hỗ trợ đúng tập JSON cần dùng: null, bool, số (f64), chuỗi (kể cả \uXXXX và cặp
//! surrogate), mảng, đối tượng. Không giữ thứ tự khoá ngoài thứ tự xuất hiện.

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Đọc một giá trị JSON từ chuỗi; báo lỗi kèm vị trí ký tự nếu sai cú pháp.
    pub fn parse(input: &str) -> Result<Json, String> {
        let mut p = Parser { chars: input.chars().collect(), pos: 0, depth: 0 };
        p.skip_ws();
        let v = p.value()?;
        p.skip_ws();
        if p.pos != p.chars.len() {
            return Err(format!("JSON: còn ký tự thừa ở vị trí {}", p.pos));
        }
        Ok(v)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn at(&self, index: usize) -> Option<&Json> {
        match self {
            Json::Arr(items) => items.get(index),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(items) => Some(items),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Xuất JSON gọn (không khoảng trắng) — dùng để gửi JSON-RPC hoặc ghép body yêu cầu.
    pub fn stringify(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(n) => {
                if n.is_finite() {
                    if *n == n.trunc() && n.abs() < 1e15 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{}", n));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Json::Str(s) => out.push_str(&quote(s)),
            Json::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&quote(k));
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Bọc chuỗi thành chuỗi JSON có dấu ngoặc kép và thoát ký tự đúng chuẩn.
pub fn quote(s: &str) -> String {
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

struct Parser {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
}

impl Parser {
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

    fn expect(&mut self, c: char) -> Result<(), String> {
        if self.next() == Some(c) {
            Ok(())
        } else {
            Err(format!("JSON: thiếu '{}' ở vị trí {}", c, self.pos))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        if self.depth > 64 {
            return Err("JSON: lồng quá sâu".to_string());
        }
        self.skip_ws();
        match self.peek() {
            Some('{') => self.object(),
            Some('[') => self.array(),
            Some('"') => Ok(Json::Str(self.string()?)),
            Some('t') => self.literal("true", Json::Bool(true)),
            Some('f') => self.literal("false", Json::Bool(false)),
            Some('n') => self.literal("null", Json::Null),
            Some(c) if c == '-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("JSON: giá trị không hợp lệ ở vị trí {}", self.pos)),
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json, String> {
        for expected in word.chars() {
            if self.next() != Some(expected) {
                return Err(format!("JSON: literal '{}' không hợp lệ ở vị trí {}", word, self.pos));
            }
        }
        Ok(value)
    }

    fn object(&mut self) -> Result<Json, String> {
        self.expect('{')?;
        self.depth += 1;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(':')?;
            let value = self.value()?;
            pairs.push((key, value));
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some('}') => break,
                _ => return Err(format!("JSON: thiếu ',' hoặc '}}' ở vị trí {}", self.pos)),
            }
        }
        self.depth -= 1;
        Ok(Json::Obj(pairs))
    }

    fn array(&mut self) -> Result<Json, String> {
        self.expect('[')?;
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Arr(items));
        }
        loop {
            let value = self.value()?;
            items.push(value);
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some(']') => break,
                _ => return Err(format!("JSON: thiếu ',' hoặc ']' ở vị trí {}", self.pos)),
            }
        }
        self.depth -= 1;
        Ok(Json::Arr(items))
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.next() {
                None => return Err("JSON: chuỗi chưa đóng".to_string()),
                Some('"') => return Ok(out),
                Some('\\') => match self.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('b') => out.push('\u{0008}'),
                    Some('f') => out.push('\u{000C}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let high = self.hex4()?;
                        let code = if (0xD800..=0xDBFF).contains(&high) {
                            if self.next() != Some('\\') || self.next() != Some('u') {
                                return Err("JSON: thiếu nửa sau của cặp surrogate".to_string());
                            }
                            let low = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("JSON: surrogate thấp không hợp lệ".to_string());
                            }
                            0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
                        } else {
                            high
                        };
                        out.push(char::from_u32(code).ok_or_else(|| "JSON: mã ký tự không hợp lệ".to_string())?);
                    }
                    _ => return Err("JSON: dấu thoát lạ trong chuỗi".to_string()),
                },
                Some(c) if (c as u32) < 0x20 => return Err("JSON: ký tự điều khiển chưa thoát trong chuỗi".to_string()),
                Some(c) => out.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..4 {
            let c = self.next().ok_or_else(|| "JSON: mã \\u bị cụt".to_string())?;
            let d = c.to_digit(16).ok_or_else(|| "JSON: mã \\u sai định dạng".to_string())?;
            value = value * 16 + d;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-')) {
            self.pos += 1;
        }
        let raw: String = self.chars[start..self.pos].iter().collect();
        raw.parse::<f64>().map(Json::Num).map_err(|_| format!("JSON: số không hợp lệ '{}'", raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_ghi_doi_tuong_long_nhau() {
        let src = r#"{"model":"kilo-auto/small","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"bamboo__gio","arguments":"{\"x\":1}"}}]},"finish_reason":"tool_calls"}],"usage":{"total_tokens":12.5}}"#;
        let v = Json::parse(src).unwrap();
        assert_eq!(v.get("model").and_then(|m| m.as_str()), Some("kilo-auto/small"));
        let msg = v.get("choices").and_then(|c| c.at(0)).and_then(|c| c.get("message")).unwrap();
        assert!(msg.get("content").unwrap().is_null());
        let call = msg.get("tool_calls").and_then(|t| t.at(0)).unwrap();
        assert_eq!(call.get("id").and_then(|x| x.as_str()), Some("call_1"));
        assert_eq!(call.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()), Some("bamboo__gio"));
        // arguments là chuỗi JSON lồng bên trong — đọc lại được.
        let args = call.get("function").and_then(|f| f.get("arguments")).and_then(|x| x.as_str()).unwrap();
        assert_eq!(Json::parse(args).unwrap().get("x"), Some(&Json::Num(1.0)));
        // Xuất rồi đọc lại phải bằng nhau.
        let again = Json::parse(&v.stringify()).unwrap();
        assert_eq!(v, again);
    }

    #[test]
    fn thoat_ky_tu_va_unicode() {
        let v = Json::parse(r#"{"s":"dòng 1\n\"trích\" \\ \u0041 \u1ee7 \ud83d\ude00","ok":true,"n":null}"#).unwrap();
        assert_eq!(v.get("s").and_then(|s| s.as_str()), Some("dòng 1\n\"trích\" \\ A ủ 😀"));
        assert_eq!(v.get("ok").and_then(|b| b.as_bool()), Some(true));
        assert!(v.get("n").unwrap().is_null());
        assert_eq!(quote("a\"b\nc"), "\"a\\\"b\\nc\"");
        assert_eq!(Json::parse(r#"[1, -2.5, 3e2, true, false, null]"#).unwrap().as_array().unwrap().len(), 6);
    }

    #[test]
    fn tu_choi_json_hong_va_qua_sau() {
        assert!(Json::parse("").is_err());
        assert!(Json::parse("{").is_err());
        assert!(Json::parse(r#"{"a":}"#).is_err());
        assert!(Json::parse(r#"{"a":1,}"#).is_err());
        assert!(Json::parse(r#"{"a":"x"#).is_err());
        assert!(Json::parse(r#"{"a":1} thừa"#).is_err());
        let deep = format!("{}1{}", "[".repeat(80), "]".repeat(80));
        assert!(Json::parse(&deep).is_err());
    }
}
