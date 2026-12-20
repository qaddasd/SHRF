//! Zero-dependency JSON parser and serializer shared across shrf-core binaries and tokenizer.
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        // Exact integer range representable in IEEE-754 f64 without loss (2^53 - 1).
        const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0;
        match self {
            Self::Num(n)
                if n.is_finite()
                    && n.fract() == 0.0
                    && *n >= 0.0
                    && *n <= MAX_EXACT_F64_INT
                    && (*n as u64) <= usize::MAX as u64 =>
            {
                Some(*n as usize)
            }
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0;
        match self {
            Self::Num(n)
                if n.is_finite()
                    && n.fract() == 0.0
                    && *n >= -MAX_EXACT_F64_INT
                    && *n <= MAX_EXACT_F64_INT =>
            {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
}

const MAX_JSON_DEPTH: usize = 128;

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse(&mut self) -> Result<JsonVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".into());
        }
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.i] {
            b'{' => {
                self.depth += 1;
                let res = self.parse_obj();
                self.depth -= 1;
                res
            }
            b'[' => {
                self.depth += 1;
                let res = self.parse_arr();
                self.depth -= 1;
                res
            }
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {c} at {}", self.i)),
        }
    }

    fn expect_bytes(&mut self, s: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(s) {
            self.i += s.len();
            Ok(())
        } else {
            Err("invalid literal".into())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("bad unicode escape".into());
        }
        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad utf8")?;
        let code = u16::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
        self.i += 4;
        Ok(code)
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.i += 1; // '"'
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        let mut code = self.parse_hex4()?;
                        loop {
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.i + 2 <= self.b.len()
                                    && self.b[self.i] == b'\\'
                                    && self.b[self.i + 1] == b'u'
                                {
                                    self.i += 2;
                                    let next = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&next) {
                                        let cp = 0x10000
                                            + (((u32::from(code) - 0xD800) << 10)
                                                | (u32::from(next) - 0xDC00));
                                        if let Some(ch) = char::from_u32(cp) {
                                            out.push(ch);
                                        }
                                        break;
                                    }
                                    // Lone high surrogate followed by non-low \uXXXX:
                                    // emit replacement char and process `next` without dropping it.
                                    out.push('\u{FFFD}');
                                    code = next;
                                    continue;
                                }
                                out.push('\u{FFFD}');
                                break;
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                out.push('\u{FFFD}');
                                break;
                            } else if let Some(ch) = char::from_u32(u32::from(code)) {
                                out.push(ch);
                                break;
                            } else {
                                out.push('\u{FFFD}');
                                break;
                            }
                        }
                    }
                    other => return Err(format!("invalid escape byte 0x{other:02x}")),
                }
            } else {
                let start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                let seg = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad utf8")?;
                out.push_str(seg);
            }
        }
        Err("unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.i += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad num")?;
        let n: f64 = s.parse().map_err(|_| format!("bad float {s}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number {s}"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse()?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut map = HashMap::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.b.get(self.i) != Some(&b'"') {
                return Err("expected object key".into());
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let val = self.parse()?;
            map.insert(key, val);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

pub fn parse_json(text: &[u8]) -> Result<JsonVal, String> {
    let mut p = JsonParser {
        b: text,
        i: 0,
        depth: 0,
    };
    let val = p.parse()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(format!("trailing garbage at byte {}", p.i));
    }
    Ok(val)
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parses_surrogate_pairs_and_escapes() {
        let v = parse_json(br#"{"emoji":"\uD83D\uDE00","text":"a\nb\"c\\d"}"#).unwrap();
        assert_eq!(v.get("emoji").and_then(JsonVal::as_str), Some("😀"));
        assert_eq!(v.get("text").and_then(JsonVal::as_str), Some("a\nb\"c\\d"));
        assert_eq!(json_escape("hi\n\"x\""), "\"hi\\n\\\"x\\\"\"");
    }

    #[test]
    fn json_rejects_excessive_nesting_without_stack_overflow() {
        let mut deeply_nested = vec![b'['; 512];
        deeply_nested.extend(vec![b']'; 512]);
        let err = parse_json(&deeply_nested).unwrap_err();
        assert!(err.contains("depth"));
    }

    #[test]
    fn json_rfc8259_strictness_and_surrogate_recovery() {
        assert!(parse_json(b"{} trailing").is_err());
        assert!(parse_json(b"1e309").is_err());
        let big = parse_json(b"1e300").unwrap();
        assert_eq!(big.as_usize(), None);
        assert_eq!(big.as_i64(), None);
        let flt = parse_json(b"1.9").unwrap();
        assert_eq!(flt.as_usize(), None);
        assert_eq!(flt.as_i64(), None);
        let sur = parse_json(br#""\uD83D\u0041""#).unwrap();
        assert_eq!(sur.as_str(), Some("\u{FFFD}A"));
        let sur2 = parse_json(br#""\uD83D\uD83D\uDE00""#).unwrap();
        assert_eq!(sur2.as_str(), Some("\u{FFFD}😀"));
        assert!(parse_json("\"\\\u{00e9}\"".as_bytes()).is_err());
    }
}
