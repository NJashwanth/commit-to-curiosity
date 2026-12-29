//! A small JSON reader and a runner for the NIST ACVP ML-KEM vectors.

use std::collections::BTreeMap;
use std::path::Path;

use crate::mlkem::{check_dk, check_ek, decaps, encaps_internal, keygen_internal};
use crate::params::Params;

/// A parsed JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    /// Field of an object.
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(k),
            _ => None,
        }
    }
    /// String contents.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    /// Array contents.
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    /// Boolean contents.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("JSON: {what} at byte {}", self.i))
    }
    fn lit(&mut self, w: &str, v: Json) -> Result<Json, String> {
        if self.s[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(v)
        } else {
            self.err("bad literal")
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.s.get(self.i) {
            None => self.err("unexpected end"),
            Some(b'{') => {
                self.i += 1;
                let mut m = BTreeMap::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(m));
                }
                loop {
                    self.ws();
                    let k = match self.value()? {
                        Json::Str(s) => s,
                        _ => return self.err("object key must be a string"),
                    };
                    self.ws();
                    if self.s.get(self.i) != Some(&b':') {
                        return self.err("expected ':'");
                    }
                    self.i += 1;
                    let v = self.value()?;
                    m.insert(k, v);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(m));
                        }
                        _ => return self.err("expected ',' or '}'"),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(a));
                        }
                        _ => return self.err("expected ',' or ']'"),
                    }
                }
            }
            Some(b'"') => {
                self.i += 1;
                let mut out = String::new();
                loop {
                    match self.s.get(self.i) {
                        None => return self.err("unterminated string"),
                        Some(b'"') => {
                            self.i += 1;
                            return Ok(Json::Str(out));
                        }
                        Some(b'\\') => {
                            let c = self.s.get(self.i + 1).copied();
                            self.i += 2;
                            match c {
                                Some(b'"') => out.push('"'),
                                Some(b'\\') => out.push('\\'),
                                Some(b'/') => out.push('/'),
                                Some(b'n') => out.push('\n'),
                                Some(b't') => out.push('\t'),
                                _ => return self.err("unsupported escape"),
                            }
                        }
                        Some(&c) => {
                            out.push(c as char);
                            self.i += 1;
                        }
                    }
                }
            }
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'n') => self.lit("null", Json::Null),
            Some(_) => {
                let st = self.i;
                while self.i < self.s.len() && b"+-.eE0123456789".contains(&self.s[self.i]) {
                    self.i += 1;
                }
                std::str::from_utf8(&self.s[st..self.i])
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .map(Json::Num)
                    .ok_or_else(|| format!("JSON: bad number at byte {st}"))
            }
        }
    }
}

/// Parse a JSON document.
pub fn parse(text: &str) -> Result<Json, String> {
    let mut p = Parser { s: text.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        return p.err("trailing data");
    }
    Ok(v)
}

/// Decode a hex string.
pub fn unhex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("hex string has odd length".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

/// Encode bytes as upper-case hex.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02X}")).collect()
}

/// Pass and fail counts for one (function, parameter set) pair.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub passed: usize,
    pub failed: usize,
}

/// Results keyed by (function, parameter set name).
pub type Report = BTreeMap<(String, String), Tally>;

fn arr32(v: &[u8]) -> Result<[u8; 32], String> {
    v.try_into().map_err(|_| "expected 32 bytes".to_string())
}

fn field(t: &Json, k: &str) -> Result<Vec<u8>, String> {
    unhex(t.get(k).and_then(Json::as_str).ok_or(format!("missing field {k}"))?)
}

/// Run one test case and say whether it matched.
fn run_case(func: &str, p: &Params, t: &Json) -> Result<bool, String> {
    Ok(match func {
        "keyGen" => {
            let (ek, dk) = keygen_internal(p, &arr32(&field(t, "d")?)?, &arr32(&field(t, "z")?)?);
            ek == field(t, "ek")? && dk == field(t, "dk")?
        }
        "encapsulation" => match encaps_internal(p, &field(t, "ek")?, &arr32(&field(t, "m")?)?) {
            Ok((k, c)) => k.to_vec() == field(t, "k")? && c == field(t, "c")?,
            Err(_) => false,
        },
        "decapsulation" => match decaps(p, &field(t, "dk")?, &field(t, "c")?) {
            Ok(k) => k.to_vec() == field(t, "k")?,
            Err(_) => false,
        },
        "encapsulationKeyCheck" => {
            let want = t.get("testPassed").and_then(Json::as_bool).ok_or("missing testPassed")?;
            check_ek(p, &field(t, "ek")?).is_ok() == want
        }
        "decapsulationKeyCheck" => {
            let want = t.get("testPassed").and_then(Json::as_bool).ok_or("missing testPassed")?;
            check_dk(p, &field(t, "dk")?).is_ok() == want
        }
        other => return Err(format!("unknown function {other}")),
    })
}

/// Run every test group of one ACVP file (a keyGen or encapDecap
/// internalProjection, which carries the expected answers).
pub fn run_file(text: &str, report: &mut Report) -> Result<(), String> {
    let doc = parse(text)?;
    let mode = doc.get("mode").and_then(Json::as_str).ok_or("missing mode")?.to_string();
    for g in doc.get("testGroups").and_then(Json::as_arr).ok_or("missing testGroups")? {
        let ps = g.get("parameterSet").and_then(Json::as_str).ok_or("missing parameterSet")?;
        let p = Params::from_name(ps).ok_or(format!("unknown parameter set {ps}"))?;
        let func = match g.get("function").and_then(Json::as_str) {
            Some(f) => f.to_string(),
            None => mode.clone(),
        };
        let tally = report.entry((func.clone(), p.name.to_string())).or_default();
        for t in g.get("tests").and_then(Json::as_arr).ok_or("missing tests")? {
            if run_case(&func, &p, t)? {
                tally.passed += 1;
            } else {
                tally.failed += 1;
            }
        }
    }
    Ok(())
}

/// Run every `*.json` file in a directory.
pub fn run_dir(dir: &Path) -> Result<Report, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("no .json vector files in {}", dir.display()));
    }
    let mut report = Report::new();
    for f in files {
        let text = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        run_file(&text, &mut report).map_err(|e| format!("{}: {e}", f.display()))?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_usual_shapes() {
        let v = parse(r#" { "a": [1, -2.5e1, true, false, null], "b": "x\"y\\z\/\n\t", "c": {}, "d": [] } "#).unwrap();
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[1], Json::Num(-25.0));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[2].as_bool(), Some(true));
        assert_eq!(v.get("b").unwrap().as_str(), Some("x\"y\\z/\n\t"));
        assert_eq!(v.get("c"), Some(&Json::Obj(BTreeMap::new())));
        assert_eq!(v.get("d"), Some(&Json::Arr(vec![])));
        assert_eq!(Json::Null.get("x"), None);
        assert_eq!(Json::Null.as_str(), None);
        assert_eq!(Json::Null.as_arr(), None);
        assert_eq!(Json::Null.as_bool(), None);
    }

    #[test]
    fn rejects_broken_json() {
        for bad in ["", "{", "[1,", "[1 2]", "{\"a\" 1}", "{1:2}", "{\"a\":1 \"b\":2}", "\"abc", "tru", "\"\\u0041\"", "-", "1 2"] {
            assert!(parse(bad).is_err(), "{bad:?} should fail");
        }
    }

    #[test]
    fn hex_round_trip() {
        assert_eq!(unhex("00ff7A").unwrap(), vec![0, 255, 122]);
        assert_eq!(hex(&[0, 255, 122]), "00FF7A");
        assert!(unhex("abc").is_err());
        assert!(unhex("zz").is_err());
    }

    #[test]
    fn runner_reports_errors() {
        let mut r = Report::new();
        assert!(run_file("{}", &mut r).is_err());
        assert!(run_file(r#"{"mode":"keyGen"}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"keyGen","testGroups":[{"parameterSet":"ML-KEM-9","tests":[]}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"keyGen","testGroups":[{"parameterSet":"ML-KEM-512"}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"x","testGroups":[{"parameterSet":"ML-KEM-512","tests":[{}]}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"keyGen","testGroups":[{"parameterSet":"ML-KEM-512","tests":[{"d":"00"}]}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"keyGen","testGroups":[{"parameterSet":"ML-KEM-512","tests":[{}]}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"m","testGroups":[{"parameterSet":"512","function":"encapsulationKeyCheck","tests":[{"ek":"00"}]}]}"#, &mut r).is_err());
        assert!(run_file(r#"{"mode":"m","testGroups":[{"parameterSet":"512","function":"decapsulationKeyCheck","tests":[{"dk":"00"}]}]}"#, &mut r).is_err());
        assert!(run_dir(Path::new("/nonexistent-tiny-kyber")).is_err());
        assert!(run_dir(Path::new("src")).is_err());
    }

    #[test]
    fn wrong_answers_count_as_failures() {
        let mut r = Report::new();
        let doc = r#"{"mode":"m","testGroups":[
          {"parameterSet":"512","function":"encapsulation","tests":[{"ek":"00","m":"0000000000000000000000000000000000000000000000000000000000000000","k":"00","c":"00"}]},
          {"parameterSet":"512","function":"decapsulation","tests":[{"dk":"00","c":"00","k":"00"}]},
          {"parameterSet":"512","function":"encapsulationKeyCheck","tests":[{"ek":"00","testPassed":true}]}
        ]}"#;
        run_file(doc, &mut r).unwrap();
        for t in r.values() {
            assert_eq!(*t, Tally { passed: 0, failed: 1 });
        }
    }
}
