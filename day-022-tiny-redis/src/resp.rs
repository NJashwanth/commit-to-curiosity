//! RESP2 protocol: values, an incremental parser and a serializer.
//!
//! The parser never consumes input unless a whole frame is available, so a
//! caller can keep appending socket reads to one buffer and call it again.

use std::fmt;

/// Largest bulk string accepted, matching Redis' default `proto-max-bulk-len`.
pub const MAX_BULK_LEN: i64 = 512 * 1024 * 1024;
/// Largest number of elements accepted in one array.
pub const MAX_ARRAY_LEN: i64 = 1024 * 1024;
/// Longest inline command or header line accepted without a terminator.
pub const MAX_LINE_LEN: usize = 64 * 1024;
/// Deepest array nesting accepted, so hostile input cannot overflow the stack.
pub const MAX_DEPTH: usize = 32;

/// One RESP2 value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Simple(String),
    Error(String),
    Integer(i64),
    Bulk(Vec<u8>),
    /// The null bulk string, `$-1\r\n`.
    Null,
    Array(Vec<Value>),
    /// The null array, `*-1\r\n`.
    NullArray,
}

impl Value {
    pub fn ok() -> Value {
        Value::Simple("OK".to_string())
    }

    pub fn error(msg: impl Into<String>) -> Value {
        Value::Error(msg.into())
    }

    pub fn bulk(data: impl Into<Vec<u8>>) -> Value {
        Value::Bulk(data.into())
    }

    pub fn is_error(&self) -> bool {
        matches!(self, Value::Error(_))
    }

    /// Appends the wire form of this value to `out`.
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Value::Simple(s) => {
                out.push(b'+');
                out.extend_from_slice(s.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            Value::Error(s) => {
                out.push(b'-');
                out.extend_from_slice(s.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            Value::Integer(n) => {
                out.push(b':');
                out.extend_from_slice(n.to_string().as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            Value::Bulk(data) => {
                out.push(b'$');
                out.extend_from_slice(data.len().to_string().as_bytes());
                out.extend_from_slice(b"\r\n");
                out.extend_from_slice(data);
                out.extend_from_slice(b"\r\n");
            }
            Value::Null => out.extend_from_slice(b"$-1\r\n"),
            Value::Array(items) => {
                out.push(b'*');
                out.extend_from_slice(items.len().to_string().as_bytes());
                out.extend_from_slice(b"\r\n");
                for item in items {
                    item.encode(out);
                }
            }
            Value::NullArray => out.extend_from_slice(b"*-1\r\n"),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode(&mut out);
        out
    }
}

/// Input that can never become a valid frame. The connection reports it to the
/// client and closes, because the stream can no longer be resynchronised.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError(pub String);

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProtocolError {}

fn protocol_error(msg: impl Into<String>) -> ProtocolError {
    ProtocolError(msg.into())
}

/// Result of an incremental parse: `Ok(None)` means more bytes are needed.
pub type ParseResult<T> = Result<Option<(T, usize)>, ProtocolError>;

/// Finds the end of the line starting at `from`. Returns the index of `\r`.
fn find_crlf(buf: &[u8], from: usize) -> Option<usize> {
    buf.get(from..)?
        .windows(2)
        .position(|w| w == b"\r\n")
        .map(|p| p + from)
}

/// Reads a header line (without the type byte) and returns it with the index
/// just past the terminator.
fn read_line(buf: &[u8], from: usize) -> Result<Option<(&[u8], usize)>, ProtocolError> {
    match find_crlf(buf, from) {
        Some(end) => Ok(Some((&buf[from..end], end + 2))),
        None => {
            if buf.len() - from > MAX_LINE_LEN {
                Err(protocol_error("too big inline request"))
            } else {
                Ok(None)
            }
        }
    }
}

fn parse_len(line: &[u8], what: &str) -> Result<i64, ProtocolError> {
    std::str::from_utf8(line)
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .ok_or_else(|| protocol_error(format!("invalid {what} length")))
}

/// Parses one RESP value from the front of `buf`.
///
/// Returns the value and the number of bytes it occupied, or `Ok(None)` if the
/// frame is incomplete.
pub fn parse(buf: &[u8]) -> ParseResult<Value> {
    parse_at(buf, 0, 0)
}

fn parse_at(buf: &[u8], pos: usize, depth: usize) -> ParseResult<Value> {
    if depth > MAX_DEPTH {
        return Err(protocol_error("nesting too deep"));
    }
    let Some(&kind) = buf.get(pos) else {
        return Ok(None);
    };
    let body = pos + 1;
    match kind {
        b'+' | b'-' => {
            let Some((line, next)) = read_line(buf, body)? else {
                return Ok(None);
            };
            let text = String::from_utf8_lossy(line).into_owned();
            let value = if kind == b'+' {
                Value::Simple(text)
            } else {
                Value::Error(text)
            };
            Ok(Some((value, next)))
        }
        b':' => {
            let Some((line, next)) = read_line(buf, body)? else {
                return Ok(None);
            };
            let n = parse_len(line, "integer")?;
            Ok(Some((Value::Integer(n), next)))
        }
        b'$' => {
            let Some((line, next)) = read_line(buf, body)? else {
                return Ok(None);
            };
            let len = parse_len(line, "bulk")?;
            if len == -1 {
                return Ok(Some((Value::Null, next)));
            }
            if !(0..=MAX_BULK_LEN).contains(&len) {
                return Err(protocol_error("invalid bulk length"));
            }
            let len = len as usize;
            let end = next + len;
            if buf.len() < end + 2 {
                return Ok(None);
            }
            if &buf[end..end + 2] != b"\r\n" {
                return Err(protocol_error("bulk string is not terminated by CRLF"));
            }
            Ok(Some((Value::Bulk(buf[next..end].to_vec()), end + 2)))
        }
        b'*' => {
            let Some((line, mut next)) = read_line(buf, body)? else {
                return Ok(None);
            };
            let len = parse_len(line, "multibulk")?;
            if len == -1 {
                return Ok(Some((Value::NullArray, next)));
            }
            if !(0..=MAX_ARRAY_LEN).contains(&len) {
                return Err(protocol_error("invalid multibulk length"));
            }
            let mut items = Vec::with_capacity((len as usize).min(1024));
            for _ in 0..len {
                match parse_at(buf, next, depth + 1)? {
                    Some((item, after)) => {
                        items.push(item);
                        next = after;
                    }
                    None => return Ok(None),
                }
            }
            Ok(Some((Value::Array(items), next)))
        }
        other => Err(protocol_error(format!(
            "unknown type byte '{}'",
            (other as char).escape_default()
        ))),
    }
}

/// Parses one client request into its arguments.
///
/// Requests are normally arrays of bulk strings. Like Redis, a line that does
/// not start with `*` is treated as an inline command (`SET a 1\r\n`), which is
/// handy for telnet and netcat. An empty request yields an empty argument list.
pub fn parse_request(buf: &[u8]) -> ParseResult<Vec<Vec<u8>>> {
    match buf.first() {
        None => Ok(None),
        Some(b'*') => parse_command_array(buf),
        Some(_) => parse_inline(buf),
    }
}

fn parse_command_array(buf: &[u8]) -> ParseResult<Vec<Vec<u8>>> {
    let Some((line, mut next)) = read_line(buf, 1)? else {
        return Ok(None);
    };
    let len = parse_len(line, "multibulk")?;
    if len <= 0 {
        // `*0` and `*-1` are valid but carry no command; Redis ignores them.
        if len < -1 {
            return Err(protocol_error("invalid multibulk length"));
        }
        return Ok(Some((Vec::new(), next)));
    }
    if len > MAX_ARRAY_LEN {
        return Err(protocol_error("invalid multibulk length"));
    }
    let mut args = Vec::with_capacity((len as usize).min(1024));
    for _ in 0..len {
        match buf.get(next) {
            None => return Ok(None),
            Some(b'$') => {}
            Some(&other) => {
                return Err(protocol_error(format!(
                    "expected '$', got '{}'",
                    (other as char).escape_default()
                )))
            }
        }
        let Some((line, after_header)) = read_line(buf, next + 1)? else {
            return Ok(None);
        };
        let blen = parse_len(line, "bulk")?;
        if !(0..=MAX_BULK_LEN).contains(&blen) {
            return Err(protocol_error("invalid bulk length"));
        }
        let end = after_header + blen as usize;
        if buf.len() < end + 2 {
            return Ok(None);
        }
        if &buf[end..end + 2] != b"\r\n" {
            return Err(protocol_error("bulk string is not terminated by CRLF"));
        }
        args.push(buf[after_header..end].to_vec());
        next = end + 2;
    }
    Ok(Some((args, next)))
}

fn parse_inline(buf: &[u8]) -> ParseResult<Vec<Vec<u8>>> {
    let Some(nl) = buf.iter().position(|&b| b == b'\n') else {
        if buf.len() > MAX_LINE_LEN {
            return Err(protocol_error("too big inline request"));
        }
        return Ok(None);
    };
    let mut line = &buf[..nl];
    if line.last() == Some(&b'\r') {
        line = &line[..line.len() - 1];
    }
    let args = split_inline(line)?;
    Ok(Some((args, nl + 1)))
}

/// Splits an inline command on whitespace, honouring "double" and 'single'
/// quotes with backslash escapes inside double quotes.
fn split_inline(line: &[u8]) -> Result<Vec<Vec<u8>>, ProtocolError> {
    let mut args = Vec::new();
    let mut i = 0;
    while i < line.len() {
        while i < line.len() && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= line.len() {
            break;
        }
        let mut arg = Vec::new();
        match line[i] {
            b'"' => {
                i += 1;
                loop {
                    match line.get(i) {
                        None => return Err(protocol_error("unbalanced quotes in request")),
                        Some(b'"') => {
                            i += 1;
                            break;
                        }
                        Some(b'\\') if i + 1 < line.len() => {
                            i += 1;
                            arg.push(match line[i] {
                                b'n' => b'\n',
                                b'r' => b'\r',
                                b't' => b'\t',
                                other => other,
                            });
                            i += 1;
                        }
                        Some(&b) => {
                            arg.push(b);
                            i += 1;
                        }
                    }
                }
            }
            b'\'' => {
                i += 1;
                loop {
                    match line.get(i) {
                        None => return Err(protocol_error("unbalanced quotes in request")),
                        Some(b'\'') => {
                            i += 1;
                            break;
                        }
                        Some(&b) => {
                            arg.push(b);
                            i += 1;
                        }
                    }
                }
            }
            _ => {
                while i < line.len() && !line[i].is_ascii_whitespace() {
                    arg.push(line[i]);
                    i += 1;
                }
            }
        }
        args.push(arg);
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(input: &[u8]) -> (Value, usize) {
        parse(input).unwrap().expect("complete frame")
    }

    fn bulk(s: &str) -> Value {
        Value::Bulk(s.as_bytes().to_vec())
    }

    #[test]
    fn parses_simple_string() {
        assert_eq!(parsed(b"+OK\r\n"), (Value::Simple("OK".into()), 5));
    }

    #[test]
    fn parses_error() {
        assert_eq!(
            parsed(b"-ERR boom\r\n"),
            (Value::Error("ERR boom".into()), 11)
        );
    }

    #[test]
    fn parses_integers() {
        assert_eq!(parsed(b":42\r\n"), (Value::Integer(42), 5));
        assert_eq!(parsed(b":-7\r\n"), (Value::Integer(-7), 5));
        assert_eq!(parsed(b":0\r\n"), (Value::Integer(0), 4));
    }

    #[test]
    fn parses_bulk_strings() {
        assert_eq!(parsed(b"$5\r\nhello\r\n"), (bulk("hello"), 11));
        assert_eq!(parsed(b"$0\r\n\r\n"), (bulk(""), 6));
        // Binary safe: embedded CRLF and NUL bytes.
        assert_eq!(
            parsed(b"$6\r\na\r\nb\0c\r\n"),
            (Value::Bulk(b"a\r\nb\0c".to_vec()), 12)
        );
    }

    #[test]
    fn parses_nulls() {
        assert_eq!(parsed(b"$-1\r\n"), (Value::Null, 5));
        assert_eq!(parsed(b"*-1\r\n"), (Value::NullArray, 5));
    }

    #[test]
    fn parses_arrays() {
        assert_eq!(parsed(b"*0\r\n"), (Value::Array(vec![]), 4));
        let (v, used) = parsed(b"*2\r\n$3\r\nfoo\r\n:1\r\n");
        assert_eq!(v, Value::Array(vec![bulk("foo"), Value::Integer(1)]));
        assert_eq!(used, 17);
    }

    #[test]
    fn parses_nested_arrays() {
        let input = b"*3\r\n*2\r\n:1\r\n:2\r\n*0\r\n*2\r\n+a\r\n$-1\r\n";
        let (v, used) = parsed(input);
        assert_eq!(used, input.len());
        assert_eq!(
            v,
            Value::Array(vec![
                Value::Array(vec![Value::Integer(1), Value::Integer(2)]),
                Value::Array(vec![]),
                Value::Array(vec![Value::Simple("a".into()), Value::Null]),
            ])
        );
    }

    #[test]
    fn only_consumes_the_first_frame() {
        let (v, used) = parsed(b"+A\r\n+B\r\n");
        assert_eq!(v, Value::Simple("A".into()));
        assert_eq!(used, 4);
    }

    #[test]
    fn empty_input_needs_more() {
        assert_eq!(parse(b"").unwrap(), None);
    }

    #[test]
    fn partial_frames_need_more_at_every_split_point() {
        let full: &[u8] = b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n*2\r\n:1\r\n+x\r\n";
        let (expected, total) = parsed(full);
        assert_eq!(total, full.len());
        for cut in 0..full.len() {
            assert_eq!(parse(&full[..cut]).unwrap(), None, "cut at {cut}");
        }
        assert_eq!(parse(full).unwrap(), Some((expected, total)));
    }

    #[test]
    fn frames_split_across_reads_reassemble() {
        let mut buf = Vec::new();
        let mut got = Vec::new();
        for chunk in [
            &b"*2\r\n$4\r\nEC"[..],
            b"HO\r\n$2\r",
            b"\nhi\r\n+PO",
            b"NG\r\n",
        ] {
            buf.extend_from_slice(chunk);
            while let Some((v, used)) = parse(&buf).unwrap() {
                buf.drain(..used);
                got.push(v);
            }
        }
        assert_eq!(
            got,
            vec![
                Value::Array(vec![bulk("ECHO"), bulk("hi")]),
                Value::Simple("PONG".into())
            ]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn lone_carriage_return_is_not_a_terminator() {
        assert_eq!(
            parse(b"+a\rb\r\n").unwrap().unwrap().0,
            Value::Simple("a\rb".into())
        );
        assert_eq!(parse(b"+abc\r").unwrap(), None);
    }

    #[test]
    fn rejects_unknown_type_byte() {
        let e = parse(b"?what\r\n").unwrap_err();
        assert!(e.0.contains("unknown type byte"));
    }

    #[test]
    fn rejects_bad_lengths() {
        assert!(parse(b"$abc\r\n").is_err());
        assert!(parse(b"$-2\r\n").is_err());
        assert!(parse(b"$536870913\r\n").is_err());
        assert!(parse(b"*-2\r\n").is_err());
        assert!(parse(b"*1048577\r\n").is_err());
        assert!(parse(b":12x\r\n").is_err());
        assert!(parse(b":\r\n").is_err());
    }

    #[test]
    fn rejects_unterminated_bulk() {
        let e = parse(b"$3\r\nabcXY").unwrap_err();
        assert!(e.0.contains("CRLF"));
    }

    #[test]
    fn rejects_runaway_nesting() {
        let deep = b"*1\r\n".repeat(MAX_DEPTH + 5);
        assert!(parse(&deep).unwrap_err().0.contains("nesting"));
    }

    #[test]
    fn rejects_overlong_header_line() {
        let mut huge = vec![b'+'];
        huge.extend(std::iter::repeat_n(b'a', MAX_LINE_LEN + 10));
        assert!(parse(&huge).is_err());
    }

    #[test]
    fn encodes_every_type() {
        let cases: Vec<(Value, &[u8])> = vec![
            (Value::Simple("OK".into()), b"+OK\r\n"),
            (Value::Error("ERR x".into()), b"-ERR x\r\n"),
            (Value::Integer(-12), b":-12\r\n"),
            (Value::Bulk(b"hi".to_vec()), b"$2\r\nhi\r\n"),
            (Value::Bulk(vec![]), b"$0\r\n\r\n"),
            (Value::Null, b"$-1\r\n"),
            (Value::NullArray, b"*-1\r\n"),
            (
                Value::Array(vec![Value::Integer(1), Value::Array(vec![Value::Null])]),
                b"*2\r\n:1\r\n*1\r\n$-1\r\n",
            ),
        ];
        for (value, wire) in cases {
            assert_eq!(value.to_bytes(), wire);
            assert_eq!(parse(wire).unwrap().unwrap().0, value, "roundtrip");
        }
    }

    #[test]
    fn helpers_build_expected_values() {
        assert_eq!(Value::ok(), Value::Simple("OK".into()));
        assert!(Value::error("ERR x").is_error());
        assert!(!Value::ok().is_error());
        assert_eq!(Value::bulk("a"), Value::Bulk(b"a".to_vec()));
    }

    #[test]
    fn request_array_of_bulks() {
        let (args, used) = parse_request(b"*2\r\n$3\r\nGET\r\n$1\r\nk\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(args, vec![b"GET".to_vec(), b"k".to_vec()]);
        assert_eq!(used, 20);
    }

    #[test]
    fn request_partial_and_empty() {
        assert_eq!(parse_request(b"").unwrap(), None);
        assert_eq!(parse_request(b"*2\r\n$3\r\nGE").unwrap(), None);
        assert_eq!(parse_request(b"*2\r\n$3\r\nGET\r\n").unwrap(), None);
        assert_eq!(parse_request(b"*2\r").unwrap(), None);
        assert_eq!(parse_request(b"*0\r\n").unwrap().unwrap(), (vec![], 4));
        assert_eq!(parse_request(b"*-1\r\n").unwrap().unwrap(), (vec![], 5));
    }

    #[test]
    fn request_errors() {
        assert!(parse_request(b"*1\r\n:5\r\n")
            .unwrap_err()
            .0
            .contains("expected '$'"));
        assert!(parse_request(b"*x\r\n").is_err());
        assert!(parse_request(b"*-5\r\n").is_err());
        assert!(parse_request(b"*2000000\r\n").is_err());
        assert!(parse_request(b"*1\r\n$-1\r\n").is_err());
        assert!(parse_request(b"*1\r\n$2\r\nabc\r\n").is_err());
        assert!(parse_request(b"*1\r\n$zz\r\n").is_err());
    }

    #[test]
    fn inline_commands() {
        let (args, used) = parse_request(b"SET  key   value\r\n").unwrap().unwrap();
        assert_eq!(
            args,
            vec![b"SET".to_vec(), b"key".to_vec(), b"value".to_vec()]
        );
        assert_eq!(used, 18);
        let (args, _) = parse_request(b"PING\n").unwrap().unwrap();
        assert_eq!(args, vec![b"PING".to_vec()]);
        let (args, used) = parse_request(b"\r\n").unwrap().unwrap();
        assert!(args.is_empty());
        assert_eq!(used, 2);
        assert_eq!(parse_request(b"PIN").unwrap(), None);
    }

    #[test]
    fn inline_quotes() {
        let (args, _) = parse_request(b"SET k \"a b\\n\\x\" 'c d'\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(args[2], b"a b\nx".to_vec());
        assert_eq!(args[3], b"c d".to_vec());
        assert!(parse_request(b"SET \"oops\r\n").is_err());
        assert!(parse_request(b"SET 'oops\r\n").is_err());
    }

    #[test]
    fn inline_too_long_without_newline() {
        let big = vec![b'a'; MAX_LINE_LEN + 1];
        assert!(parse_request(&big).is_err());
    }

    #[test]
    fn protocol_error_displays_message() {
        assert_eq!(protocol_error("bad").to_string(), "bad");
    }
}
