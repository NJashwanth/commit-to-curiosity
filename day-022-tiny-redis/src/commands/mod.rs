//! Command table and dispatch.

pub mod conn;
pub mod hashes;
pub mod keys;
pub mod lists;
pub mod strings;
pub mod transaction;

use crate::db::Db;
use crate::pubsub;
use crate::resp::Value;

/// A command implementation. `args[0]` is the command name as sent.
pub type Handler = fn(&mut Db, &[Vec<u8>]) -> Value;

/// Commands that need per-connection state or other shared state, so a
/// [`Session`](crate::session::Session) runs them instead of a plain handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionCmd {
    Subscribe,
    Unsubscribe,
    Publish,
    Multi,
    Exec,
    Discard,
    Info,
}

pub enum Exec {
    /// Runs against the database alone.
    Db(Handler),
    Session(SessionCmd),
}

/// Static description of one command.
pub struct Spec {
    pub name: &'static str,
    /// Exact argument count including the name; negative means "at least".
    pub arity: i32,
    /// Whether the command changes data, so it belongs in the append-only file.
    pub write: bool,
    pub exec: Exec,
}

/// A read-only command.
const fn spec(name: &'static str, arity: i32, handler: Handler) -> Spec {
    Spec {
        name,
        arity,
        write: false,
        exec: Exec::Db(handler),
    }
}

/// A command that modifies data.
const fn wspec(name: &'static str, arity: i32, handler: Handler) -> Spec {
    Spec {
        name,
        arity,
        write: true,
        exec: Exec::Db(handler),
    }
}

pub(crate) const fn special(name: &'static str, arity: i32, cmd: SessionCmd) -> Spec {
    Spec {
        name,
        arity,
        write: false,
        exec: Exec::Session(cmd),
    }
}

static TABLE: &[&[Spec]] = &[
    conn::COMMANDS,
    strings::COMMANDS,
    keys::COMMANDS,
    lists::COMMANDS,
    hashes::COMMANDS,
    pubsub::COMMANDS,
    transaction::COMMANDS,
];

pub fn lookup(name: &[u8]) -> Option<&'static Spec> {
    let name = name.to_ascii_lowercase();
    TABLE
        .iter()
        .flat_map(|group| group.iter())
        .find(|s| s.name.as_bytes() == name.as_slice())
}

pub fn arity_ok(arity: i32, argc: usize) -> bool {
    if arity >= 0 {
        argc == arity as usize
    } else {
        argc >= arity.unsigned_abs() as usize
    }
}

pub fn wrong_arity(name: &str) -> Value {
    Value::error(format!(
        "ERR wrong number of arguments for '{name}' command"
    ))
}

/// Redis style reply for a command name that does not exist.
pub fn unknown_command(args: &[Vec<u8>]) -> Value {
    let name = String::from_utf8_lossy(&args[0]);
    let mut msg = format!("ERR unknown command '{name}', with args beginning with: ");
    for arg in &args[1..] {
        msg.push('\'');
        msg.push_str(&String::from_utf8_lossy(arg));
        msg.push_str("' ");
    }
    Value::Error(msg)
}

pub const ERR_SYNTAX: &str = "ERR syntax error";
pub const ERR_NOT_INTEGER: &str = "ERR value is not an integer or out of range";

pub fn syntax_error() -> Value {
    Value::error(ERR_SYNTAX)
}

pub fn not_integer() -> Value {
    Value::error(ERR_NOT_INTEGER)
}

/// Parses an integer the way Redis does: optional minus sign, no plus sign,
/// no spaces and no leading zeros.
pub fn parse_i64(bytes: &[u8]) -> Option<i64> {
    let text = std::str::from_utf8(bytes).ok()?;
    let n: i64 = text.parse().ok()?;
    (n.to_string() == text).then_some(n)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::expiry::ManualClock;
    use crate::session::{Session, Shared};

    pub fn session() -> Session {
        session_with_clock().0
    }

    /// A session whose clock starts at 1,000,000 ms and only moves on demand.
    pub fn session_with_clock() -> (Session, ManualClock) {
        let clock = ManualClock::new(1_000_000);
        let shared = Shared::new(Db::new(Arc::new(clock.clone())));
        (Session::new(shared), clock)
    }

    #[test]
    fn arity_rules() {
        assert!(arity_ok(2, 2));
        assert!(!arity_ok(2, 3));
        assert!(arity_ok(-2, 2));
        assert!(arity_ok(-2, 9));
        assert!(!arity_ok(-2, 1));
    }

    #[test]
    fn unknown_command_lists_args() {
        let mut s = session();
        assert_eq!(
            s.exec_strs(&["nope", "a", "b"]),
            Value::error("ERR unknown command 'nope', with args beginning with: 'a' 'b' ")
        );
        assert_eq!(
            s.exec_strs(&["nope"]),
            Value::error("ERR unknown command 'nope', with args beginning with: ")
        );
    }

    #[test]
    fn empty_request_has_no_reply() {
        assert!(session().execute(&[]).replies.is_empty());
    }

    #[test]
    fn lookup_is_case_insensitive() {
        assert!(lookup(b"PiNg").is_some());
        assert!(lookup(b"missing").is_none());
    }

    #[test]
    fn integer_parsing_is_strict() {
        assert_eq!(parse_i64(b"0"), Some(0));
        assert_eq!(parse_i64(b"-15"), Some(-15));
        assert_eq!(parse_i64(b"9223372036854775807"), Some(i64::MAX));
        for bad in [
            "",
            "+1",
            " 1",
            "1 ",
            "01",
            "-0",
            "1.5",
            "abc",
            "9223372036854775808",
        ] {
            assert_eq!(parse_i64(bad.as_bytes()), None, "{bad:?}");
        }
        assert_eq!(parse_i64(&[0xff, 0xfe]), None);
    }
}
