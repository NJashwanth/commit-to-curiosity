//! Command table and dispatch.

pub mod conn;

use crate::resp::Value;

/// A command implementation. `args[0]` is the command name as sent.
pub type Handler = fn(&[Vec<u8>]) -> Value;

/// Static description of one command.
pub struct Spec {
    pub name: &'static str,
    /// Exact argument count including the name; negative means "at least".
    pub arity: i32,
    pub handler: Handler,
}

const fn spec(name: &'static str, arity: i32, handler: Handler) -> Spec {
    Spec {
        name,
        arity,
        handler,
    }
}

static TABLE: &[&[Spec]] = &[conn::COMMANDS];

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

/// The result of running one request.
pub struct Reply {
    pub value: Value,
    /// Close the connection after writing the reply.
    pub close: bool,
}

/// Runs one command. An empty request produces no reply.
pub fn dispatch(args: &[Vec<u8>]) -> Option<Reply> {
    let name = args.first()?;
    let value = match lookup(name) {
        None => unknown_command(args),
        Some(spec) if !arity_ok(spec.arity, args.len()) => wrong_arity(spec.name),
        Some(spec) => {
            let value = (spec.handler)(args);
            return Some(Reply {
                close: spec.name == "quit",
                value,
            });
        }
    };
    Some(Reply {
        value,
        close: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(parts: &[&str]) -> Value {
        let args: Vec<Vec<u8>> = parts.iter().map(|p| p.as_bytes().to_vec()).collect();
        dispatch(&args).unwrap().value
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
        assert_eq!(
            run(&["nope", "a", "b"]),
            Value::error("ERR unknown command 'nope', with args beginning with: 'a' 'b' ")
        );
        assert_eq!(
            run(&["nope"]),
            Value::error("ERR unknown command 'nope', with args beginning with: ")
        );
    }

    #[test]
    fn empty_request_has_no_reply() {
        assert!(dispatch(&[]).is_none());
    }

    #[test]
    fn lookup_is_case_insensitive() {
        assert!(lookup(b"PiNg").is_some());
        assert!(lookup(b"missing").is_none());
    }
}
