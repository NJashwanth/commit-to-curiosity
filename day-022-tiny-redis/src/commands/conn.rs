//! Connection commands: PING, ECHO, QUIT.

use super::{spec, Spec};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    spec("ping", -1, ping),
    spec("echo", 2, echo),
    spec("quit", -1, quit),
];

fn ping(args: &[Vec<u8>]) -> Value {
    match args.len() {
        1 => Value::Simple("PONG".to_string()),
        2 => Value::Bulk(args[1].clone()),
        _ => super::wrong_arity("ping"),
    }
}

fn echo(args: &[Vec<u8>]) -> Value {
    Value::Bulk(args[1].clone())
}

fn quit(_args: &[Vec<u8>]) -> Value {
    Value::ok()
}

#[cfg(test)]
mod tests {
    use crate::commands::dispatch;
    use crate::resp::Value;

    fn run(parts: &[&str]) -> Value {
        let args: Vec<Vec<u8>> = parts.iter().map(|p| p.as_bytes().to_vec()).collect();
        dispatch(&args).unwrap().value
    }

    #[test]
    fn ping() {
        assert_eq!(run(&["PING"]), Value::Simple("PONG".into()));
        assert_eq!(run(&["ping", "hello"]), Value::bulk("hello"));
        assert_eq!(
            run(&["ping", "a", "b"]),
            Value::error("ERR wrong number of arguments for 'ping' command")
        );
    }

    #[test]
    fn echo() {
        assert_eq!(run(&["ECHO", "hi there"]), Value::bulk("hi there"));
        assert_eq!(
            run(&["echo"]),
            Value::error("ERR wrong number of arguments for 'echo' command")
        );
        assert_eq!(
            run(&["echo", "a", "b"]),
            Value::error("ERR wrong number of arguments for 'echo' command")
        );
    }

    #[test]
    fn quit_replies_ok_and_closes() {
        let reply = dispatch(&[b"QUIT".to_vec()]).unwrap();
        assert_eq!(reply.value, Value::ok());
        assert!(reply.close);
    }
}
