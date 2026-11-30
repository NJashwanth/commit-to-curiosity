//! Connection commands: PING, ECHO, QUIT.

use super::{spec, Spec};
use crate::db::Db;
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    spec("ping", -1, ping),
    spec("echo", 2, echo),
    spec("quit", -1, quit),
];

fn ping(_db: &mut Db, args: &[Vec<u8>]) -> Value {
    match args.len() {
        1 => Value::Simple("PONG".to_string()),
        2 => Value::Bulk(args[1].clone()),
        _ => super::wrong_arity("ping"),
    }
}

fn echo(_db: &mut Db, args: &[Vec<u8>]) -> Value {
    Value::Bulk(args[1].clone())
}

fn quit(_db: &mut Db, _args: &[Vec<u8>]) -> Value {
    Value::ok()
}

#[cfg(test)]
mod tests {
    use crate::commands::tests::session;
    use crate::resp::Value;

    #[test]
    fn ping() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["PING"]), Value::Simple("PONG".into()));
        assert_eq!(s.exec_strs(&["ping", "hello"]), Value::bulk("hello"));
        assert_eq!(
            s.exec_strs(&["ping", "a", "b"]),
            Value::error("ERR wrong number of arguments for 'ping' command")
        );
    }

    #[test]
    fn echo() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["ECHO", "hi there"]), Value::bulk("hi there"));
        let wrong = Value::error("ERR wrong number of arguments for 'echo' command");
        assert_eq!(s.exec_strs(&["echo"]), wrong);
        assert_eq!(s.exec_strs(&["echo", "a", "b"]), wrong);
    }

    #[test]
    fn quit_replies_ok_and_closes() {
        let out = session().execute(&[b"QUIT".to_vec()]);
        assert_eq!(out.replies, vec![Value::ok()]);
        assert!(out.close);
    }
}
