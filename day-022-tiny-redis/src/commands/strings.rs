//! String commands (SET also handles the expiry options): GET, SET, DEL, EXISTS, INCR, DECR, INCRBY, DECRBY, MGET,
//! MSET, APPEND, STRLEN.

use super::keys::deadline_ms;
use super::{not_integer, parse_i64, spec, syntax_error, wrong_arity, wspec, Spec};
use crate::db::{Db, Object};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    spec("get", 2, get),
    wspec("set", -3, set),
    wspec("del", -2, del),
    spec("exists", -2, exists),
    wspec("incr", 2, incr),
    wspec("decr", 2, decr),
    wspec("incrby", 3, incrby),
    wspec("decrby", 3, decrby),
    spec("mget", -2, mget),
    wspec("mset", -3, mset),
    wspec("append", 3, append),
    spec("strlen", 2, strlen),
];

fn get(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_str_mut(&args[1]) {
        Ok(Some(v)) => Value::Bulk(v.clone()),
        Ok(None) => Value::Null,
        Err(e) => e,
    }
}

/// SET key value [NX | XX] [EX seconds | PX milliseconds | EXAT unix-seconds | PXAT unix-ms]
fn set(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let (mut nx, mut xx) = (false, false);
    let mut deadline: Option<i64> = None;
    let now = db.now_ms();
    let mut i = 3;
    while i < args.len() {
        let opt = args[i].to_ascii_uppercase();
        i += 1;
        let (unit_ms, relative) = match opt.as_slice() {
            b"NX" => {
                nx = true;
                continue;
            }
            b"XX" => {
                xx = true;
                continue;
            }
            b"EX" => (1000, true),
            b"PX" => (1, true),
            b"EXAT" => (1000, false),
            b"PXAT" => (1, false),
            _ => return syntax_error(),
        };
        if deadline.is_some() {
            return syntax_error();
        }
        let Some(raw) = args.get(i) else {
            return syntax_error();
        };
        i += 1;
        let Some(amount) = parse_i64(raw) else {
            return not_integer();
        };
        match deadline_ms(amount, unit_ms, relative, now) {
            Some(when) if amount > 0 => deadline = Some(when),
            _ => return Value::error("ERR invalid expire time in 'set' command"),
        }
    }
    if nx && xx {
        return syntax_error();
    }
    let exists = db.exists(&args[1]);
    if (nx && exists) || (xx && !exists) {
        return Value::Null;
    }
    match deadline {
        // An absolute deadline already in the past stores nothing.
        Some(when) if when <= now as i64 && !db.loading => {
            db.remove(&args[1]);
        }
        Some(when) => {
            db.insert(args[1].clone(), Object::Str(args[2].clone()));
            db.set_expire(&args[1], when as u64);
        }
        None => db.insert(args[1].clone(), Object::Str(args[2].clone())),
    }
    Value::ok()
}

fn del(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let removed = args[1..].iter().filter(|k| db.remove(k)).count();
    Value::Integer(removed as i64)
}

fn exists(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let found = args[1..].iter().filter(|k| db.exists(k)).count();
    Value::Integer(found as i64)
}

/// Shared by INCR, DECR, INCRBY and DECRBY.
fn add_to_integer(db: &mut Db, key: &[u8], delta: i64) -> Value {
    match db.get_str_mut(key) {
        Err(e) => e,
        Ok(Some(current)) => {
            let Some(n) = parse_i64(current) else {
                return not_integer();
            };
            match n.checked_add(delta) {
                Some(sum) => {
                    *current = sum.to_string().into_bytes();
                    Value::Integer(sum)
                }
                None => overflow(),
            }
        }
        Ok(None) => {
            db.insert(key.to_vec(), Object::Str(delta.to_string().into_bytes()));
            Value::Integer(delta)
        }
    }
}

fn overflow() -> Value {
    Value::error("ERR increment or decrement would overflow")
}

fn incr(db: &mut Db, args: &[Vec<u8>]) -> Value {
    add_to_integer(db, &args[1], 1)
}

fn decr(db: &mut Db, args: &[Vec<u8>]) -> Value {
    add_to_integer(db, &args[1], -1)
}

fn incrby(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match parse_i64(&args[2]) {
        Some(delta) => add_to_integer(db, &args[1], delta),
        None => not_integer(),
    }
}

fn decrby(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match parse_i64(&args[2]) {
        Some(delta) => match delta.checked_neg() {
            Some(negated) => add_to_integer(db, &args[1], negated),
            None => overflow(),
        },
        None => not_integer(),
    }
}

/// MGET never fails: keys of the wrong type read as nil.
fn mget(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let items = args[1..]
        .iter()
        .map(|key| match db.get_str_mut(key) {
            Ok(Some(v)) => Value::Bulk(v.clone()),
            _ => Value::Null,
        })
        .collect();
    Value::Array(items)
}

fn mset(db: &mut Db, args: &[Vec<u8>]) -> Value {
    if args.len().is_multiple_of(2) {
        return wrong_arity("mset");
    }
    for pair in args[1..].chunks_exact(2) {
        db.insert(pair[0].clone(), Object::Str(pair[1].clone()));
    }
    Value::ok()
}

fn append(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_str_mut(&args[1]) {
        Err(e) => e,
        Ok(Some(current)) => {
            current.extend_from_slice(&args[2]);
            Value::Integer(current.len() as i64)
        }
        Ok(None) => {
            db.insert(args[1].clone(), Object::Str(args[2].clone()));
            Value::Integer(args[2].len() as i64)
        }
    }
}

fn strlen(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_str_mut(&args[1]) {
        Ok(Some(v)) => Value::Integer(v.len() as i64),
        Ok(None) => Value::Integer(0),
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use crate::commands::tests::{session, session_with_clock};
    use crate::db::{wrongtype, Object};
    use crate::resp::Value;
    use crate::session::Session;

    fn int(n: i64) -> Value {
        Value::Integer(n)
    }

    fn bulk(s: &str) -> Value {
        Value::bulk(s)
    }

    fn arity_error(name: &str) -> Value {
        Value::error(format!(
            "ERR wrong number of arguments for '{name}' command"
        ))
    }

    fn not_an_int() -> Value {
        Value::error("ERR value is not an integer or out of range")
    }

    /// A session where "list" holds a list, to provoke WRONGTYPE.
    fn with_list() -> Session {
        let mut s = session();
        assert_eq!(s.exec_strs(&["SET", "str", "v"]), Value::ok());
        s.shared_db()
            .insert(b"list".to_vec(), Object::List(VecDeque::new()));
        s
    }

    #[test]
    fn get_and_set() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::Null);
        assert_eq!(s.exec_strs(&["SET", "k", "v"]), Value::ok());
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("v"));
        assert_eq!(s.exec_strs(&["set", "k", "w"]), Value::ok());
        assert_eq!(s.exec_strs(&["get", "k"]), bulk("w"));
    }

    #[test]
    fn set_overwrites_any_type() {
        let mut s = with_list();
        assert_eq!(s.exec_strs(&["SET", "list", "now a string"]), Value::ok());
        assert_eq!(s.exec_strs(&["GET", "list"]), bulk("now a string"));
    }

    #[test]
    fn set_nx_and_xx() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["SET", "k", "1", "XX"]), Value::Null);
        assert_eq!(s.exec_strs(&["SET", "k", "1", "NX"]), Value::ok());
        assert_eq!(s.exec_strs(&["SET", "k", "2", "NX"]), Value::Null);
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("1"));
        assert_eq!(s.exec_strs(&["SET", "k", "3", "xx"]), Value::ok());
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("3"));
    }

    #[test]
    fn set_rejects_bad_options() {
        let mut s = session();
        let syntax = Value::error("ERR syntax error");
        assert_eq!(s.exec_strs(&["SET", "k", "v", "NX", "XX"]), syntax);
        assert_eq!(s.exec_strs(&["SET", "k", "v", "BOGUS"]), syntax);
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::Null);
    }

    #[test]
    fn set_ex_and_px_set_a_deadline() {
        let (mut s, clock) = session_with_clock();
        assert_eq!(s.exec_strs(&["SET", "a", "1", "EX", "60"]), Value::ok());
        assert_eq!(s.exec_strs(&["SET", "b", "1", "px", "1500"]), Value::ok());
        assert_eq!(s.exec_strs(&["TTL", "a"]), int(60));
        assert_eq!(s.exec_strs(&["PTTL", "a"]), int(60_000));
        assert_eq!(s.exec_strs(&["PTTL", "b"]), int(1_500));
        clock.advance(1_500);
        assert_eq!(s.exec_strs(&["GET", "b"]), bulk("1"));
        clock.advance(1);
        assert_eq!(s.exec_strs(&["GET", "b"]), Value::Null);
        assert_eq!(s.exec_strs(&["GET", "a"]), bulk("1"));
        assert_eq!(s.exec_strs(&["PTTL", "a"]), int(58_499));
        clock.advance(58_500);
        assert_eq!(s.exec_strs(&["GET", "a"]), Value::Null);
    }

    #[test]
    fn set_exat_and_pxat_use_absolute_times() {
        // The clock starts at 1,000,000 ms.
        let (mut s, _) = session_with_clock();
        assert_eq!(s.exec_strs(&["SET", "a", "1", "EXAT", "1090"]), Value::ok());
        assert_eq!(s.exec_strs(&["PTTL", "a"]), int(90_000));
        assert_eq!(
            s.exec_strs(&["SET", "b", "1", "PXAT", "1000250"]),
            Value::ok()
        );
        assert_eq!(s.exec_strs(&["PTTL", "b"]), int(250));
    }

    #[test]
    fn set_with_deadline_in_the_past_stores_nothing() {
        let (mut s, _) = session_with_clock();
        s.exec_strs(&["SET", "k", "old"]);
        assert_eq!(s.exec_strs(&["SET", "k", "new", "PXAT", "5"]), Value::ok());
        assert_eq!(s.exec_strs(&["EXISTS", "k"]), int(0));
    }

    #[test]
    fn plain_set_clears_an_earlier_ttl() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "k", "1", "EX", "5"]);
        s.exec_strs(&["SET", "k", "2"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-1));
        clock.advance(10_000);
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("2"));
    }

    #[test]
    fn set_combines_nx_xx_with_expiry() {
        let (mut s, clock) = session_with_clock();
        assert_eq!(
            s.exec_strs(&["SET", "k", "1", "NX", "PX", "100"]),
            Value::ok()
        );
        assert_eq!(
            s.exec_strs(&["SET", "k", "2", "NX", "PX", "100"]),
            Value::Null
        );
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(100));
        assert_eq!(
            s.exec_strs(&["SET", "k", "3", "XX", "EX", "10"]),
            Value::ok()
        );
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(10_000));
        clock.advance(10_001);
        // Expired, so XX fails and NX succeeds.
        assert_eq!(s.exec_strs(&["SET", "k", "4", "XX"]), Value::Null);
        assert_eq!(s.exec_strs(&["SET", "k", "5", "NX"]), Value::ok());
    }

    #[test]
    fn failed_conditional_set_keeps_the_old_ttl() {
        let (mut s, _) = session_with_clock();
        s.exec_strs(&["SET", "k", "1", "EX", "100"]);
        assert_eq!(
            s.exec_strs(&["SET", "k", "2", "NX", "EX", "5"]),
            Value::Null
        );
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(100));
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("1"));
    }

    #[test]
    fn set_expiry_option_errors() {
        let mut s = session();
        let syntax = Value::error("ERR syntax error");
        let invalid = Value::error("ERR invalid expire time in 'set' command");
        assert_eq!(s.exec_strs(&["SET", "k", "v", "EX"]), syntax);
        assert_eq!(
            s.exec_strs(&["SET", "k", "v", "EX", "10", "PX", "10"]),
            syntax
        );
        assert_eq!(
            s.exec_strs(&["SET", "k", "v", "EX", "10", "EX", "20"]),
            syntax
        );
        assert_eq!(s.exec_strs(&["SET", "k", "v", "EX", "abc"]), not_an_int());
        assert_eq!(s.exec_strs(&["SET", "k", "v", "EX", "0"]), invalid);
        assert_eq!(s.exec_strs(&["SET", "k", "v", "PX", "-5"]), invalid);
        assert_eq!(
            s.exec_strs(&["SET", "k", "v", "EX", &i64::MAX.to_string()]),
            invalid
        );
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::Null);
    }

    #[test]
    fn get_and_strlen_wrongtype() {
        let mut s = with_list();
        assert_eq!(s.exec_strs(&["GET", "list"]), wrongtype());
        assert_eq!(s.exec_strs(&["STRLEN", "list"]), wrongtype());
        assert_eq!(s.exec_strs(&["APPEND", "list", "x"]), wrongtype());
        assert_eq!(s.exec_strs(&["INCR", "list"]), wrongtype());
    }

    #[test]
    fn del_counts_removed_keys() {
        let mut s = session();
        s.exec_strs(&["MSET", "a", "1", "b", "2"]);
        assert_eq!(s.exec_strs(&["DEL", "a", "b", "c"]), int(2));
        assert_eq!(s.exec_strs(&["DEL", "a"]), int(0));
        assert_eq!(s.exec_strs(&["GET", "a"]), Value::Null);
    }

    #[test]
    fn del_works_on_any_type() {
        let mut s = with_list();
        assert_eq!(s.exec_strs(&["DEL", "list", "str"]), int(2));
    }

    #[test]
    fn exists_counts_duplicates() {
        let mut s = session();
        s.exec_strs(&["SET", "a", "1"]);
        assert_eq!(s.exec_strs(&["EXISTS", "a"]), int(1));
        assert_eq!(s.exec_strs(&["EXISTS", "a", "a", "b"]), int(2));
        assert_eq!(s.exec_strs(&["EXISTS", "zzz"]), int(0));
    }

    #[test]
    fn incr_and_decr() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["INCR", "n"]), int(1));
        assert_eq!(s.exec_strs(&["INCR", "n"]), int(2));
        assert_eq!(s.exec_strs(&["DECR", "n"]), int(1));
        assert_eq!(s.exec_strs(&["DECR", "fresh"]), int(-1));
        assert_eq!(s.exec_strs(&["GET", "n"]), bulk("1"));
        s.exec_strs(&["SET", "big", "41"]);
        assert_eq!(s.exec_strs(&["INCR", "big"]), int(42));
    }

    #[test]
    fn incrby_and_decrby() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["INCRBY", "n", "10"]), int(10));
        assert_eq!(s.exec_strs(&["INCRBY", "n", "-3"]), int(7));
        assert_eq!(s.exec_strs(&["DECRBY", "n", "5"]), int(2));
        assert_eq!(s.exec_strs(&["DECRBY", "n", "-5"]), int(7));
    }

    #[test]
    fn incr_errors() {
        let mut s = session();
        s.exec_strs(&["SET", "text", "abc"]);
        assert_eq!(s.exec_strs(&["INCR", "text"]), not_an_int());
        assert_eq!(s.exec_strs(&["INCRBY", "n", "x"]), not_an_int());
        assert_eq!(s.exec_strs(&["INCRBY", "n", "1.5"]), not_an_int());
        assert_eq!(s.exec_strs(&["DECRBY", "n", "x"]), not_an_int());
        s.exec_strs(&["SET", "max", &i64::MAX.to_string()]);
        let overflow = Value::error("ERR increment or decrement would overflow");
        assert_eq!(s.exec_strs(&["INCR", "max"]), overflow);
        assert_eq!(s.exec_strs(&["INCRBY", "max", "1"]), overflow);
        assert_eq!(s.exec_strs(&["GET", "max"]), bulk(&i64::MAX.to_string()));
        s.exec_strs(&["SET", "min", &i64::MIN.to_string()]);
        assert_eq!(s.exec_strs(&["DECR", "min"]), overflow);
        assert_eq!(
            s.exec_strs(&["DECRBY", "n", &i64::MIN.to_string()]),
            overflow
        );
    }

    #[test]
    fn mget_returns_nil_for_missing_and_wrong_type() {
        let mut s = with_list();
        s.exec_strs(&["SET", "a", "1"]);
        assert_eq!(
            s.exec_strs(&["MGET", "a", "missing", "list", "str"]),
            Value::Array(vec![bulk("1"), Value::Null, Value::Null, bulk("v")])
        );
    }

    #[test]
    fn mset_sets_every_pair() {
        let mut s = session();
        assert_eq!(
            s.exec_strs(&["MSET", "a", "1", "b", "2", "c", "3"]),
            Value::ok()
        );
        assert_eq!(
            s.exec_strs(&["MGET", "a", "b", "c"]),
            Value::Array(vec![bulk("1"), bulk("2"), bulk("3")])
        );
    }

    #[test]
    fn append_and_strlen() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["APPEND", "k", "Hello"]), int(5));
        assert_eq!(s.exec_strs(&["APPEND", "k", " World"]), int(11));
        assert_eq!(s.exec_strs(&["GET", "k"]), bulk("Hello World"));
        assert_eq!(s.exec_strs(&["STRLEN", "k"]), int(11));
        assert_eq!(s.exec_strs(&["STRLEN", "missing"]), int(0));
    }

    #[test]
    fn values_are_binary_safe() {
        let mut s = session();
        let args = vec![b"SET".to_vec(), b"k".to_vec(), vec![0, 255, b'\r', b'\n']];
        s.execute(&args);
        let got = s.execute(&[b"GET".to_vec(), b"k".to_vec()]);
        assert_eq!(got.replies, vec![Value::Bulk(vec![0, 255, b'\r', b'\n'])]);
    }

    #[test]
    fn wrong_argument_counts() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["GET"]), arity_error("get"));
        assert_eq!(s.exec_strs(&["GET", "a", "b"]), arity_error("get"));
        assert_eq!(s.exec_strs(&["SET", "a"]), arity_error("set"));
        assert_eq!(s.exec_strs(&["DEL"]), arity_error("del"));
        assert_eq!(s.exec_strs(&["EXISTS"]), arity_error("exists"));
        assert_eq!(s.exec_strs(&["INCR"]), arity_error("incr"));
        assert_eq!(s.exec_strs(&["INCRBY", "a"]), arity_error("incrby"));
        assert_eq!(s.exec_strs(&["DECRBY", "a"]), arity_error("decrby"));
        assert_eq!(s.exec_strs(&["MGET"]), arity_error("mget"));
        assert_eq!(s.exec_strs(&["MSET", "a"]), arity_error("mset"));
        assert_eq!(s.exec_strs(&["MSET", "a", "1", "b"]), arity_error("mset"));
        assert_eq!(s.exec_strs(&["APPEND", "a"]), arity_error("append"));
        assert_eq!(s.exec_strs(&["STRLEN"]), arity_error("strlen"));
    }
}
