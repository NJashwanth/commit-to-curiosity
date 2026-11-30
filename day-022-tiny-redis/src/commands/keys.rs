//! Key commands: EXPIRE, PEXPIRE, EXPIREAT, PEXPIREAT, TTL, PTTL, PERSIST,
//! KEYS, TYPE, DBSIZE, FLUSHDB, FLUSHALL.

use super::{not_integer, parse_i64, spec, syntax_error, wspec, Spec};
use crate::db::{Db, Ttl};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    wspec("expire", 3, expire),
    wspec("pexpire", 3, pexpire),
    wspec("expireat", 3, expireat),
    wspec("pexpireat", 3, pexpireat),
    spec("ttl", 2, ttl),
    spec("pttl", 2, pttl),
    wspec("persist", 2, persist),
    spec("keys", 2, keys),
    spec("type", 2, type_of),
    spec("dbsize", 1, dbsize),
    wspec("flushdb", -1, flush),
    wspec("flushall", -1, flush),
];

/// Converts a user supplied time into an absolute deadline in milliseconds.
///
/// `unit_ms` is 1 or 1000, and `relative` says whether `amount` is an offset
/// from now. Returns `None` on overflow.
pub fn deadline_ms(amount: i64, unit_ms: i64, relative: bool, now: u64) -> Option<i64> {
    let ms = amount.checked_mul(unit_ms)?;
    if relative {
        ms.checked_add(now as i64)
    } else {
        Some(ms)
    }
}

fn expire_generic(
    db: &mut Db,
    args: &[Vec<u8>],
    name: &str,
    unit_ms: i64,
    relative: bool,
) -> Value {
    let Some(amount) = parse_i64(&args[2]) else {
        return not_integer();
    };
    let now = db.now_ms();
    let Some(when) = deadline_ms(amount, unit_ms, relative, now) else {
        return Value::error(format!("ERR invalid expire time in '{name}' command"));
    };
    if !db.exists(&args[1]) {
        return Value::Integer(0);
    }
    if when <= now as i64 && !db.loading {
        // A deadline in the past deletes the key right away.
        db.remove(&args[1]);
    } else {
        db.set_expire(&args[1], when.max(0) as u64);
    }
    Value::Integer(1)
}

fn expire(db: &mut Db, args: &[Vec<u8>]) -> Value {
    expire_generic(db, args, "expire", 1000, true)
}

fn pexpire(db: &mut Db, args: &[Vec<u8>]) -> Value {
    expire_generic(db, args, "pexpire", 1, true)
}

fn expireat(db: &mut Db, args: &[Vec<u8>]) -> Value {
    expire_generic(db, args, "expireat", 1000, false)
}

fn pexpireat(db: &mut Db, args: &[Vec<u8>]) -> Value {
    expire_generic(db, args, "pexpireat", 1, false)
}

fn ttl(db: &mut Db, args: &[Vec<u8>]) -> Value {
    Value::Integer(match db.ttl(&args[1]) {
        Ttl::Missing => -2,
        Ttl::NoExpiry => -1,
        // Round to the nearest second, like Redis.
        Ttl::Remaining(ms) => ((ms + 500) / 1000) as i64,
    })
}

fn pttl(db: &mut Db, args: &[Vec<u8>]) -> Value {
    Value::Integer(match db.ttl(&args[1]) {
        Ttl::Missing => -2,
        Ttl::NoExpiry => -1,
        Ttl::Remaining(ms) => ms as i64,
    })
}

fn persist(db: &mut Db, args: &[Vec<u8>]) -> Value {
    Value::Integer(db.persist(&args[1]) as i64)
}

fn keys(db: &mut Db, args: &[Vec<u8>]) -> Value {
    Value::Array(db.keys(&args[1]).into_iter().map(Value::Bulk).collect())
}

fn type_of(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let name = db.get_obj(&args[1]).map_or("none", |o| o.type_name());
    Value::Simple(name.to_string())
}

fn dbsize(db: &mut Db, _args: &[Vec<u8>]) -> Value {
    Value::Integer(db.len() as i64)
}

/// FLUSHDB and FLUSHALL, with the optional ASYNC or SYNC flag.
fn flush(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match args.get(1) {
        None => {}
        Some(flag)
            if args.len() == 2
                && (flag.eq_ignore_ascii_case(b"async") || flag.eq_ignore_ascii_case(b"sync")) => {}
        Some(_) => return syntax_error(),
    }
    db.flush();
    Value::ok()
}

#[cfg(test)]
mod tests {
    use super::deadline_ms;
    use crate::commands::tests::{session, session_with_clock};
    use crate::resp::Value;

    fn int(n: i64) -> Value {
        Value::Integer(n)
    }

    fn arity_error(name: &str) -> Value {
        Value::error(format!(
            "ERR wrong number of arguments for '{name}' command"
        ))
    }

    #[test]
    fn expire_and_ttl_count_down_with_the_clock() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "k", "v"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-1));
        assert_eq!(s.exec_strs(&["EXPIRE", "k", "100"]), int(1));
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(100));
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(100_000));
        clock.advance(40_000);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(60));
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(60_000));
        clock.advance(59_999);
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(1));
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(0));
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::bulk("v"));
        clock.advance(2);
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::Null);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-2));
        assert_eq!(s.exec_strs(&["PTTL", "k"]), int(-2));
    }

    #[test]
    fn ttl_rounds_to_the_nearest_second() {
        let (mut s, _) = session_with_clock();
        s.exec_strs(&["SET", "k", "v"]);
        s.exec_strs(&["PEXPIRE", "k", "1499"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(1));
        s.exec_strs(&["PEXPIRE", "k", "1500"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(2));
    }

    #[test]
    fn expire_on_missing_key_returns_zero() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["EXPIRE", "nope", "10"]), int(0));
        assert_eq!(s.exec_strs(&["PEXPIRE", "nope", "10"]), int(0));
        assert_eq!(s.exec_strs(&["EXPIREAT", "nope", "99999999999"]), int(0));
        assert_eq!(
            s.exec_strs(&["PEXPIREAT", "nope", "99999999999999"]),
            int(0)
        );
    }

    #[test]
    fn pexpire_expireat_and_pexpireat() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "a", "1"]);
        s.exec_strs(&["SET", "b", "1"]);
        s.exec_strs(&["SET", "c", "1"]);
        assert_eq!(s.exec_strs(&["PEXPIRE", "a", "2500"]), int(1));
        assert_eq!(s.exec_strs(&["PTTL", "a"]), int(2500));
        // The clock starts at 1,000,000 ms = 1000 s.
        assert_eq!(s.exec_strs(&["EXPIREAT", "b", "1030"]), int(1));
        assert_eq!(s.exec_strs(&["PTTL", "b"]), int(30_000));
        assert_eq!(s.exec_strs(&["PEXPIREAT", "c", "1000750"]), int(1));
        assert_eq!(s.exec_strs(&["PTTL", "c"]), int(750));
        clock.advance(1_000);
        // Only "c" (750 ms) has passed its deadline; "a" and "b" are still live.
        assert_eq!(s.exec_strs(&["EXISTS", "a", "b", "c"]), int(2));
    }

    #[test]
    fn non_positive_or_past_deadline_deletes_the_key() {
        let (mut s, _) = session_with_clock();
        for (cmd, arg) in [
            ("EXPIRE", "0"),
            ("EXPIRE", "-5"),
            ("PEXPIRE", "-1"),
            ("EXPIREAT", "10"),
            ("PEXPIREAT", "5"),
        ] {
            s.exec_strs(&["SET", "k", "v"]);
            assert_eq!(s.exec_strs(&[cmd, "k", arg]), int(1), "{cmd} {arg}");
            assert_eq!(s.exec_strs(&["EXISTS", "k"]), int(0), "{cmd} {arg}");
        }
    }

    #[test]
    fn expire_errors() {
        let mut s = session();
        s.exec_strs(&["SET", "k", "v"]);
        assert_eq!(
            s.exec_strs(&["EXPIRE", "k", "abc"]),
            Value::error("ERR value is not an integer or out of range")
        );
        assert_eq!(
            s.exec_strs(&["EXPIRE", "k", &i64::MAX.to_string()]),
            Value::error("ERR invalid expire time in 'expire' command")
        );
        assert_eq!(
            s.exec_strs(&["PEXPIRE", "k", &i64::MAX.to_string()]),
            Value::error("ERR invalid expire time in 'pexpire' command")
        );
        assert_eq!(s.exec_strs(&["EXPIRE", "k"]), arity_error("expire"));
        assert_eq!(s.exec_strs(&["PEXPIRE", "k"]), arity_error("pexpire"));
        assert_eq!(s.exec_strs(&["TTL"]), arity_error("ttl"));
        assert_eq!(s.exec_strs(&["PTTL", "a", "b"]), arity_error("pttl"));
        assert_eq!(s.exec_strs(&["PERSIST"]), arity_error("persist"));
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::bulk("v"));
    }

    #[test]
    fn deadline_math() {
        assert_eq!(deadline_ms(5, 1000, true, 100), Some(5_100));
        assert_eq!(deadline_ms(5, 1000, false, 100), Some(5_000));
        assert_eq!(deadline_ms(i64::MAX, 1000, true, 0), None);
        assert_eq!(deadline_ms(i64::MAX, 1, true, 5), None);
        assert_eq!(deadline_ms(-3, 1, true, 10), Some(7));
    }

    #[test]
    fn persist_removes_the_ttl() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "k", "v", "EX", "10"]);
        assert_eq!(s.exec_strs(&["PERSIST", "k"]), int(1));
        assert_eq!(s.exec_strs(&["PERSIST", "k"]), int(0));
        assert_eq!(s.exec_strs(&["PERSIST", "nope"]), int(0));
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-1));
        clock.advance(60_000);
        assert_eq!(s.exec_strs(&["GET", "k"]), Value::bulk("v"));
    }

    #[test]
    fn set_clears_the_ttl_but_incr_and_append_keep_it() {
        let (mut s, _) = session_with_clock();
        s.exec_strs(&["SET", "k", "1", "EX", "10"]);
        s.exec_strs(&["INCR", "k"]);
        s.exec_strs(&["APPEND", "k", "0"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(10));
        s.exec_strs(&["SET", "k", "plain"]);
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-1));
    }

    #[test]
    fn expired_key_does_not_block_other_types() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "k", "v", "PX", "100"]);
        clock.advance(101);
        // The string is gone, so SETNX-style and typed writes see a fresh key.
        assert_eq!(s.exec_strs(&["SET", "k", "again", "NX"]), Value::ok());
        assert_eq!(s.exec_strs(&["TTL", "k"]), int(-1));
    }

    #[test]
    fn keys_with_glob_patterns() {
        let mut s = session();
        s.exec_strs(&[
            "MSET", "user:1", "a", "user:2", "b", "post:1", "c", "hello", "d",
        ]);
        let list = |items: &[&str]| Value::Array(items.iter().map(|i| Value::bulk(*i)).collect());
        assert_eq!(
            s.exec_strs(&["KEYS", "user:*"]),
            list(&["user:1", "user:2"])
        );
        assert_eq!(s.exec_strs(&["KEYS", "*:1"]), list(&["post:1", "user:1"]));
        assert_eq!(s.exec_strs(&["KEYS", "h?llo"]), list(&["hello"]));
        assert_eq!(s.exec_strs(&["KEYS", "nomatch*"]), list(&[]));
        assert_eq!(
            s.exec_strs(&["KEYS", "*"]),
            list(&["hello", "post:1", "user:1", "user:2"])
        );
        assert_eq!(s.exec_strs(&["KEYS"]), arity_error("keys"));
    }

    #[test]
    fn keys_hide_expired_keys() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["SET", "gone", "v", "PX", "10"]);
        s.exec_strs(&["SET", "stay", "v"]);
        clock.advance(11);
        assert_eq!(
            s.exec_strs(&["KEYS", "*"]),
            Value::Array(vec![Value::bulk("stay")])
        );
    }

    #[test]
    fn type_reports_each_kind() {
        let (mut s, _) = session_with_clock();
        s.exec_strs(&["SET", "s", "v"]);
        let mut db = s.shared_db();
        db.insert(b"l".to_vec(), crate::db::Object::List(Default::default()));
        db.insert(b"h".to_vec(), crate::db::Object::Hash(Default::default()));
        drop(db);
        assert_eq!(s.exec_strs(&["TYPE", "s"]), Value::Simple("string".into()));
        assert_eq!(s.exec_strs(&["TYPE", "l"]), Value::Simple("list".into()));
        assert_eq!(s.exec_strs(&["TYPE", "h"]), Value::Simple("hash".into()));
        assert_eq!(s.exec_strs(&["TYPE", "nope"]), Value::Simple("none".into()));
        assert_eq!(s.exec_strs(&["TYPE"]), arity_error("type"));
    }

    #[test]
    fn dbsize_and_flushdb() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["DBSIZE"]), int(0));
        s.exec_strs(&["MSET", "a", "1", "b", "2"]);
        s.exec_strs(&["EXPIRE", "a", "100"]);
        assert_eq!(s.exec_strs(&["DBSIZE"]), int(2));
        assert_eq!(s.exec_strs(&["FLUSHDB"]), Value::ok());
        assert_eq!(s.exec_strs(&["DBSIZE"]), int(0));
        assert_eq!(s.exec_strs(&["GET", "a"]), Value::Null);
        s.exec_strs(&["SET", "x", "1"]);
        assert_eq!(s.exec_strs(&["FLUSHALL", "ASYNC"]), Value::ok());
        s.exec_strs(&["SET", "x", "1"]);
        assert_eq!(s.exec_strs(&["FLUSHDB", "sync"]), Value::ok());
        assert_eq!(s.exec_strs(&["DBSIZE"]), int(0));
        assert_eq!(
            s.exec_strs(&["FLUSHDB", "later"]),
            Value::error("ERR syntax error")
        );
        assert_eq!(
            s.exec_strs(&["FLUSHDB", "async", "x"]),
            Value::error("ERR syntax error")
        );
        assert_eq!(s.exec_strs(&["DBSIZE", "x"]), arity_error("dbsize"));
    }
}
