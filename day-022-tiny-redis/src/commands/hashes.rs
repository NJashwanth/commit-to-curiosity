//! Hash commands: HSET, HGET, HDEL, HGETALL, HEXISTS, HLEN, HINCRBY.
//!
//! Fields keep insertion order, and a hash that loses its last field is
//! deleted along with its key.

use indexmap::IndexMap;

use super::{not_integer, parse_i64, spec, wrong_arity, wspec, Spec};
use crate::db::{Db, Object};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    wspec("hset", -4, hset),
    spec("hget", 3, hget),
    wspec("hdel", -3, hdel),
    spec("hgetall", 2, hgetall),
    spec("hexists", 3, hexists),
    spec("hlen", 2, hlen),
    wspec("hincrby", 4, hincrby),
];

/// HSET key field value [field value ...]. Replies with the number of fields
/// that did not exist before.
fn hset(db: &mut Db, args: &[Vec<u8>]) -> Value {
    // The name and key, then complete field/value pairs: an even total.
    if !args.len().is_multiple_of(2) {
        return wrong_arity("hset");
    }
    let fill = |hash: &mut IndexMap<Vec<u8>, Vec<u8>>| {
        args[2..]
            .chunks_exact(2)
            .filter(|pair| hash.insert(pair[0].clone(), pair[1].clone()).is_none())
            .count() as i64
    };
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(Some(hash)) => Value::Integer(fill(hash)),
        Ok(None) => {
            let mut hash = IndexMap::new();
            let added = fill(&mut hash);
            db.insert(args[1].clone(), Object::Hash(hash));
            Value::Integer(added)
        }
    }
}

fn hget(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Null,
        Ok(Some(hash)) => hash
            .get(&args[2])
            .map_or(Value::Null, |v| Value::Bulk(v.clone())),
    }
}

fn hdel(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let (removed, emptied) = match db.get_hash_mut(&args[1]) {
        Err(e) => return e,
        Ok(None) => return Value::Integer(0),
        Ok(Some(hash)) => {
            let removed = args[2..]
                .iter()
                .filter(|field| hash.shift_remove(field.as_slice()).is_some())
                .count();
            (removed, hash.is_empty())
        }
    };
    if emptied {
        db.remove(&args[1]);
    }
    Value::Integer(removed as i64)
}

/// Replies with a flat `field, value, field, value, ...` array.
fn hgetall(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Array(vec![]),
        Ok(Some(hash)) => Value::Array(
            hash.iter()
                .flat_map(|(f, v)| [Value::Bulk(f.clone()), Value::Bulk(v.clone())])
                .collect(),
        ),
    }
}

fn hexists(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Integer(0),
        Ok(Some(hash)) => Value::Integer(hash.contains_key(&args[2]) as i64),
    }
}

fn hlen(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Integer(0),
        Ok(Some(hash)) => Value::Integer(hash.len() as i64),
    }
}

fn hincrby(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let Some(delta) = parse_i64(&args[3]) else {
        return not_integer();
    };
    let overflow = || Value::error("ERR increment or decrement would overflow");
    match db.get_hash_mut(&args[1]) {
        Err(e) => e,
        Ok(Some(hash)) => {
            let current = match hash.get(&args[2]) {
                None => 0,
                Some(raw) => match parse_i64(raw) {
                    Some(n) => n,
                    None => return Value::error("ERR hash value is not an integer"),
                },
            };
            match current.checked_add(delta) {
                Some(sum) => {
                    hash.insert(args[2].clone(), sum.to_string().into_bytes());
                    Value::Integer(sum)
                }
                None => overflow(),
            }
        }
        Ok(None) => {
            let mut hash = IndexMap::new();
            hash.insert(args[2].clone(), delta.to_string().into_bytes());
            db.insert(args[1].clone(), Object::Hash(hash));
            Value::Integer(delta)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::commands::tests::{session, session_with_clock};
    use crate::db::wrongtype;
    use crate::resp::Value;

    fn int(n: i64) -> Value {
        Value::Integer(n)
    }

    fn flat(items: &[&str]) -> Value {
        Value::Array(items.iter().map(|i| Value::bulk(*i)).collect())
    }

    fn arity_error(name: &str) -> Value {
        Value::error(format!(
            "ERR wrong number of arguments for '{name}' command"
        ))
    }

    #[test]
    fn hset_hget_and_overwrite() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HSET", "user", "name", "Ada"]), int(1));
        assert_eq!(s.exec_strs(&["HGET", "user", "name"]), Value::bulk("Ada"));
        assert_eq!(s.exec_strs(&["HSET", "user", "name", "Grace"]), int(0));
        assert_eq!(s.exec_strs(&["HGET", "user", "name"]), Value::bulk("Grace"));
        assert_eq!(s.exec_strs(&["HGET", "user", "missing"]), Value::Null);
        assert_eq!(s.exec_strs(&["HGET", "nobody", "name"]), Value::Null);
    }

    #[test]
    fn hset_multiple_pairs_counts_only_new_fields() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HSET", "h", "a", "1", "b", "2"]), int(2));
        assert_eq!(s.exec_strs(&["HSET", "h", "b", "9", "c", "3"]), int(1));
        assert_eq!(s.exec_strs(&["HLEN", "h"]), int(3));
        assert_eq!(s.exec_strs(&["HSET", "dup", "a", "1", "a", "2"]), int(1));
        assert_eq!(s.exec_strs(&["HGET", "dup", "a"]), Value::bulk("2"));
    }

    #[test]
    fn hgetall_keeps_insertion_order() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HGETALL", "none"]), flat(&[]));
        s.exec_strs(&["HSET", "h", "zeta", "1", "alpha", "2", "mid", "3"]);
        assert_eq!(
            s.exec_strs(&["HGETALL", "h"]),
            flat(&["zeta", "1", "alpha", "2", "mid", "3"])
        );
    }

    #[test]
    fn hdel_counts_and_removes_empty_hash() {
        let mut s = session();
        s.exec_strs(&["HSET", "h", "a", "1", "b", "2", "c", "3"]);
        assert_eq!(s.exec_strs(&["HDEL", "h", "a", "zzz", "b"]), int(2));
        assert_eq!(s.exec_strs(&["HGETALL", "h"]), flat(&["c", "3"]));
        assert_eq!(s.exec_strs(&["HDEL", "h", "c"]), int(1));
        assert_eq!(s.exec_strs(&["EXISTS", "h"]), int(0));
        assert_eq!(s.exec_strs(&["HDEL", "h", "c"]), int(0));
        assert_eq!(s.exec_strs(&["TYPE", "h"]), Value::Simple("none".into()));
    }

    #[test]
    fn hdel_keeps_order_of_remaining_fields() {
        let mut s = session();
        s.exec_strs(&["HSET", "h", "a", "1", "b", "2", "c", "3", "d", "4"]);
        s.exec_strs(&["HDEL", "h", "b"]);
        assert_eq!(
            s.exec_strs(&["HGETALL", "h"]),
            flat(&["a", "1", "c", "3", "d", "4"])
        );
    }

    #[test]
    fn hexists_and_hlen() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HEXISTS", "h", "a"]), int(0));
        assert_eq!(s.exec_strs(&["HLEN", "h"]), int(0));
        s.exec_strs(&["HSET", "h", "a", "1", "b", "2"]);
        assert_eq!(s.exec_strs(&["HEXISTS", "h", "a"]), int(1));
        assert_eq!(s.exec_strs(&["HEXISTS", "h", "z"]), int(0));
        assert_eq!(s.exec_strs(&["HLEN", "h"]), int(2));
    }

    #[test]
    fn hincrby_creates_and_adds() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HINCRBY", "h", "n", "5"]), int(5));
        assert_eq!(s.exec_strs(&["HINCRBY", "h", "n", "-2"]), int(3));
        assert_eq!(s.exec_strs(&["HINCRBY", "h", "other", "1"]), int(1));
        assert_eq!(s.exec_strs(&["HGET", "h", "n"]), Value::bulk("3"));
        assert_eq!(s.exec_strs(&["HLEN", "h"]), int(2));
    }

    #[test]
    fn hincrby_errors() {
        let mut s = session();
        s.exec_strs(&["HSET", "h", "text", "abc", "max", &i64::MAX.to_string()]);
        assert_eq!(
            s.exec_strs(&["HINCRBY", "h", "text", "1"]),
            Value::error("ERR hash value is not an integer")
        );
        assert_eq!(
            s.exec_strs(&["HINCRBY", "h", "max", "1"]),
            Value::error("ERR increment or decrement would overflow")
        );
        assert_eq!(
            s.exec_strs(&["HINCRBY", "h", "n", "1.5"]),
            Value::error("ERR value is not an integer or out of range")
        );
        assert_eq!(s.exec_strs(&["HGET", "h", "text"]), Value::bulk("abc"));
    }

    #[test]
    fn wrong_type_errors_on_every_hash_command() {
        let mut s = session();
        s.exec_strs(&["SET", "str", "v"]);
        s.exec_strs(&["RPUSH", "list", "x"]);
        for key in ["str", "list"] {
            for cmd in [
                vec!["HSET", key, "f", "v"],
                vec!["HGET", key, "f"],
                vec!["HDEL", key, "f"],
                vec!["HGETALL", key],
                vec!["HEXISTS", key, "f"],
                vec!["HLEN", key],
                vec!["HINCRBY", key, "f", "1"],
            ] {
                assert_eq!(s.exec_strs(&cmd), wrongtype(), "{cmd:?}");
            }
        }
    }

    #[test]
    fn other_types_reject_hashes() {
        let mut s = session();
        s.exec_strs(&["HSET", "h", "f", "v"]);
        assert_eq!(s.exec_strs(&["GET", "h"]), wrongtype());
        assert_eq!(s.exec_strs(&["LPUSH", "h", "x"]), wrongtype());
        assert_eq!(s.exec_strs(&["TYPE", "h"]), Value::Simple("hash".into()));
    }

    #[test]
    fn wrong_argument_counts() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["HSET", "h"]), arity_error("hset"));
        assert_eq!(s.exec_strs(&["HSET", "h", "f"]), arity_error("hset"));
        assert_eq!(
            s.exec_strs(&["HSET", "h", "a", "1", "b"]),
            arity_error("hset")
        );
        assert_eq!(s.exec_strs(&["HGET", "h"]), arity_error("hget"));
        assert_eq!(s.exec_strs(&["HDEL", "h"]), arity_error("hdel"));
        assert_eq!(s.exec_strs(&["HGETALL"]), arity_error("hgetall"));
        assert_eq!(s.exec_strs(&["HEXISTS", "h"]), arity_error("hexists"));
        assert_eq!(s.exec_strs(&["HLEN"]), arity_error("hlen"));
        assert_eq!(s.exec_strs(&["HINCRBY", "h", "f"]), arity_error("hincrby"));
    }

    #[test]
    fn hashes_expire_like_any_key() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["HSET", "h", "f", "v"]);
        s.exec_strs(&["PEXPIRE", "h", "100"]);
        s.exec_strs(&["HSET", "h", "g", "w"]);
        assert_eq!(s.exec_strs(&["PTTL", "h"]), int(100));
        clock.advance(101);
        assert_eq!(s.exec_strs(&["HLEN", "h"]), int(0));
        assert_eq!(s.exec_strs(&["HGETALL", "h"]), flat(&[]));
    }
}
