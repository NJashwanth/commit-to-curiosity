//! List commands: LPUSH, RPUSH, LPOP, RPOP, LRANGE, LLEN, LINDEX.
//!
//! As in Redis, a list that becomes empty is deleted along with its key.

use std::collections::VecDeque;

use super::{not_integer, parse_i64, spec, wrong_arity, wspec, Spec};
use crate::db::{Db, Object};
use crate::resp::Value;

pub const COMMANDS: &[Spec] = &[
    wspec("lpush", -3, lpush),
    wspec("rpush", -3, rpush),
    wspec("lpop", -2, lpop),
    wspec("rpop", -2, rpop),
    spec("lrange", 4, lrange),
    spec("llen", 2, llen),
    spec("lindex", 3, lindex),
];

/// LPUSH pushes each value onto the head in turn, so `LPUSH k 1 2 3` leaves
/// the list as `3 2 1`.
fn push(db: &mut Db, args: &[Vec<u8>], front: bool) -> Value {
    let add = |list: &mut VecDeque<Vec<u8>>| {
        for value in &args[2..] {
            if front {
                list.push_front(value.clone());
            } else {
                list.push_back(value.clone());
            }
        }
        list.len() as i64
    };
    match db.get_list_mut(&args[1]) {
        Err(e) => e,
        Ok(Some(list)) => Value::Integer(add(list)),
        Ok(None) => {
            let mut list = VecDeque::new();
            let len = add(&mut list);
            db.insert(args[1].clone(), Object::List(list));
            Value::Integer(len)
        }
    }
}

fn lpush(db: &mut Db, args: &[Vec<u8>]) -> Value {
    push(db, args, true)
}

fn rpush(db: &mut Db, args: &[Vec<u8>]) -> Value {
    push(db, args, false)
}

/// LPOP / RPOP key [count]
fn pop(db: &mut Db, args: &[Vec<u8>], front: bool, name: &str) -> Value {
    if args.len() > 3 {
        return wrong_arity(name);
    }
    let count = match args.get(2) {
        None => None,
        Some(raw) => match parse_i64(raw) {
            Some(n) if n >= 0 => Some(n as usize),
            // Real Redis uses this one message for negative and non-numeric counts.
            _ => return Value::error("ERR value is out of range, must be positive"),
        },
    };
    let take = |list: &mut VecDeque<Vec<u8>>| {
        if front {
            list.pop_front()
        } else {
            list.pop_back()
        }
    };
    let (reply, emptied) = match db.get_list_mut(&args[1]) {
        Err(e) => return e,
        Ok(None) => {
            return if count.is_some() {
                Value::NullArray
            } else {
                Value::Null
            }
        }
        Ok(Some(list)) => {
            let reply = match count {
                None => take(list).map_or(Value::Null, Value::Bulk),
                Some(n) => Value::Array(
                    std::iter::from_fn(|| take(list))
                        .take(n)
                        .map(Value::Bulk)
                        .collect(),
                ),
            };
            (reply, list.is_empty())
        }
    };
    if emptied {
        db.remove(&args[1]);
    }
    reply
}

fn lpop(db: &mut Db, args: &[Vec<u8>]) -> Value {
    pop(db, args, true, "lpop")
}

fn rpop(db: &mut Db, args: &[Vec<u8>]) -> Value {
    pop(db, args, false, "rpop")
}

/// Resolves LRANGE's possibly negative, possibly out of range bounds into an
/// inclusive index range, or `None` if it selects nothing.
fn resolve_range(start: i64, stop: i64, len: usize) -> Option<(usize, usize)> {
    let len = len as i64;
    let start = if start < 0 {
        (len + start).max(0)
    } else {
        start
    };
    let stop = if stop < 0 {
        len + stop
    } else {
        stop.min(len - 1)
    };
    (start <= stop && start < len).then_some((start as usize, stop as usize))
}

fn lrange(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let (Some(start), Some(stop)) = (parse_i64(&args[2]), parse_i64(&args[3])) else {
        return not_integer();
    };
    match db.get_list_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Array(vec![]),
        Ok(Some(list)) => match resolve_range(start, stop, list.len()) {
            None => Value::Array(vec![]),
            Some((from, to)) => {
                Value::Array(list.range(from..=to).cloned().map(Value::Bulk).collect())
            }
        },
    }
}

fn llen(db: &mut Db, args: &[Vec<u8>]) -> Value {
    match db.get_list_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Integer(0),
        Ok(Some(list)) => Value::Integer(list.len() as i64),
    }
}

fn lindex(db: &mut Db, args: &[Vec<u8>]) -> Value {
    let Some(index) = parse_i64(&args[2]) else {
        return not_integer();
    };
    match db.get_list_mut(&args[1]) {
        Err(e) => e,
        Ok(None) => Value::Null,
        Ok(Some(list)) => {
            let len = list.len() as i64;
            let i = if index < 0 { len + index } else { index };
            if (0..len).contains(&i) {
                Value::Bulk(list[i as usize].clone())
            } else {
                Value::Null
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_range;
    use crate::commands::tests::{session, session_with_clock};
    use crate::db::wrongtype;
    use crate::resp::Value;

    fn int(n: i64) -> Value {
        Value::Integer(n)
    }

    fn list(items: &[&str]) -> Value {
        Value::Array(items.iter().map(|i| Value::bulk(*i)).collect())
    }

    fn arity_error(name: &str) -> Value {
        Value::error(format!(
            "ERR wrong number of arguments for '{name}' command"
        ))
    }

    #[test]
    fn lpush_reverses_and_rpush_keeps_order() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["LPUSH", "days", "22", "21", "20"]), int(3));
        assert_eq!(
            s.exec_strs(&["LRANGE", "days", "0", "-1"]),
            list(&["20", "21", "22"])
        );
        assert_eq!(s.exec_strs(&["RPUSH", "days", "23", "24"]), int(5));
        assert_eq!(
            s.exec_strs(&["LRANGE", "days", "0", "-1"]),
            list(&["20", "21", "22", "23", "24"])
        );
        assert_eq!(s.exec_strs(&["LPUSH", "days", "19"]), int(6));
        assert_eq!(s.exec_strs(&["LLEN", "days"]), int(6));
    }

    #[test]
    fn pop_without_count() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a", "b", "c"]);
        assert_eq!(s.exec_strs(&["LPOP", "l"]), Value::bulk("a"));
        assert_eq!(s.exec_strs(&["RPOP", "l"]), Value::bulk("c"));
        assert_eq!(s.exec_strs(&["LPOP", "l"]), Value::bulk("b"));
        assert_eq!(s.exec_strs(&["LPOP", "l"]), Value::Null);
        assert_eq!(s.exec_strs(&["RPOP", "l"]), Value::Null);
    }

    #[test]
    fn pop_with_count() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a", "b", "c", "d"]);
        assert_eq!(s.exec_strs(&["LPOP", "l", "2"]), list(&["a", "b"]));
        assert_eq!(s.exec_strs(&["RPOP", "l", "5"]), list(&["d", "c"]));
        assert_eq!(s.exec_strs(&["EXISTS", "l"]), int(0));
        assert_eq!(s.exec_strs(&["LPOP", "l", "2"]), Value::NullArray);
        s.exec_strs(&["RPUSH", "l", "x"]);
        assert_eq!(s.exec_strs(&["LPOP", "l", "0"]), list(&[]));
        assert_eq!(s.exec_strs(&["LLEN", "l"]), int(1));
    }

    #[test]
    fn pop_errors() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a"]);
        assert_eq!(
            s.exec_strs(&["LPOP", "l", "-1"]),
            Value::error("ERR value is out of range, must be positive")
        );
        assert_eq!(
            s.exec_strs(&["RPOP", "l", "x"]),
            Value::error("ERR value is out of range, must be positive")
        );
        assert_eq!(s.exec_strs(&["LPOP", "l", "1", "2"]), arity_error("lpop"));
        assert_eq!(s.exec_strs(&["RPOP", "l", "1", "2"]), arity_error("rpop"));
        assert_eq!(s.exec_strs(&["LPOP"]), arity_error("lpop"));
        assert_eq!(s.exec_strs(&["LLEN", "l"]), int(1));
    }

    #[test]
    fn emptied_lists_disappear() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "only"]);
        s.exec_strs(&["LPOP", "l"]);
        assert_eq!(s.exec_strs(&["EXISTS", "l"]), int(0));
        assert_eq!(s.exec_strs(&["TYPE", "l"]), Value::Simple("none".into()));
        assert_eq!(s.exec_strs(&["DBSIZE"]), int(0));
    }

    #[test]
    fn lrange_bounds() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a", "b", "c", "d", "e"]);
        let r =
            |s: &mut crate::session::Session, a: &str, b: &str| s.exec_strs(&["LRANGE", "l", a, b]);
        assert_eq!(r(&mut s, "0", "0"), list(&["a"]));
        assert_eq!(r(&mut s, "1", "3"), list(&["b", "c", "d"]));
        assert_eq!(r(&mut s, "-2", "-1"), list(&["d", "e"]));
        assert_eq!(r(&mut s, "-100", "100"), list(&["a", "b", "c", "d", "e"]));
        assert_eq!(r(&mut s, "3", "1"), list(&[]));
        assert_eq!(r(&mut s, "5", "10"), list(&[]));
        assert_eq!(r(&mut s, "0", "-100"), list(&[]));
        assert_eq!(s.exec_strs(&["LRANGE", "missing", "0", "-1"]), list(&[]));
    }

    #[test]
    fn range_resolution() {
        assert_eq!(resolve_range(0, -1, 5), Some((0, 4)));
        assert_eq!(resolve_range(-3, -2, 5), Some((2, 3)));
        assert_eq!(resolve_range(2, 100, 5), Some((2, 4)));
        assert_eq!(resolve_range(4, 2, 5), None);
        assert_eq!(resolve_range(0, -1, 0), None);
        assert_eq!(resolve_range(7, 9, 5), None);
    }

    #[test]
    fn lindex_positive_negative_and_out_of_range() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a", "b", "c"]);
        assert_eq!(s.exec_strs(&["LINDEX", "l", "0"]), Value::bulk("a"));
        assert_eq!(s.exec_strs(&["LINDEX", "l", "2"]), Value::bulk("c"));
        assert_eq!(s.exec_strs(&["LINDEX", "l", "-1"]), Value::bulk("c"));
        assert_eq!(s.exec_strs(&["LINDEX", "l", "-3"]), Value::bulk("a"));
        assert_eq!(s.exec_strs(&["LINDEX", "l", "3"]), Value::Null);
        assert_eq!(s.exec_strs(&["LINDEX", "l", "-4"]), Value::Null);
        assert_eq!(s.exec_strs(&["LINDEX", "missing", "0"]), Value::Null);
    }

    #[test]
    fn llen_of_missing_key_is_zero() {
        assert_eq!(session().exec_strs(&["LLEN", "nope"]), int(0));
    }

    #[test]
    fn index_and_range_arguments_must_be_integers() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a"]);
        let bad = Value::error("ERR value is not an integer or out of range");
        assert_eq!(s.exec_strs(&["LINDEX", "l", "x"]), bad);
        assert_eq!(s.exec_strs(&["LRANGE", "l", "0", "x"]), bad);
        assert_eq!(s.exec_strs(&["LRANGE", "l", "x", "1"]), bad);
    }

    #[test]
    fn wrong_type_errors_on_every_list_command() {
        let mut s = session();
        s.exec_strs(&["SET", "str", "v"]);
        for cmd in [
            vec!["LPUSH", "str", "x"],
            vec!["RPUSH", "str", "x"],
            vec!["LPOP", "str"],
            vec!["RPOP", "str"],
            vec!["LPOP", "str", "2"],
            vec!["LRANGE", "str", "0", "-1"],
            vec!["LLEN", "str"],
            vec!["LINDEX", "str", "0"],
        ] {
            assert_eq!(s.exec_strs(&cmd), wrongtype(), "{cmd:?}");
        }
        assert_eq!(s.exec_strs(&["GET", "str"]), Value::bulk("v"));
    }

    #[test]
    fn string_commands_reject_lists() {
        let mut s = session();
        s.exec_strs(&["RPUSH", "l", "a"]);
        assert_eq!(s.exec_strs(&["GET", "l"]), wrongtype());
        assert_eq!(s.exec_strs(&["APPEND", "l", "x"]), wrongtype());
        assert_eq!(s.exec_strs(&["TYPE", "l"]), Value::Simple("list".into()));
        // SET replaces a list outright.
        assert_eq!(s.exec_strs(&["SET", "l", "now a string"]), Value::ok());
        assert_eq!(s.exec_strs(&["LLEN", "l"]), wrongtype());
    }

    #[test]
    fn wrong_argument_counts() {
        let mut s = session();
        assert_eq!(s.exec_strs(&["LPUSH", "l"]), arity_error("lpush"));
        assert_eq!(s.exec_strs(&["RPUSH"]), arity_error("rpush"));
        assert_eq!(s.exec_strs(&["LRANGE", "l", "0"]), arity_error("lrange"));
        assert_eq!(s.exec_strs(&["LLEN"]), arity_error("llen"));
        assert_eq!(s.exec_strs(&["LINDEX", "l"]), arity_error("lindex"));
    }

    #[test]
    fn push_keeps_the_ttl_and_lists_expire() {
        let (mut s, clock) = session_with_clock();
        s.exec_strs(&["RPUSH", "l", "a"]);
        s.exec_strs(&["EXPIRE", "l", "10"]);
        s.exec_strs(&["RPUSH", "l", "b"]);
        assert_eq!(s.exec_strs(&["TTL", "l"]), int(10));
        clock.advance(10_001);
        assert_eq!(s.exec_strs(&["LLEN", "l"]), int(0));
        assert_eq!(s.exec_strs(&["RPUSH", "l", "fresh"]), int(1));
        assert_eq!(s.exec_strs(&["TTL", "l"]), int(-1));
    }
}
