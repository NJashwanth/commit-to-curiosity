//! Scripted two- and three-transaction demos of the classic anomalies, run
//! step by step at a chosen isolation level, with the checker's verdict.

use crate::checker::check;
use crate::storage::KeyRange;
use crate::txn::{Config, Db, IsolationLevel, Txn, TxnOptions};
use std::io::Write;
use std::sync::Arc;

/// The demo names.
pub const DEMOS: [&str; 5] = ["write-skew", "lost-update", "read-skew", "phantom", "read-only"];

struct Script<'a> {
    db: Arc<Db>,
    t: Vec<Txn>,
    out: &'a mut dyn Write,
}

impl Script<'_> {
    fn say(&mut self, s: String) {
        let _ = writeln!(self.out, "  {s}");
    }

    fn begin(&mut self, level: IsolationLevel, read_only: bool) {
        let t = self.db.begin_with(TxnOptions { level, read_only });
        self.t.push(t);
    }

    fn get(&mut self, i: usize, key: &str) -> Option<String> {
        let r = self.t[i].get(key.as_bytes());
        match r {
            Ok(v) => {
                let v = v.map(|v| String::from_utf8_lossy(&v).into_owned());
                self.say(format!("T{} reads {key} = {}", i + 1, v.as_deref().unwrap_or("(none)")));
                v
            }
            Err(e) => {
                self.say(format!("T{} reads {key}: ERROR {e}", i + 1));
                None
            }
        }
    }

    fn count(&mut self, i: usize, lo: &str, hi: &str) -> usize {
        match self.t[i].scan(&KeyRange::new(lo.as_bytes(), hi.as_bytes())) {
            Ok(rows) => {
                self.say(format!("T{} counts [{lo}, {hi}): {}", i + 1, rows.len()));
                rows.len()
            }
            Err(e) => {
                self.say(format!("T{} counts [{lo}, {hi}): ERROR {e}", i + 1));
                0
            }
        }
    }

    fn put(&mut self, i: usize, key: &str, v: &str) -> bool {
        match self.t[i].put(key.as_bytes(), v.as_bytes()) {
            Ok(()) => {
                self.say(format!("T{} writes {key} = {v}", i + 1));
                true
            }
            Err(e) => {
                self.say(format!("T{} writes {key} = {v}: ERROR {e}", i + 1));
                false
            }
        }
    }

    fn commit(&mut self, i: usize) -> bool {
        match self.t[i].commit() {
            Ok(_) => {
                self.say(format!("T{} commits", i + 1));
                true
            }
            Err(e) => {
                self.say(format!("T{} commit: ERROR {e}", i + 1));
                false
            }
        }
    }

    fn state(&mut self, keys: &[&str]) -> Vec<String> {
        let mut t = self.db.begin(IsolationLevel::SnapshotIsolation);
        let vals: Vec<String> = keys
            .iter()
            .map(|k| t.get(k.as_bytes()).unwrap().map(|v| String::from_utf8_lossy(&v).into_owned()).unwrap_or_default())
            .collect();
        t.commit().unwrap();
        vals
    }

    fn verdict(&mut self) {
        let r = check(&self.db.history().unwrap());
        let _ = writeln!(self.out, "checker: {r}");
        for (a, cycle) in &r.examples {
            let label = |id: &u64| match self.t.iter().position(|t| t.id() == *id) {
                Some(i) => format!("T{}", i + 1),
                None => format!("txn {id}"),
            };
            let mut c: Vec<String> = cycle.iter().map(label).collect();
            c.push(c[0].clone());
            let _ = writeln!(self.out, "  {a} cycle: {}", c.join(" -> "));
        }
        if r.serializable() {
            let _ = writeln!(self.out, "  serializable: the committed transactions have an equivalent serial order");
        }
    }
}

fn setup(pairs: &[(&str, &str)]) -> Arc<Db> {
    let db = Db::new(Config { record_history: true, ..Config::default() });
    let mut t = db.begin(IsolationLevel::ReadCommitted);
    for (k, v) in pairs {
        t.put(k.as_bytes(), v.as_bytes()).unwrap();
    }
    t.commit().unwrap();
    db
}

/// Runs one demo. Returns false for an unknown name.
pub fn run(name: &str, level: IsolationLevel, out: &mut dyn Write) -> bool {
    let _ = writeln!(out, "{name} at {}", level.short());
    match name {
        "write-skew" => {
            // Two doctors at a fictional clinic; at least one must stay on call.
            let db = setup(&[("oncall/alice", "on"), ("oncall/bob", "on")]);
            let mut s = Script { db, t: vec![], out };
            s.begin(level, false);
            s.begin(level, false);
            for (i, me) in [(0, "alice"), (1, "bob")] {
                let a = s.get(i, "oncall/alice");
                let b = s.get(i, "oncall/bob");
                if a.as_deref() == Some("on") && b.as_deref() == Some("on") {
                    s.put(i, &format!("oncall/{me}"), "off");
                }
            }
            s.commit(0);
            s.commit(1);
            let v = s.state(&["oncall/alice", "oncall/bob"]);
            let on = v.iter().filter(|x| *x == "on").count();
            s.say(format!("final: alice={} bob={} -> {on} doctor(s) on call", v[0], v[1]));
            s.verdict();
        }
        "lost-update" => {
            let db = setup(&[("counter", "10")]);
            let mut s = Script { db, t: vec![], out };
            s.begin(level, false);
            s.begin(level, false);
            let a: i64 = s.get(0, "counter").unwrap_or_default().parse().unwrap_or(0);
            let b: i64 = s.get(1, "counter").unwrap_or_default().parse().unwrap_or(0);
            s.put(0, "counter", &(a + 1).to_string());
            s.commit(0);
            if s.put(1, "counter", &(b + 1).to_string()) {
                s.commit(1);
            }
            let v = s.state(&["counter"]);
            s.say(format!("final: counter={} (two increments of 10)", v[0]));
            s.verdict();
        }
        "read-skew" => {
            let db = setup(&[("acct/checking", "50"), ("acct/savings", "50")]);
            let mut s = Script { db, t: vec![], out };
            s.begin(level, false);
            s.begin(level, false);
            let c: i64 = s.get(0, "acct/checking").unwrap_or_default().parse().unwrap_or(0);
            s.put(1, "acct/checking", "10");
            s.put(1, "acct/savings", "90");
            s.commit(1);
            let v: i64 = s.get(0, "acct/savings").unwrap_or_default().parse().unwrap_or(0);
            s.commit(0);
            s.say(format!("T1 saw a total of {} (the real total is always 100)", c + v));
            s.verdict();
        }
        "phantom" => {
            // Room 7 must never be double booked in one hour.
            let db = setup(&[("room/7/09:00", "standup")]);
            let mut s = Script { db, t: vec![], out };
            s.begin(level, false);
            s.begin(level, false);
            for (i, who) in [(0, "carol"), (1, "dave")] {
                if s.count(i, "room/7/13:00", "room/7/14:00") == 0 {
                    s.put(i, &format!("room/7/13:{}", if i == 0 { "00" } else { "30" }), who);
                }
            }
            s.commit(0);
            s.commit(1);
            let mut t = s.db.begin(IsolationLevel::SnapshotIsolation);
            let n = t.scan(&KeyRange::new(b"room/7/13:00", b"room/7/14:00")).unwrap().len();
            t.commit().unwrap();
            s.say(format!("final: {n} booking(s) between 13:00 and 14:00"));
            s.verdict();
        }
        "read-only" => {
            // Fekete, O'Neil and O'Neil (2004): a read-only report sees a
            // state no serial order produces. T2 withdraws 10 from x and
            // charges a 1 fee if x + y would go negative; T1 deposits 20 in y;
            // T3 reports x and y in between.
            let db = setup(&[("x", "0"), ("y", "0")]);
            let mut s = Script { db, t: vec![], out };
            s.begin(level, false);
            let x: i64 = s.get(0, "x").unwrap_or_default().parse().unwrap_or(0);
            let y: i64 = s.get(0, "y").unwrap_or_default().parse().unwrap_or(0);
            s.begin(level, false);
            s.get(1, "y");
            s.put(1, "y", "20");
            s.commit(1);
            s.begin(level, true);
            let rx = s.get(2, "x");
            let ry = s.get(2, "y");
            s.commit(2);
            s.say(format!("T3 reported x={} y={}", rx.unwrap_or_default(), ry.unwrap_or_default()));
            let fee = if x + y - 10 < 0 { 11 } else { 10 };
            if s.put(0, "x", &(x - fee).to_string()) {
                s.commit(0);
            }
            let v = s.state(&["x", "y"]);
            s.say(format!("final: x={} y={}", v[0], v[1]));
            s.verdict();
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use IsolationLevel::*;

    fn text(name: &str, level: IsolationLevel) -> String {
        let mut buf = Vec::new();
        assert!(run(name, level, &mut buf));
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn demos_show_each_level() {
        assert!(text("write-skew", SnapshotIsolation).contains("0 doctor(s) on call"));
        assert!(text("write-skew", Serializable).contains("read/write dependencies"));
        assert!(text("lost-update", ReadCommitted).contains("counter=11"));
        assert!(text("lost-update", SnapshotIsolation).contains("concurrent update"));
        assert!(text("read-skew", ReadCommitted).contains("total of 140"));
        assert!(text("read-skew", SnapshotIsolation).contains("total of 100"));
        assert!(text("phantom", SnapshotIsolation).contains("2 booking(s)"));
        assert!(text("phantom", Serializable).contains("1 booking(s)"));
        let ro = text("read-only", SnapshotIsolation);
        assert!(ro.contains("T3 reported x=0 y=20") && ro.contains("x=-11"), "{ro}");
        assert!(text("read-only", Serializable).contains("ERROR"));
        assert!(text("read-only", SnapshotIsolation).contains("G2"));
        assert!(!run("nope", Serializable, &mut Vec::new()));
    }
}
