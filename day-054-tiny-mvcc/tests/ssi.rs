//! End-to-end SSI behavior through the public API.

use std::sync::Arc;
use tiny_mvcc::checker::check;
use tiny_mvcc::storage::KeyRange;
use tiny_mvcc::txn::{Config, Db, Error, IsolationLevel::*, TxnOptions};

fn db() -> Arc<Db> {
    Db::new(Config { record_history: true, ..Config::default() })
}

fn load(db: &Arc<Db>, pairs: &[(&str, &str)]) {
    let mut t = db.begin(ReadCommitted);
    for (k, v) in pairs {
        t.put(k.as_bytes(), v.as_bytes()).unwrap();
    }
    t.commit().unwrap();
}

fn is_ssi(e: &Error) -> bool {
    matches!(e, Error::Serialization(_))
}

#[test]
fn write_skew_is_caught() {
    let db = db();
    load(&db, &[("shift/alice", "on"), ("shift/bob", "on")]);
    let mut a = db.begin(Serializable);
    let mut b = db.begin(Serializable);
    assert!(a.is_tracked());
    assert_eq!(a.scan(&KeyRange::prefix(b"shift/")).unwrap().len(), 2);
    assert_eq!(b.scan(&KeyRange::prefix(b"shift/")).unwrap().len(), 2);
    a.put(b"shift/alice", b"off").unwrap();
    b.put(b"shift/bob", b"off").unwrap();
    a.commit().unwrap();
    let e = b.commit().unwrap_err();
    assert!(is_ssi(&e), "{e:?}");
    assert!(e.to_string().contains("read/write dependencies"));
    let h = db.history().unwrap();
    assert!(check(&h).serializable());
    assert_eq!(db.stats.serialization_failures.load(std::sync::atomic::Ordering::Relaxed), 1);
    let (_, tracked, locks) = db.ssi_stats();
    assert_eq!((tracked, locks), (0, 0));
}

#[test]
fn phantom_insert_is_caught() {
    let db = db();
    load(&db, &[("room/101/09", "bob")]);
    let mut a = db.begin(Serializable);
    let mut b = db.begin(Serializable);
    let free = |t: &mut tiny_mvcc::txn::Txn| t.scan(&KeyRange::new(b"room/101/13", b"room/101/15")).unwrap().is_empty();
    assert!(free(&mut a));
    assert!(free(&mut b));
    a.insert(b"room/101/13", b"carol").unwrap();
    b.insert(b"room/101/14", b"dave").unwrap();
    // Each inserted into the range the other read: a cycle of two rw edges.
    // The first commit dooms the other.
    a.commit().unwrap();
    let e = b.commit().unwrap_err();
    assert!(is_ssi(&e), "{e:?}");
    // Under snapshot isolation both get the room.
    load(&db, &[]);
    let mut c = db.begin(SnapshotIsolation);
    let mut d = db.begin(SnapshotIsolation);
    assert_eq!(c.scan(&KeyRange::new(b"room/101/16", b"room/101/18")).unwrap().len(), 0);
    assert_eq!(d.scan(&KeyRange::new(b"room/101/16", b"room/101/18")).unwrap().len(), 0);
    c.insert(b"room/101/16", b"erin").unwrap();
    d.insert(b"room/101/17", b"frank").unwrap();
    c.commit().unwrap();
    d.commit().unwrap();
    let r = check(&db.history().unwrap());
    assert_eq!(r.g2, 1, "{r}");
}

#[test]
fn lost_update_is_a_write_conflict() {
    let db = db();
    load(&db, &[("x", "0")]);
    let mut a = db.begin(Serializable);
    let mut b = db.begin(Serializable);
    a.get(b"x").unwrap();
    b.get(b"x").unwrap();
    a.put(b"x", b"1").unwrap();
    b.put(b"x", b"1").unwrap();
    a.commit().unwrap();
    assert_eq!(b.commit(), Err(Error::WriteConflict));
}

#[test]
fn read_only_anomaly_is_caught() {
    // Fekete, O'Neil and O'Neil's batch example: T2 reads x and y, T1 writes
    // y and commits, T3 (read-only) reads x and y, then T2 writes x.
    let db = db();
    load(&db, &[("x", "0"), ("y", "0")]);
    let mut t2 = db.begin(Serializable);
    t2.get(b"x").unwrap();
    t2.get(b"y").unwrap();
    let mut t1 = db.begin(Serializable);
    t1.get(b"y").unwrap();
    t1.put(b"y", b"20").unwrap();
    t1.commit().unwrap();
    let mut t3 = db.begin_with(TxnOptions { level: Serializable, read_only: true });
    assert!(t3.is_tracked());
    t3.get(b"x").unwrap();
    t3.get(b"y").unwrap();
    t3.commit().unwrap();
    let r = t2.put(b"x", b"-11");
    assert!(matches!(r, Err(ref e) if is_ssi(e)), "{r:?}");
    assert!(check(&db.history().unwrap()).serializable());
}

#[test]
fn read_only_with_no_writers_is_safe_from_the_start() {
    let db = db();
    load(&db, &[("x", "1")]);
    let mut r = db.begin_with(TxnOptions { level: Serializable, read_only: true });
    assert!(!r.is_tracked());
    assert_eq!(r.get(b"x").unwrap(), Some(b"1".to_vec()));
    // A read-only transaction whose writers all commit harmlessly becomes
    // safe and stops taking locks.
    let mut w = db.begin(Serializable);
    let mut r2 = db.begin_with(TxnOptions { level: Serializable, read_only: true });
    assert!(r2.is_tracked());
    w.put(b"z", b"1").unwrap();
    w.commit().unwrap();
    r2.get(b"x").unwrap();
    assert!(!r2.is_tracked());
    assert_eq!(r2.put(b"x", b"2"), Err(Error::ReadOnly));
}

#[test]
fn index_scan_gap_locks_only_catch_inserts() {
    let db = db();
    load(&db, &[("t/1", "a"), ("t/2", "b")]);
    let gap = KeyRange::prefix(b"t/");
    // Reader looks up t/1 through the index; a writer updates t/2.
    let mut r = db.begin(Serializable);
    let rows = r.index_scan(&[KeyRange::new(b"t/1", b"t/1\0")], &gap).unwrap();
    assert_eq!(rows.len(), 1);
    let mut w = db.begin(Serializable);
    w.update(b"t/2", b"B").unwrap();
    assert!(!w.update(b"t/9", b"nope").unwrap());
    w.commit().unwrap();
    // No rw edge from the reader: it can still write what the writer read.
    r.put(b"t/3", b"c").unwrap();
    r.commit().unwrap();
    // A sequential scan predicate-locks the table: the same update conflicts.
    let mut r = db.begin(Serializable);
    assert_eq!(r.seq_scan(&gap).unwrap().len(), 3);
    let mut w = db.begin(Serializable);
    w.get(b"t/3").unwrap();
    w.update(b"t/2", b"BB").unwrap();
    w.commit().unwrap();
    // r -rw-> w (w changed what r scanned). r now writes t/3, which w read:
    // w -rw-> r, and w committed first, so r is the pivot.
    let e = r.update(b"t/3", b"C").unwrap_err();
    assert!(is_ssi(&e));
    assert_eq!(r.get(b"t/1"), Err(Error::Aborted));
}

#[test]
fn duplicate_insert_aborts() {
    let db = db();
    load(&db, &[("k", "1")]);
    let mut t = db.begin(Serializable);
    assert_eq!(t.insert(b"k", b"2"), Err(Error::Duplicate));
    assert!(!t.is_active());
    let mut u = db.begin(SnapshotIsolation);
    assert!(u.delete(b"k").unwrap());
    assert!(!u.delete(b"k").unwrap());
    u.insert(b"k", b"3").unwrap();
    u.commit().unwrap();
}

#[test]
fn concurrent_doctors_stay_serializable() {
    // Eight threads run the on-call write skew over 16 pairs, retrying on
    // failure; the history must be serializable and every pair keeps a doctor.
    let db = db();
    let mut pairs = vec![];
    for p in 0..16 {
        pairs.push((format!("oncall/{p:02}/a"), "1".to_string()));
        pairs.push((format!("oncall/{p:02}/b"), "1".to_string()));
    }
    let refs: Vec<(&str, &str)> = pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    load(&db, &refs);
    let handles: Vec<_> = (0..8u64)
        .map(|seed| {
            let db = Arc::clone(&db);
            std::thread::spawn(move || {
                let mut x = seed * 7919 + 1;
                for i in 0..300u64 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let p = x % 16;
                    let me = if (x >> 8) % 2 == 0 { "a" } else { "b" };
                    let mut t = db.begin(Serializable);
                    let res = (|| {
                        let on = t.scan(&KeyRange::prefix(format!("oncall/{p:02}/").as_bytes()))?;
                        let count = on.iter().filter(|(_, v)| v == b"1").count();
                        let key = format!("oncall/{p:02}/{me}");
                        if i % 2 == 0 && count == 2 {
                            t.put(key.as_bytes(), b"0")?;
                        } else if i % 2 == 1 {
                            t.put(key.as_bytes(), b"1")?;
                        }
                        t.commit()
                    })();
                    if res.is_err() {
                        t.rollback();
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let mut r = db.begin(SnapshotIsolation);
    for p in 0..16 {
        let on = r.scan(&KeyRange::prefix(format!("oncall/{p:02}/").as_bytes())).unwrap();
        assert!(on.iter().any(|(_, v)| v == b"1"), "pair {p} has nobody on call");
    }
    let report = check(&db.history().unwrap());
    assert!(report.serializable(), "{report}");
    assert!(report.edges[2] > 0);
    let (_, tracked, locks) = db.ssi_stats();
    assert_eq!((tracked, locks), (0, 0));
}

#[test]
fn deferrable_waits_for_a_safe_snapshot() {
    let db = db();
    load(&db, &[("x", "0"), ("y", "0")]);
    // No writers running: ready at once.
    let mut d = db.begin_deferrable();
    assert!(!d.is_waiting());
    assert!(d.try_ready());
    d.commit().unwrap();
    // A running writer that ends harmlessly: safe once it commits.
    let mut w = db.begin(Serializable);
    let mut d = db.begin_deferrable();
    assert!(d.is_waiting());
    assert_eq!(d.get(b"x"), Err(Error::WouldBlock));
    assert!(d.is_active());
    w.put(b"z", b"1").unwrap();
    w.commit().unwrap();
    assert!(d.try_ready());
    assert!(!d.is_tracked());
    assert_eq!(d.get(b"z").unwrap(), None, "the snapshot predates the writer's commit");
    d.commit().unwrap();
    // The read-only anomaly: the first snapshot is unsafe, so it retries
    // with a new one taken after the writer committed.
    let mut t2 = db.begin(Serializable);
    t2.get(b"x").unwrap();
    t2.get(b"y").unwrap();
    let mut t1 = db.begin(Serializable);
    t1.put(b"y", b"20").unwrap();
    t1.commit().unwrap();
    let mut d = db.begin_deferrable();
    assert!(d.is_waiting());
    t2.put(b"x", b"-11").unwrap();
    t2.commit().unwrap();
    d.wait_ready();
    assert_eq!(d.get(b"x").unwrap(), Some(b"-11".to_vec()));
    assert_eq!(d.get(b"y").unwrap(), Some(b"20".to_vec()));
    d.commit().unwrap();
    assert!(check(&db.history().unwrap()).serializable());
    assert!(!Error::WouldBlock.to_string().is_empty());
}
