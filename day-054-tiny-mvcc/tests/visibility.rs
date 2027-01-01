//! Property tests: a snapshot sees exactly the state as of the moment it
//! began, and vacuum never removes a version a running snapshot can see.

use proptest::prelude::*;
use std::collections::BTreeMap;
use tiny_mvcc::storage::KeyRange;
use tiny_mvcc::txn::{Config, Db, IsolationLevel};

#[derive(Clone, Debug)]
enum Op {
    Write(u8, Option<u8>),
    Open,
    Aborted(u8, u8),
    Vacuum,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0u8..6, proptest::option::of(any::<u8>())).prop_map(|(k, v)| Op::Write(k, v)),
        1 => Just(Op::Open),
        1 => (0u8..6, any::<u8>()).prop_map(|(k, v)| Op::Aborted(k, v)),
        1 => Just(Op::Vacuum),
    ]
}

proptest! {
    #[test]
    fn snapshots_see_their_moment(ops in proptest::collection::vec(op(), 1..60)) {
        let db = Db::new(Config { gc_interval: 3, ..Config::default() });
        let mut model: BTreeMap<u8, u8> = BTreeMap::new();
        let mut open = Vec::new();
        for op in ops {
            match op {
                Op::Write(k, v) => {
                    let mut t = db.begin(IsolationLevel::ReadCommitted);
                    match v {
                        Some(v) => { t.put(&[k], &[v]).unwrap(); model.insert(k, v); }
                        None => { t.delete(&[k]).unwrap(); model.remove(&k); }
                    }
                    t.commit().unwrap();
                }
                Op::Open => open.push((db.begin(IsolationLevel::SnapshotIsolation), model.clone())),
                Op::Aborted(k, v) => {
                    let mut t = db.begin(IsolationLevel::ReadCommitted);
                    t.put(&[k], &[v]).unwrap();
                    t.rollback();
                }
                Op::Vacuum => {
                    tiny_mvcc::gc::vacuum(&db);
                }
            }
        }
        for (mut t, expect) in open {
            for k in 0u8..6 {
                prop_assert_eq!(t.get(&[k]).unwrap(), expect.get(&k).map(|v| vec![*v]));
            }
            let rows = t.scan(&KeyRange::all()).unwrap();
            let got: Vec<(u8, u8)> = rows.iter().map(|(k, v)| (k[0], v[0])).collect();
            let want: Vec<(u8, u8)> = expect.into_iter().collect();
            prop_assert_eq!(got, want);
        }
    }
}
