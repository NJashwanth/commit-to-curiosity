//! Property test: any history where transactions run one at a time is
//! serializable, whatever they read and write.

use proptest::prelude::*;
use tiny_mvcc::checker::check;
use tiny_mvcc::storage::KeyRange;
use tiny_mvcc::txn::{Config, Db, IsolationLevel};

#[derive(Clone, Debug)]
enum Op {
    Get(u8),
    Put(u8),
    Del(u8),
    Scan(u8, u8),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0u8..8).prop_map(Op::Get),
        (0u8..8).prop_map(Op::Put),
        (0u8..8).prop_map(Op::Del),
        (0u8..8, 0u8..8).prop_map(|(a, b)| Op::Scan(a.min(b), a.max(b) + 1)),
    ]
}

proptest! {
    #[test]
    fn serial_histories_are_serializable(txns in proptest::collection::vec(proptest::collection::vec(op(), 1..6), 1..25), level in 0usize..3) {
        let db = Db::new(Config { record_history: true, ..Config::default() });
        for ops in txns {
            let mut t = db.begin(IsolationLevel::ALL[level]);
            for op in ops {
                match op {
                    Op::Get(k) => { t.get(&[k]).unwrap(); }
                    Op::Put(k) => t.put(&[k], &[1]).unwrap(),
                    Op::Del(k) => { t.delete(&[k]).unwrap(); }
                    Op::Scan(a, b) => { t.scan(&KeyRange::new(&[a], &[b])).unwrap(); }
                }
            }
            t.commit().unwrap();
        }
        let r = check(&db.history().unwrap());
        prop_assert!(r.serializable(), "{}", r);
    }
}
