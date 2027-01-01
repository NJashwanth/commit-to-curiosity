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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    /// Random interleavings of up to five transactions. Serializable must
    /// always produce a serializable history; snapshot isolation may only
    /// show G2 (write skew), never G-single, G1c or G0.
    #[test]
    fn interleavings(txns in proptest::collection::vec(proptest::collection::vec(op(), 1..5), 2..6), schedule in proptest::collection::vec(0usize..6, 0..40), level in 1usize..3) {
        let level = IsolationLevel::ALL[level];
        let db = Db::new(Config { record_history: true, ..Config::default() });
        let mut t0 = db.begin(IsolationLevel::ReadCommitted);
        for k in 0u8..4 { t0.put(&[k], &[0]).unwrap(); }
        t0.commit().unwrap();
        let mut live: Vec<_> = txns.iter().map(|_| None).collect();
        let mut pc = vec![0usize; txns.len()];
        let mut run = |i: usize, live: &mut Vec<Option<tiny_mvcc::txn::Txn>>, pc: &mut Vec<usize>| {
            if pc[i] > txns[i].len() { return; }
            let t = live[i].get_or_insert_with(|| db.begin(level));
            if pc[i] == txns[i].len() {
                let _ = t.commit();
                pc[i] += 1;
                return;
            }
            let _ = match txns[i][pc[i]] {
                Op::Get(k) => t.get(&[k]).map(|_| ()),
                Op::Put(k) => t.put(&[k], &[i as u8]),
                Op::Del(k) => t.delete(&[k]).map(|_| ()),
                Op::Scan(a, b) => t.scan(&KeyRange::new(&[a], &[b])).map(|_| ()),
            };
            pc[i] += 1;
        };
        for s in schedule { run(s % txns.len(), &mut live, &mut pc); }
        for i in 0..txns.len() { while pc[i] <= txns[i].len() { run(i, &mut live, &mut pc); } }
        drop(live);
        let r = check(&db.history().unwrap());
        if level == IsolationLevel::Serializable {
            prop_assert!(r.serializable(), "{}", r);
        } else {
            prop_assert_eq!(r.g0 + r.g1c + r.g_single + r.g1a, 0, "{}", r);
        }
    }
}
