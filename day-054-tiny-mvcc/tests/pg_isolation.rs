//! Replays each ported PostgreSQL isolation spec and requires output that is
//! byte-identical to PostgreSQL's expected file, plus a serializable history
//! for every permutation run at SERIALIZABLE.

use tiny_mvcc::spec::{compare, parse_spec, replay};

fn run(name: &str) -> tiny_mvcc::spec::Replay {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/specs");
    let spec = std::fs::read_to_string(format!("{dir}/{name}.spec")).unwrap();
    let expected = std::fs::read_to_string(format!("{dir}/expected/{name}.out")).unwrap();
    let r = replay(&parse_spec(&spec).unwrap()).unwrap();
    let c = compare(&r.output, &expected);
    assert!(c.identical, "{name}: {}/{} permutations match; first difference: {:?}", c.matching, c.permutations, c.first_diff);
    r
}

macro_rules! serializable_spec {
    ($($test:ident => $name:expr),* $(,)?) => {$(
        #[test]
        fn $test() {
            let r = run($name);
            assert!(r.reports.iter().all(|x| x.serializable()), "{}", $name);
        }
    )*};
}

serializable_spec! {
    simple_write_skew => "simple-write-skew",
    classroom_scheduling => "classroom-scheduling",
    two_ids => "two-ids",
    receipt_report => "receipt-report",
    temporal_range_integrity => "temporal-range-integrity",
    referential_integrity => "referential-integrity",
    total_cash => "total-cash",
    project_manager => "project-manager",
    read_only_anomaly_2 => "read-only-anomaly-2",
    read_only_anomaly_3 => "read-only-anomaly-3",
    predicate_lock_hot_tuple => "predicate-lock-hot-tuple",
    update_conflict_out => "update-conflict-out",
}

#[test]
fn read_only_anomaly_under_repeatable_read() {
    // REPEATABLE READ is plain snapshot isolation: PostgreSQL lets the
    // anomaly through, and so does tiny-mvcc. The checker sees the cycle.
    let r = run("read-only-anomaly");
    assert_eq!(r.reports.len(), 1);
    assert_eq!(r.reports[0].g2, 1, "{}", r.reports[0]);
}
