use std::path::Path;
use tiny_kyber::acvp::{run_dir, Tally};

#[test]
fn every_acvp_case_passes_at_every_level() {
    let report = run_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors").as_path()).unwrap();
    let mut total = 0;
    for ((func, set), t) in &report {
        assert_eq!(t.failed, 0, "{func} {set}");
        total += t.passed;
    }
    assert_eq!(total, 240);
    for set in ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"] {
        let get = |f: &str| report.get(&(f.to_string(), set.to_string())).cloned().unwrap_or_default();
        assert_eq!(get("keyGen"), Tally { passed: 25, failed: 0 });
        assert_eq!(get("encapsulation"), Tally { passed: 25, failed: 0 });
        assert_eq!(get("decapsulation"), Tally { passed: 10, failed: 0 });
        assert_eq!(get("encapsulationKeyCheck"), Tally { passed: 10, failed: 0 });
        assert_eq!(get("decapsulationKeyCheck"), Tally { passed: 10, failed: 0 });
    }
}
