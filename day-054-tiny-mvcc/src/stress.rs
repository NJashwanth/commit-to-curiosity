//! Multithreaded stress mode: random concurrent workloads, full histories,
//! the Adya checker, throughput, abort rates and SSI's false positive rate.
//!
//! Every thread runs its share of the attempts without retrying, so the
//! abort rate is simply failed attempts over all attempts.

use crate::checker::{check, false_positives, FalsePositives, Report};
use crate::storage::KeyRange;
use crate::txn::{Config, Db, Error, IsolationLevel, Txn};
use std::sync::Arc;
use std::time::Instant;

/// The workloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workload {
    /// Doctors on call: read both doctors of a shift, and go off call if the
    /// other one is on. Snapshot isolation lets both go (write skew, G2).
    WriteSkew,
    /// Transfers between accounts plus audits that sum every balance. Read
    /// Committed loses updates and audits see torn totals (G-single).
    Bank,
    /// Room bookings: count a room's bookings and take a free slot if fewer
    /// than three are booked. Snapshot isolation overbooks through phantoms
    /// (predicate G2).
    Phantom,
    /// Random gets, puts, deletes and range scans over a small key space.
    Mixed,
}

impl Workload {
    /// All workloads.
    pub const ALL: [Workload; 4] = [Workload::WriteSkew, Workload::Bank, Workload::Phantom, Workload::Mixed];

    /// Parses a workload name.
    pub fn parse(s: &str) -> Option<Workload> {
        match s {
            "write-skew" | "doctors" => Some(Workload::WriteSkew),
            "bank" => Some(Workload::Bank),
            "phantom" | "rooms" => Some(Workload::Phantom),
            "mixed" | "random" => Some(Workload::Mixed),
            _ => None,
        }
    }

    /// Its name.
    pub fn name(self) -> &'static str {
        match self {
            Workload::WriteSkew => "write-skew",
            Workload::Bank => "bank",
            Workload::Phantom => "phantom",
            Workload::Mixed => "mixed",
        }
    }
}

/// Settings for one run.
#[derive(Clone, Copy, Debug)]
pub struct StressConfig {
    pub threads: usize,
    /// Total attempts across all threads.
    pub txns: usize,
    pub level: IsolationLevel,
    pub workload: Workload,
    /// Record histories and run the checker.
    pub check: bool,
    pub seed: u64,
}

/// What a run measured.
#[derive(Clone, Debug)]
pub struct StressReport {
    pub cfg: StressConfig,
    pub attempts: usize,
    pub committed: u64,
    pub write_conflicts: u64,
    pub serialization_failures: u64,
    pub seconds: f64,
    /// Workload-level invariant violations seen by the final state or by
    /// audits (overbooked rooms, empty shifts, wrong bank totals).
    pub invariant_violations: u64,
    pub report: Option<Report>,
    pub false_positives: Option<FalsePositives>,
}

impl StressReport {
    /// Committed transactions per second.
    pub fn throughput(&self) -> f64 {
        self.committed as f64 / self.seconds.max(1e-9)
    }

    /// Failed attempts over all attempts.
    pub fn abort_rate(&self) -> f64 {
        (self.write_conflicts + self.serialization_failures) as f64 / self.attempts.max(1) as f64
    }
}

/// A small xorshift generator (no dependencies, reproducible per thread).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Seeded generator.
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    /// Next 64 random bits.
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

const SHIFTS: u64 = 16;
const ACCOUNTS: u64 = 32;
const ROOMS: u64 = 16;
const ROOM_CAPACITY: usize = 3;
const ROOM_SLOTS: u64 = 8;
const MIXED_KEYS: u64 = 256;
const OPENING_BALANCE: i64 = 1000;

fn num(v: &[u8]) -> i64 {
    std::str::from_utf8(v).ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

fn load(db: &Arc<Db>, w: Workload) {
    let mut t = db.begin(IsolationLevel::ReadCommitted);
    match w {
        Workload::WriteSkew => {
            for s in 0..SHIFTS {
                t.put(format!("shift/{s:03}/a").as_bytes(), b"1").unwrap();
                t.put(format!("shift/{s:03}/b").as_bytes(), b"1").unwrap();
            }
        }
        Workload::Bank => {
            for a in 0..ACCOUNTS {
                t.put(format!("acct/{a:03}").as_bytes(), OPENING_BALANCE.to_string().as_bytes()).unwrap();
            }
        }
        Workload::Phantom => {}
        Workload::Mixed => {
            for k in 0..MIXED_KEYS / 2 {
                t.put(format!("k/{k:04}").as_bytes(), b"0").unwrap();
            }
        }
    }
    t.commit().unwrap();
}

/// One transaction of the workload. Returns `Ok(true)` if an invariant was
/// seen broken (an audit that did not add up).
fn body(t: &mut Txn, w: Workload, rng: &mut Rng, tag: u64) -> Result<bool, Error> {
    match w {
        Workload::WriteSkew => {
            let s = rng.below(SHIFTS);
            let me = if rng.below(2) == 0 { "a" } else { "b" };
            let other = if me == "a" { "b" } else { "a" };
            let mine = format!("shift/{s:03}/{me}");
            if rng.below(2) == 0 {
                let a = t.get(mine.as_bytes())?;
                let b = t.get(format!("shift/{s:03}/{other}").as_bytes())?;
                std::thread::yield_now();
                if a.as_deref() == Some(b"1") && b.as_deref() == Some(b"1") {
                    t.put(mine.as_bytes(), b"0")?;
                }
            } else {
                t.put(mine.as_bytes(), b"1")?;
            }
            Ok(false)
        }
        Workload::Bank => {
            if rng.below(10) == 0 {
                let rows = t.scan(&KeyRange::prefix(b"acct/"))?;
                let total: i64 = rows.iter().map(|(_, v)| num(v)).sum();
                return Ok(total != OPENING_BALANCE * ACCOUNTS as i64);
            }
            let a = rng.below(ACCOUNTS);
            let b = (a + 1 + rng.below(ACCOUNTS - 1)) % ACCOUNTS;
            let (ka, kb) = (format!("acct/{a:03}"), format!("acct/{b:03}"));
            let x = 1 + rng.below(50) as i64;
            let va = num(&t.get(ka.as_bytes())?.unwrap_or_default());
            let vb = num(&t.get(kb.as_bytes())?.unwrap_or_default());
            std::thread::yield_now();
            t.put(ka.as_bytes(), (va - x).to_string().as_bytes())?;
            t.put(kb.as_bytes(), (vb + x).to_string().as_bytes())?;
            Ok(false)
        }
        Workload::Phantom => {
            let r = rng.below(ROOMS);
            let prefix = format!("room/{r:02}/");
            let booked = t.scan(&KeyRange::prefix(prefix.as_bytes()))?;
            std::thread::yield_now();
            if booked.len() < ROOM_CAPACITY {
                // Book a random free slot: a key the scan did not see.
                let free: Vec<String> = (0..ROOM_SLOTS)
                    .map(|i| format!("{prefix}{i}"))
                    .filter(|k| !booked.iter().any(|(b, _)| b == k.as_bytes()))
                    .collect();
                let slot = &free[rng.below(free.len() as u64) as usize];
                t.insert(slot.as_bytes(), tag.to_string().as_bytes())?;
            } else if rng.below(2) == 0 {
                t.delete(&booked[rng.below(booked.len() as u64) as usize].0)?;
            }
            Ok(false)
        }
        Workload::Mixed => {
            for _ in 0..1 + rng.below(5) {
                let k = rng.below(MIXED_KEYS);
                let key = format!("k/{k:04}");
                match rng.below(10) {
                    0..=4 => {
                        t.get(key.as_bytes())?;
                    }
                    5..=7 => t.put(key.as_bytes(), tag.to_string().as_bytes())?,
                    8 => {
                        t.delete(key.as_bytes())?;
                    }
                    _ => {
                        let hi = format!("k/{:04}", k + 1 + rng.below(16));
                        t.scan(&KeyRange::new(key.as_bytes(), hi.as_bytes()))?;
                    }
                }
            }
            Ok(false)
        }
    }
}

/// Final-state invariants: no room over capacity, every shift staffed.
fn final_violations(db: &Arc<Db>, w: Workload) -> u64 {
    let mut t = db.begin(IsolationLevel::SnapshotIsolation);
    let v = match w {
        Workload::Phantom => (0..ROOMS)
            .filter(|r| t.scan(&KeyRange::prefix(format!("room/{r:02}/").as_bytes())).unwrap().len() > ROOM_CAPACITY)
            .count(),
        Workload::WriteSkew => (0..SHIFTS)
            .filter(|s| {
                let rows = t.scan(&KeyRange::prefix(format!("shift/{s:03}/").as_bytes())).unwrap();
                !rows.iter().any(|(_, v)| v == b"1")
            })
            .count(),
        Workload::Bank => {
            let total: i64 = t.scan(&KeyRange::prefix(b"acct/")).unwrap().iter().map(|(_, v)| num(v)).sum();
            (total != OPENING_BALANCE * ACCOUNTS as i64) as usize
        }
        Workload::Mixed => 0,
    };
    v as u64
}

/// Runs one configuration.
pub fn run(cfg: StressConfig) -> StressReport {
    let db = Db::new(Config { record_history: cfg.check, gc_interval: 512, ..Config::default() });
    load(&db, cfg.workload);
    let base = db.stats.commits.load(std::sync::atomic::Ordering::Relaxed);
    let threads = cfg.threads.max(1);
    let per = cfg.txns / threads;
    let start = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let db = Arc::clone(&db);
            std::thread::spawn(move || {
                let mut rng = Rng::new(cfg.seed ^ ((i as u64 + 1) << 32));
                let mut broken = 0u64;
                for n in 0..per {
                    let mut t = db.begin(cfg.level);
                    let tag = ((i as u64) << 40) | n as u64;
                    match body(&mut t, cfg.workload, &mut rng, tag) {
                        Ok(b) => {
                            if t.commit().is_ok() && b {
                                broken += 1;
                            }
                        }
                        Err(_) => t.rollback(),
                    }
                }
                broken
            })
        })
        .collect();
    let mut audits = 0;
    for h in handles {
        audits += h.join().unwrap();
    }
    let seconds = start.elapsed().as_secs_f64();
    let ord = std::sync::atomic::Ordering::Relaxed;
    let committed = db.stats.commits.load(ord) - base;
    let invariant_violations = audits + final_violations(&db, cfg.workload);
    let (report, fp) = match db.history() {
        Some(h) => {
            let r = check(&h);
            let fp = if cfg.level == IsolationLevel::Serializable { false_positives(&h) } else { None };
            (Some(r), fp)
        }
        None => (None, None),
    };
    StressReport {
        cfg,
        attempts: per * threads,
        committed,
        write_conflicts: db.stats.write_conflicts.load(ord),
        serialization_failures: db.stats.serialization_failures.load(ord),
        seconds,
        invariant_violations,
        report,
        false_positives: fp,
    }
}

/// One line of the report table header.
pub fn header() -> String {
    format!(
        "{:<11} {:<5} {:>8} {:>9} {:>7} {:>7} {:>9} {:>6} {:>5} {:>8} {:>6} {:>7}",
        "workload", "level", "attempts", "commit/s", "ww%", "ssi%", "G-single", "G2", "G0+1", "broken", "FP%", "sec"
    )
}

/// One line of the report table.
pub fn row(r: &StressReport) -> String {
    let pct = |x: u64| 100.0 * x as f64 / r.attempts.max(1) as f64;
    let (gs, g2, g01) = match &r.report {
        Some(rep) => (rep.g_single.to_string(), rep.g2.to_string(), (rep.g0 + rep.g1a + rep.g1c).to_string()),
        None => ("-".into(), "-".into(), "-".into()),
    };
    let fp = match r.false_positives {
        Some(fp) if fp.aborted > 0 => format!("{:.1}", 100.0 * fp.rate()),
        _ => "-".into(),
    };
    format!(
        "{:<11} {:<5} {:>8} {:>9.0} {:>7.2} {:>7.2} {:>9} {:>6} {:>5} {:>8} {:>6} {:>7.2}",
        r.cfg.workload.name(),
        r.cfg.level.short(),
        r.attempts,
        r.throughput(),
        pct(r.write_conflicts),
        pct(r.serialization_failures),
        gs,
        g2,
        g01,
        r.invariant_violations,
        fp,
        r.seconds
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use IsolationLevel::*;

    fn quick(level: IsolationLevel, workload: Workload) -> StressReport {
        run(StressConfig { threads: 4, txns: 2000, level, workload, check: true, seed: 7 })
    }

    #[test]
    fn names_and_rng() {
        for w in Workload::ALL {
            assert_eq!(Workload::parse(w.name()), Some(w));
        }
        assert_eq!(Workload::parse("nope"), None);
        let mut r = Rng::new(1);
        assert!((0..100).all(|_| r.below(10) < 10));
        assert_eq!(num(b"-12"), -12);
        assert_eq!(num(b"x"), 0);
    }

    #[test]
    fn ssi_histories_are_serializable_on_every_workload() {
        for w in Workload::ALL {
            let r = quick(Serializable, w);
            let rep = r.report.as_ref().unwrap();
            assert!(rep.serializable(), "{w:?}: {rep}");
            assert_eq!(r.invariant_violations, 0, "{w:?}");
            assert!(r.committed > 0);
            assert!(row(&r).contains(w.name()));
            if let Some(fp) = r.false_positives {
                assert_eq!(fp.aborted as u64, r.serialization_failures);
            }
        }
        assert!(header().contains("commit/s"));
    }

    #[test]
    fn weaker_levels_show_their_anomalies() {
        let si = quick(SnapshotIsolation, Workload::WriteSkew);
        let rep = si.report.as_ref().unwrap();
        assert!(rep.g2 > 0 && rep.g_single == 0, "{rep}");
        let rc = quick(ReadCommitted, Workload::Bank);
        assert!(rc.report.as_ref().unwrap().g_single > 0);
        assert!(rc.abort_rate() == 0.0);
        let unchecked = run(StressConfig { threads: 2, txns: 100, level: SnapshotIsolation, workload: Workload::Phantom, check: false, seed: 1 });
        assert!(unchecked.report.is_none());
        assert!(unchecked.throughput() > 0.0);
        assert!(row(&unchecked).contains(" - "));
    }
}
