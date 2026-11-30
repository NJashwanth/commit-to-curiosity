//! Time source and key expiration.
//!
//! Expiry works two ways, like Redis:
//!
//! * **Lazy**: every access checks the key's deadline and deletes it if passed.
//! * **Active**: a background task samples random keys that have a TTL, deletes
//!   the expired ones, and repeats while more than a quarter of the sample was
//!   expired. This reclaims memory for keys nobody reads again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rand::seq::index::sample;
use rand::Rng;
use tokio::sync::watch;

use crate::db::Db;
use crate::session::Shared;

/// A source of wall clock time in milliseconds since the Unix epoch.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// A clock that only moves when told to. Clones share the same time.
#[derive(Clone, Default)]
pub struct ManualClock(Arc<AtomicU64>);

impl ManualClock {
    pub fn new(start_ms: u64) -> ManualClock {
        ManualClock(Arc::new(AtomicU64::new(start_ms)))
    }

    pub fn advance(&self, ms: u64) {
        self.0.fetch_add(ms, Ordering::SeqCst);
    }

    pub fn set(&self, ms: u64) {
        self.0.store(ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

/// The set of keys that have a TTL, with O(1) insert, remove and random sampling.
#[derive(Default)]
pub struct ExpireIndex {
    keys: Vec<Vec<u8>>,
    pos: HashMap<Vec<u8>, usize>,
}

impl ExpireIndex {
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn contains(&self, key: &[u8]) -> bool {
        self.pos.contains_key(key)
    }

    pub fn insert(&mut self, key: &[u8]) {
        if !self.pos.contains_key(key) {
            self.pos.insert(key.to_vec(), self.keys.len());
            self.keys.push(key.to_vec());
        }
    }

    pub fn remove(&mut self, key: &[u8]) {
        if let Some(i) = self.pos.remove(key) {
            self.keys.swap_remove(i);
            if let Some(moved) = self.keys.get(i) {
                self.pos.insert(moved.clone(), i);
            }
        }
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.pos.clear();
    }

    /// Up to `n` distinct keys chosen uniformly at random.
    pub fn sample(&self, n: usize, rng: &mut impl Rng) -> Vec<Vec<u8>> {
        if self.keys.len() <= n {
            return self.keys.clone();
        }
        sample(rng, self.keys.len(), n)
            .into_iter()
            .map(|i| self.keys[i].clone())
            .collect()
    }
}

/// Keys examined per round, as in Redis.
pub const SAMPLE_SIZE: usize = 20;
/// Upper bound on rounds in one cycle so the database lock is never held long.
pub const MAX_ROUNDS: usize = 256;

/// One active expiration cycle. Returns how many keys were deleted.
///
/// Each round looks at up to [`SAMPLE_SIZE`] random keys with a TTL and deletes
/// the expired ones. It goes on only while more than 25% of the sample was
/// expired, which means a large share of the keyspace is probably stale.
pub fn active_expire_cycle(db: &mut Db, rng: &mut impl Rng) -> usize {
    let mut total = 0;
    for _ in 0..MAX_ROUNDS {
        let sample = db.sample_expiring(SAMPLE_SIZE, rng);
        if sample.is_empty() {
            break;
        }
        let expired = sample.iter().filter(|k| db.expire_if_needed(k)).count();
        total += expired;
        if expired * 4 <= sample.len() {
            break;
        }
    }
    total
}

/// Background task that runs an expiration cycle every `period` until `stop`.
pub async fn sweeper(shared: Arc<Shared>, mut stop: watch::Receiver<bool>, period: Duration) {
    let mut ticker = tokio::time::interval(period);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ticker.tick() => { shared.sweep_expired(); }
            _ = stop.changed() => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Object;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn rng() -> StdRng {
        StdRng::seed_from_u64(7)
    }

    #[test]
    fn manual_clock_moves_only_when_told() {
        let c = ManualClock::new(100);
        let shared = c.clone();
        assert_eq!(c.now_ms(), 100);
        c.advance(50);
        assert_eq!(shared.now_ms(), 150);
        c.set(5);
        assert_eq!(shared.now_ms(), 5);
    }

    #[test]
    fn system_clock_is_recent() {
        // Any time after 2020 and monotone enough for two reads.
        let a = SystemClock.now_ms();
        let b = SystemClock.now_ms();
        assert!(a > 1_577_836_800_000);
        assert!(b >= a);
    }

    #[test]
    fn index_insert_remove_contains() {
        let mut idx = ExpireIndex::default();
        assert!(idx.is_empty());
        idx.insert(b"a");
        idx.insert(b"b");
        idx.insert(b"a");
        assert_eq!(idx.len(), 2);
        assert!(idx.contains(b"a"));
        idx.remove(b"a");
        assert!(!idx.contains(b"a"));
        assert!(idx.contains(b"b"));
        idx.remove(b"missing");
        assert_eq!(idx.len(), 1);
        idx.clear();
        assert!(idx.is_empty());
    }

    #[test]
    fn index_stays_consistent_under_swap_remove() {
        let mut idx = ExpireIndex::default();
        for i in 0..50u8 {
            idx.insert(&[i]);
        }
        for i in (0..50u8).step_by(3) {
            idx.remove(&[i]);
        }
        for i in 0..50u8 {
            assert_eq!(idx.contains(&[i]), i % 3 != 0, "key {i}");
        }
        // Every key found by sampling must still be present in the map.
        for k in idx.sample(100, &mut rng()) {
            assert!(idx.contains(&k));
        }
    }

    #[test]
    fn sample_is_bounded_and_distinct() {
        let mut idx = ExpireIndex::default();
        for i in 0..100u8 {
            idx.insert(&[i]);
        }
        let s = idx.sample(20, &mut rng());
        assert_eq!(s.len(), 20);
        let mut sorted = s.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 20);
        assert_eq!(idx.sample(1000, &mut rng()).len(), 100);
    }

    fn populate(db: &mut Db, prefix: &str, n: usize, ttl: Option<u64>) {
        for i in 0..n {
            let key = format!("{prefix}{i}").into_bytes();
            db.insert(key.clone(), Object::Str(b"v".to_vec()));
            if let Some(at) = ttl {
                db.set_expire(&key, at);
            }
        }
    }

    #[test]
    fn active_expiry_removes_only_expired_keys() {
        let clock = ManualClock::new(1_000);
        let mut db = Db::new(Arc::new(clock.clone()));
        populate(&mut db, "dead", 300, Some(1_500));
        populate(&mut db, "live", 100, Some(60_000));
        populate(&mut db, "plain", 100, None);

        // Nothing is due yet, so the cycle must not touch anything.
        assert_eq!(active_expire_cycle(&mut db, &mut rng()), 0);
        assert_eq!(db.len(), 500);

        clock.set(2_000);
        // A cycle stops once under a quarter of its sample is stale, so a few
        // stragglers can survive one cycle; repeated cycles clear them.
        let mut rng = rng();
        let mut removed = 0;
        for _ in 0..50 {
            removed += active_expire_cycle(&mut db, &mut rng);
        }
        assert_eq!(removed, 300);
        assert_eq!(db.len(), 200);
        assert_eq!(db.expiring_len(), 100);
        for i in 0..100 {
            assert!(db.exists(format!("live{i}").as_bytes()));
            assert!(db.exists(format!("plain{i}").as_bytes()));
        }
        assert!(!db.exists(b"dead0"));
    }

    #[test]
    fn cycle_stops_early_when_few_keys_are_stale() {
        let clock = ManualClock::new(0);
        let mut db = Db::new(Arc::new(clock.clone()));
        populate(&mut db, "live", 1000, Some(60_000));
        populate(&mut db, "dead", 2, Some(10));
        clock.set(100);
        // Two stale keys among 1002 are usually missed by a 20 key sample, and
        // the cycle ends after one round without scanning everything.
        let removed = active_expire_cycle(&mut db, &mut rng());
        assert!(removed <= 2);
        assert!(db.len() >= 1000);
    }

    #[test]
    fn cycle_on_empty_index_is_a_no_op() {
        let mut db = Db::new(Arc::new(ManualClock::new(0)));
        assert_eq!(active_expire_cycle(&mut db, &mut rng()), 0);
    }

    #[tokio::test]
    async fn sweeper_task_deletes_expired_keys() {
        let clock = ManualClock::new(0);
        let shared = Shared::new(Db::new(Arc::new(clock.clone())));
        {
            let mut db = shared.db();
            populate(&mut db, "k", 40, Some(10));
            populate(&mut db, "keep", 5, None);
        }
        clock.set(1_000);
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = tokio::spawn(sweeper(shared.clone(), stop_rx, Duration::from_millis(5)));
        for _ in 0..200 {
            if shared.db().len() == 5 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(shared.db().len(), 5);
        stop_tx.send(true).unwrap();
        task.await.unwrap();
    }
}
