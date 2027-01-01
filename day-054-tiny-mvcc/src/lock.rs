//! SIREAD predicate locks on keys and key ranges, with lock promotion.
//!
//! SIREAD locks never block anyone. They only record "this transaction read
//! here", so that a later writer can find the readers it has an
//! rw-antidependency from. There are three kinds of range lock, mirroring the
//! targets PostgreSQL uses:
//!
//! - `Predicate`: the reader looked at everything in the range (a relation
//!   lock after a sequential scan, or a range scan). Any write in the range
//!   conflicts, inserts of new keys (phantoms) included.
//! - `Gap`: the reader walked an index over the range (a btree page lock), so
//!   only inserts of new keys conflict. The rows it returned get key locks.
//! - `Keys`: many key locks promoted to one coarser lock (a heap page lock):
//!   updates and deletes in the range conflict, inserts do not.
//!
//! Keys are grouped by the prefix up to and including their first `/` (a
//! "table"). When one transaction holds more than `max_keys_per_group` key
//! locks in a group they are replaced by a `Keys` lock on the whole group, and
//! more than `max_ranges_per_group` range locks become one `Predicate` lock on
//! the group, just as PostgreSQL promotes tuple locks to page locks and page
//! locks to relation locks.

use crate::storage::KeyRange;
use crate::version::TxnId;
use std::collections::{HashMap, HashSet};

/// The kind of a range lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RangeKind {
    /// Finest promoted form: existing keys in the range (page lock).
    Keys,
    /// Everything in the range, including keys not yet born.
    Predicate,
    /// Only new keys inserted into the range (index gap).
    Gap,
}

/// What a write does to its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteKind {
    /// Creates a key that the writer could not see.
    Insert,
    /// Replaces a visible value.
    Update,
    /// Removes a visible value.
    Delete,
}

impl RangeKind {
    /// True if a write of this kind inside the range conflicts.
    pub fn conflicts_with(self, w: WriteKind) -> bool {
        match self {
            RangeKind::Predicate => true,
            RangeKind::Gap => w == WriteKind::Insert,
            RangeKind::Keys => w != WriteKind::Insert,
        }
    }

    /// True if holding `self` over a range makes `other` over the same range
    /// redundant.
    pub fn implies(self, other: RangeKind) -> bool {
        self == other || self == RangeKind::Predicate
    }
}

/// A lock target.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Key(Vec<u8>),
    Range(KeyRange, RangeKind),
}

/// Promotion thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockConfig {
    /// More key locks than this in one group become a `Keys` group lock.
    pub max_keys_per_group: usize,
    /// More range locks than this in one group become a `Predicate` lock.
    pub max_ranges_per_group: usize,
}

impl Default for LockConfig {
    fn default() -> LockConfig {
        LockConfig { max_keys_per_group: 64, max_ranges_per_group: 16 }
    }
}

impl LockConfig {
    /// PostgreSQL's defaults for a table that fits on one heap page:
    /// `max_pred_locks_per_page = 2`, `max_pred_locks_per_relation = 32`.
    pub fn postgres() -> LockConfig {
        LockConfig { max_keys_per_group: 2, max_ranges_per_group: 32 }
    }
}

/// The group (table) prefix of a key: up to and including the first `/`, or
/// empty if there is none.
pub fn group_of(key: &[u8]) -> &[u8] {
    match key.iter().position(|&b| b == b'/') {
        Some(i) => &key[..=i],
        None => &[],
    }
}

fn group_of_range(r: &KeyRange) -> Vec<u8> {
    let g = group_of(&r.lo);
    if !g.is_empty() && KeyRange::prefix(g).covers(r) {
        g.to_vec()
    } else {
        Vec::new()
    }
}

#[derive(Default, Debug)]
struct Owned {
    keys: HashSet<Vec<u8>>,
    ranges: Vec<(KeyRange, RangeKind)>,
    keys_per_group: HashMap<Vec<u8>, usize>,
    ranges_per_group: HashMap<Vec<u8>, usize>,
}

impl Owned {
    fn covers_key(&self, key: &[u8]) -> bool {
        self.ranges.iter().any(|(r, k)| *k != RangeKind::Gap && r.contains(key))
    }

    fn covers_range(&self, range: &KeyRange, kind: RangeKind) -> bool {
        self.ranges.iter().any(|(r, k)| k.implies(kind) && r.covers(range))
    }
}

/// The SIREAD lock table.
#[derive(Default, Debug)]
pub struct LockTable {
    cfg: LockConfig,
    keys: HashMap<Vec<u8>, Vec<TxnId>>,
    /// Range locks by group ("" holds ranges that span groups).
    ranges: HashMap<Vec<u8>, Vec<(KeyRange, RangeKind, TxnId)>>,
    owned: HashMap<TxnId, Owned>,
    promotions: u64,
}

impl LockTable {
    /// An empty table.
    pub fn new(cfg: LockConfig) -> LockTable {
        LockTable { cfg, ..LockTable::default() }
    }

    /// Records that `owner` read `target`. Returns false if an existing lock
    /// of the owner already covered it.
    pub fn acquire(&mut self, owner: TxnId, target: Target) -> bool {
        match target {
            Target::Key(key) => self.acquire_key(owner, key),
            Target::Range(range, kind) => self.acquire_range(owner, range, kind),
        }
    }

    fn acquire_key(&mut self, owner: TxnId, key: Vec<u8>) -> bool {
        let o = self.owned.entry(owner).or_default();
        if o.keys.contains(&key) || o.covers_key(&key) {
            return false;
        }
        let group = group_of(&key).to_vec();
        o.keys.insert(key.clone());
        let n = o.keys_per_group.entry(group.clone()).or_default();
        *n += 1;
        let promote = *n > self.cfg.max_keys_per_group;
        self.keys.entry(key).or_default().push(owner);
        if promote {
            self.promotions += 1;
            self.acquire_range(owner, KeyRange::prefix(&group), RangeKind::Keys);
        }
        true
    }

    fn acquire_range(&mut self, owner: TxnId, range: KeyRange, kind: RangeKind) -> bool {
        let o = self.owned.entry(owner).or_default();
        if o.covers_range(&range, kind) {
            return false;
        }
        let group = group_of_range(&range);
        // Drop the owner's finer locks that this one makes redundant.
        if kind != RangeKind::Gap {
            let inside: Vec<Vec<u8>> = o.keys.iter().filter(|k| range.contains(k)).cloned().collect();
            for k in inside {
                self.drop_key(owner, &k);
            }
        }
        let o = self.owned.get_mut(&owner).unwrap();
        let redundant: Vec<(KeyRange, RangeKind)> =
            o.ranges.iter().filter(|(r, k)| kind.implies(*k) && range.covers(r)).cloned().collect();
        for (r, k) in redundant {
            self.drop_range(owner, &r, k);
        }
        let o = self.owned.get_mut(&owner).unwrap();
        o.ranges.push((range.clone(), kind));
        let n = o.ranges_per_group.entry(group.clone()).or_default();
        *n += 1;
        let promote = !group.is_empty() && *n > self.cfg.max_ranges_per_group;
        self.ranges.entry(group.clone()).or_default().push((range, kind, owner));
        if promote {
            self.promotions += 1;
            self.acquire_range(owner, KeyRange::prefix(&group), RangeKind::Predicate);
        }
        true
    }

    fn drop_key(&mut self, owner: TxnId, key: &[u8]) {
        if let Some(o) = self.owned.get_mut(&owner) {
            if o.keys.remove(key) {
                if let Some(n) = o.keys_per_group.get_mut(group_of(key)) {
                    *n -= 1;
                }
                if let Some(h) = self.keys.get_mut(key) {
                    h.retain(|&x| x != owner);
                    if h.is_empty() {
                        self.keys.remove(key);
                    }
                }
            }
        }
    }

    fn drop_range(&mut self, owner: TxnId, range: &KeyRange, kind: RangeKind) {
        let group = group_of_range(range);
        if let Some(o) = self.owned.get_mut(&owner) {
            o.ranges.retain(|(r, k)| !(r == range && *k == kind));
            if let Some(n) = o.ranges_per_group.get_mut(&group) {
                *n -= 1;
            }
        }
        if let Some(list) = self.ranges.get_mut(&group) {
            list.retain(|(r, k, x)| !(*x == owner && r == range && *k == kind));
            if list.is_empty() {
                self.ranges.remove(&group);
            }
        }
    }

    /// Owners whose locks a write of `kind` to `key` conflicts with, finest
    /// lock first (key, then promoted keys, predicate and gap ranges), each
    /// group in acquisition order, without duplicates.
    pub fn holders(&self, key: &[u8], kind: WriteKind) -> Vec<TxnId> {
        let mut out: Vec<TxnId> = Vec::new();
        if let Some(h) = self.keys.get(key) {
            for &o in h {
                if !out.contains(&o) {
                    out.push(o);
                }
            }
        }
        let group = group_of(key);
        let lists: Vec<&Vec<(KeyRange, RangeKind, TxnId)>> =
            [self.ranges.get(group), if group.is_empty() { None } else { self.ranges.get(&b""[..]) }]
                .into_iter()
                .flatten()
                .collect();
        for want in [RangeKind::Keys, RangeKind::Predicate, RangeKind::Gap] {
            if !want.conflicts_with(kind) {
                continue;
            }
            for list in &lists {
                for (r, k, o) in list.iter() {
                    if *k == want && r.contains(key) && !out.contains(o) {
                        out.push(*o);
                    }
                }
            }
        }
        out
    }

    /// Releases `owner`'s key lock on `key` (PostgreSQL drops a tuple lock
    /// when the same transaction writes the tuple).
    pub fn release_key(&mut self, owner: TxnId, key: &[u8]) {
        self.drop_key(owner, key);
    }

    /// Releases every lock of `owner`.
    pub fn release(&mut self, owner: TxnId) {
        if let Some(o) = self.owned.remove(&owner) {
            for k in o.keys {
                if let Some(h) = self.keys.get_mut(&k) {
                    h.retain(|&x| x != owner);
                    if h.is_empty() {
                        self.keys.remove(&k);
                    }
                }
            }
            let groups: HashSet<Vec<u8>> = o.ranges.iter().map(|(r, _)| group_of_range(r)).collect();
            for g in groups {
                if let Some(list) = self.ranges.get_mut(&g) {
                    list.retain(|(_, _, x)| *x != owner);
                    if list.is_empty() {
                        self.ranges.remove(&g);
                    }
                }
            }
        }
    }

    /// The locks `owner` holds: keys (sorted) and ranges.
    pub fn locks_of(&self, owner: TxnId) -> (Vec<Vec<u8>>, Vec<(KeyRange, RangeKind)>) {
        match self.owned.get(&owner) {
            Some(o) => {
                let mut keys: Vec<_> = o.keys.iter().cloned().collect();
                keys.sort();
                (keys, o.ranges.clone())
            }
            None => (vec![], vec![]),
        }
    }

    /// Total number of locks held.
    pub fn len(&self) -> usize {
        self.keys.values().map(Vec::len).sum::<usize>() + self.ranges.values().map(Vec::len).sum::<usize>()
    }

    /// True if no locks are held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of promotions so far.
    pub fn promotions(&self) -> u64 {
        self.promotions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use RangeKind::*;
    use WriteKind::*;

    fn key(s: &str) -> Target {
        Target::Key(s.as_bytes().to_vec())
    }

    fn range(lo: &str, hi: &str, k: RangeKind) -> Target {
        Target::Range(KeyRange::new(lo.as_bytes(), hi.as_bytes()), k)
    }

    #[test]
    fn kinds_and_groups() {
        assert!(Predicate.conflicts_with(Insert) && Predicate.conflicts_with(Delete));
        assert!(Gap.conflicts_with(Insert) && !Gap.conflicts_with(Update));
        assert!(Keys.conflicts_with(Update) && !Keys.conflicts_with(Insert));
        assert!(Predicate.implies(Gap) && !Gap.implies(Keys));
        assert_eq!(group_of(b"users/42"), b"users/");
        assert_eq!(group_of(b"plain"), b"");
        assert_eq!(LockConfig::postgres().max_keys_per_group, 2);
    }

    #[test]
    fn key_locks_find_readers() {
        let mut t = LockTable::new(LockConfig::default());
        assert!(t.acquire(1, key("t/a")));
        assert!(!t.acquire(1, key("t/a")));
        assert!(t.acquire(2, key("t/a")));
        assert!(t.acquire(3, key("t/b")));
        assert_eq!(t.holders(b"t/a", Update), vec![1, 2]);
        assert_eq!(t.holders(b"t/a", Insert), vec![1, 2]);
        assert_eq!(t.holders(b"t/c", Update), Vec::<TxnId>::new());
        t.release_key(1, b"t/a");
        assert_eq!(t.holders(b"t/a", Delete), vec![2]);
        t.release(2);
        t.release(3);
        t.release(99);
        t.release(1);
        assert!(t.is_empty());
    }

    #[test]
    fn range_kinds_filter_writes() {
        let mut t = LockTable::new(LockConfig::default());
        t.acquire(1, range("t/a", "t/m", Predicate));
        t.acquire(2, range("t/a", "t/m", Gap));
        t.acquire(3, range("t/", "t0", Keys));
        t.acquire(4, Target::Range(KeyRange::all(), Predicate));
        assert_eq!(t.holders(b"t/c", Insert), vec![1, 4, 2]);
        assert_eq!(t.holders(b"t/c", Update), vec![3, 1, 4]);
        assert_eq!(t.holders(b"t/z", Insert), vec![4]);
        assert_eq!(t.holders(b"other", Delete), vec![4]);
        assert_eq!(t.len(), 4);
    }

    #[test]
    fn coarser_locks_absorb_finer_ones() {
        let mut t = LockTable::new(LockConfig::default());
        t.acquire(1, key("t/b"));
        t.acquire(1, range("t/c", "t/d", Gap));
        t.acquire(1, range("t/a", "t/z", Predicate));
        let (keys, ranges) = t.locks_of(1);
        assert!(keys.is_empty());
        assert_eq!(ranges.len(), 1);
        assert!(!t.acquire(1, key("t/c")));
        assert!(!t.acquire(1, range("t/b", "t/c", Gap)));
        // A gap lock does not cover key reads.
        t.acquire(2, range("t/a", "t/z", Gap));
        assert!(t.acquire(2, key("t/c")));
        assert_eq!(t.locks_of(7), (vec![], vec![]));
    }

    #[test]
    fn promotion_to_group_locks() {
        let mut t = LockTable::new(LockConfig::postgres());
        t.acquire(1, key("acct/1"));
        t.acquire(1, key("acct/2"));
        assert_eq!(t.promotions(), 0);
        t.acquire(1, key("acct/3"));
        assert_eq!(t.promotions(), 1);
        let (keys, ranges) = t.locks_of(1);
        assert!(keys.is_empty());
        assert_eq!(ranges, vec![(KeyRange::prefix(b"acct/"), Keys)]);
        // A page-style lock covers updates of keys never read, not inserts.
        assert_eq!(t.holders(b"acct/9", Update), vec![1]);
        assert_eq!(t.holders(b"acct/9", Insert), Vec::<TxnId>::new());
        // Many ranges in one group become one predicate lock.
        let mut t = LockTable::new(LockConfig { max_keys_per_group: 8, max_ranges_per_group: 2 });
        for i in 0..3 {
            let lo = format!("r/{i}");
            let hi = format!("r/{i}~");
            t.acquire(5, range(&lo, &hi, Gap));
        }
        assert_eq!(t.locks_of(5).1, vec![(KeyRange::prefix(b"r/"), Predicate)]);
        assert_eq!(t.holders(b"r/77", Insert), vec![5]);
        assert_eq!(t.len(), 1);
    }
}
