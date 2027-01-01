//! Sharded key map of version chains. Keys are hashed to one of N shards,
//! each a `BTreeMap` behind its own `RwLock`, so point reads and writes on
//! different keys rarely contend. Range scans visit every shard and merge.

use crate::version::Chain;
use std::collections::BTreeMap;
use std::sync::RwLock;

/// Default number of shards.
pub const DEFAULT_SHARDS: usize = 16;

/// A half-open key range `[lo, hi)`. An empty `hi` means unbounded.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KeyRange {
    pub lo: Vec<u8>,
    pub hi: Vec<u8>,
}

impl KeyRange {
    /// `[lo, hi)`.
    pub fn new(lo: &[u8], hi: &[u8]) -> KeyRange {
        KeyRange { lo: lo.to_vec(), hi: hi.to_vec() }
    }

    /// Every key starting with `prefix`.
    pub fn prefix(prefix: &[u8]) -> KeyRange {
        KeyRange { lo: prefix.to_vec(), hi: prefix_end(prefix) }
    }

    /// Every key.
    pub fn all() -> KeyRange {
        KeyRange { lo: vec![], hi: vec![] }
    }

    /// True if `key` is in the range.
    pub fn contains(&self, key: &[u8]) -> bool {
        key >= self.lo.as_slice() && (self.hi.is_empty() || key < self.hi.as_slice())
    }

    /// True if `other` lies inside this range.
    pub fn covers(&self, other: &KeyRange) -> bool {
        other.lo >= self.lo
            && (self.hi.is_empty() || (!other.hi.is_empty() && other.hi <= self.hi))
    }
}

/// The smallest key greater than every key with this prefix (empty if none).
pub fn prefix_end(prefix: &[u8]) -> Vec<u8> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < 0xff {
            end.push(last + 1);
            return end;
        }
    }
    Vec::new()
}

fn fnv1a(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in key {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The sharded map.
pub struct Storage {
    shards: Vec<RwLock<BTreeMap<Vec<u8>, Chain>>>,
}

impl Storage {
    /// A map with `n` shards (rounded up to a power of two, at least 1).
    pub fn new(n: usize) -> Storage {
        let n = n.max(1).next_power_of_two();
        Storage { shards: (0..n).map(|_| RwLock::new(BTreeMap::new())).collect() }
    }

    fn shard(&self, key: &[u8]) -> &RwLock<BTreeMap<Vec<u8>, Chain>> {
        &self.shards[(fnv1a(key) as usize) & (self.shards.len() - 1)]
    }

    /// Number of shards.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Runs `f` on the key's chain (or `None` if the key was never written).
    pub fn with_chain<R>(&self, key: &[u8], f: impl FnOnce(Option<&Chain>) -> R) -> R {
        let shard = self.shard(key).read().unwrap();
        f(shard.get(key))
    }

    /// Runs `f` on the key's chain, creating it if needed. Empty chains are
    /// removed afterwards.
    pub fn with_chain_mut<R>(&self, key: &[u8], f: impl FnOnce(&mut Chain) -> R) -> R {
        let mut shard = self.shard(key).write().unwrap();
        let chain = shard.entry(key.to_vec()).or_default();
        let r = f(chain);
        if chain.is_empty() {
            shard.remove(key);
        }
        r
    }

    /// Maps every chain in `range` through `f` and returns the results in key
    /// order.
    pub fn scan<T>(&self, range: &KeyRange, mut f: impl FnMut(&[u8], &Chain) -> Option<T>) -> Vec<(Vec<u8>, T)> {
        let mut out = Vec::new();
        for shard in &self.shards {
            let shard = shard.read().unwrap();
            let iter: Box<dyn Iterator<Item = (&Vec<u8>, &Chain)>> = if range.hi.is_empty() {
                Box::new(shard.range(range.lo.clone()..))
            } else if range.lo < range.hi {
                Box::new(shard.range(range.lo.clone()..range.hi.clone()))
            } else {
                Box::new(std::iter::empty())
            };
            for (k, c) in iter {
                if let Some(t) = f(k, c) {
                    out.push((k.clone(), t));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Runs `f` on every chain, shard by shard, removing chains left empty.
    pub fn for_each_mut(&self, mut f: impl FnMut(&[u8], &mut Chain)) {
        for shard in &self.shards {
            let mut shard = shard.write().unwrap();
            let mut empty = Vec::new();
            for (k, c) in shard.iter_mut() {
                f(k, c);
                if c.is_empty() {
                    empty.push(k.clone());
                }
            }
            for k in empty {
                shard.remove(&k);
            }
        }
    }

    /// Number of keys and stored versions.
    pub fn stats(&self) -> (usize, usize) {
        let mut keys = 0;
        let mut versions = 0;
        for shard in &self.shards {
            let shard = shard.read().unwrap();
            keys += shard.len();
            versions += shard.values().map(Chain::len).sum::<usize>();
        }
        (keys, versions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        let r = KeyRange::prefix(b"t/");
        assert_eq!(r.hi, b"t0".to_vec());
        assert!(r.contains(b"t/1"));
        assert!(!r.contains(b"t0"));
        assert!(!r.contains(b"s/1"));
        assert_eq!(prefix_end(&[1, 0xff]), vec![2]);
        assert_eq!(prefix_end(&[0xff, 0xff]), Vec::<u8>::new());
        let all = KeyRange::all();
        assert!(all.contains(b"zzz"));
        assert!(all.covers(&r));
        assert!(!r.covers(&all));
        assert!(r.covers(&KeyRange::new(b"t/a", b"t/b")));
        assert!(!r.covers(&KeyRange::new(b"t/a", b"u")));
    }

    #[test]
    fn chains_and_scans() {
        let s = Storage::new(5);
        assert_eq!(s.shard_count(), 8);
        for i in 0..50u32 {
            let key = format!("k{:03}", i).into_bytes();
            s.with_chain_mut(&key, |c| {
                c.write(1, Some(vec![i as u8]));
                c.commit(1, 1);
            });
        }
        assert_eq!(s.stats(), (50, 50));
        let got = s.scan(&KeyRange::new(b"k010", b"k020"), |_, c| c.latest().map(|v| v.value.clone()));
        assert_eq!(got.len(), 10);
        assert_eq!(got[0].0, b"k010".to_vec());
        assert_eq!(got[9].1, Some(vec![19]));
        assert!(s.scan(&KeyRange::new(b"k020", b"k010"), |_, _| Some(())).is_empty());
        assert_eq!(s.scan(&KeyRange::all(), |_, _| Some(())).len(), 50);
        assert_eq!(s.with_chain(b"k005", |c| c.map(|c| c.len())), Some(1));
        assert_eq!(s.with_chain(b"nope", |c| c.is_some()), false);
        // An aborted write to a new key leaves no chain behind.
        s.with_chain_mut(b"tmp", |c| {
            c.write(2, Some(vec![]));
            c.abort(2);
        });
        assert_eq!(s.stats().0, 50);
        s.for_each_mut(|k, c| {
            if k < b"k025".as_slice() {
                c.committed.clear();
            }
        });
        assert_eq!(s.stats(), (25, 25));
    }
}
