//! The keyspace: a single in-memory database holding typed values.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use rand::Rng;

use crate::expiry::{Clock, ExpireIndex};
use crate::glob::glob_match;
use crate::resp::Value;

/// Field to value map used by the hash type.
pub type FieldMap = IndexMap<Vec<u8>, Vec<u8>>;

/// A value stored under a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Object {
    Str(Vec<u8>),
    List(VecDeque<Vec<u8>>),
    Hash(FieldMap),
}

impl Object {
    /// The name reported by the TYPE command.
    pub fn type_name(&self) -> &'static str {
        match self {
            Object::Str(_) => "string",
            Object::List(_) => "list",
            Object::Hash(_) => "hash",
        }
    }
}

/// The error reply for using a command on a key of another type.
pub fn wrongtype() -> Value {
    Value::error("WRONGTYPE Operation against a key holding the wrong kind of value")
}

/// A stored value together with its optional deadline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub obj: Object,
    /// Absolute deadline in milliseconds since the Unix epoch.
    pub expire_at: Option<u64>,
}

/// What TTL and PTTL report about a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ttl {
    Missing,
    NoExpiry,
    /// Milliseconds remaining.
    Remaining(u64),
}

pub struct Db {
    map: HashMap<Vec<u8>, Entry>,
    expiring: ExpireIndex,
    clock: Arc<dyn Clock>,
    /// While true, expired keys are kept. Used when replaying the append-only
    /// file, where "now" at replay time says nothing about the original run.
    pub loading: bool,
    /// When true, keys deleted by expiry are remembered so they can be logged.
    pub track_expired: bool,
    expired_log: Vec<Vec<u8>>,
    expired_total: u64,
}

impl Db {
    pub fn new(clock: Arc<dyn Clock>) -> Db {
        Db {
            map: HashMap::new(),
            expiring: ExpireIndex::default(),
            clock,
            loading: false,
            track_expired: false,
            expired_log: Vec::new(),
            expired_total: 0,
        }
    }

    pub fn now_ms(&self) -> u64 {
        self.clock.now_ms()
    }

    /// Number of stored keys, including expired ones not yet reclaimed.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// How many keys expiry has deleted since startup.
    pub fn expired_total(&self) -> u64 {
        self.expired_total
    }

    /// A rough count of the bytes the dataset occupies: payload sizes plus a
    /// fixed overhead per key and per element. It is an estimate, not an
    /// allocator measurement.
    pub fn memory_estimate(&self) -> usize {
        const ENTRY: usize = 48;
        const TTL: usize = 24;
        const ELEMENT: usize = 24;
        self.map
            .iter()
            .map(|(key, entry)| {
                let payload = match &entry.obj {
                    Object::Str(s) => s.len() + ELEMENT,
                    Object::List(l) => l.iter().map(|e| e.len() + ELEMENT).sum::<usize>() + 32,
                    Object::Hash(h) => {
                        h.iter()
                            .map(|(f, v)| f.len() + v.len() + 2 * ELEMENT)
                            .sum::<usize>()
                            + 64
                    }
                };
                key.len() + ENTRY + payload + if entry.expire_at.is_some() { TTL } else { 0 }
            })
            .sum()
    }

    /// Number of keys that have a TTL.
    pub fn expiring_len(&self) -> usize {
        self.expiring.len()
    }

    fn is_expired(&self, entry: &Entry) -> bool {
        !self.loading && entry.expire_at.is_some_and(|at| self.now_ms() > at)
    }

    /// Deletes `key` if its deadline has passed (lazy expiry).
    /// Returns whether it was deleted.
    pub fn expire_if_needed(&mut self, key: &[u8]) -> bool {
        let expired = self.map.get(key).is_some_and(|e| self.is_expired(e));
        if expired {
            self.expired_total += 1;
            self.delete(key);
            if self.track_expired {
                self.expired_log.push(key.to_vec());
            }
        }
        expired
    }

    /// The stored deadline of a key without any expiry check: `None` if the key
    /// is absent, `Some(None)` if it has no TTL.
    pub fn deadline(&self, key: &[u8]) -> Option<Option<u64>> {
        self.map.get(key).map(|e| e.expire_at)
    }

    /// Every stored key with its value and deadline, sorted by key. Useful for
    /// comparing two databases in tests.
    pub fn dump(&self) -> Vec<(Vec<u8>, Object, Option<u64>)> {
        let mut all: Vec<_> = self
            .map
            .iter()
            .map(|(k, e)| (k.clone(), e.obj.clone(), e.expire_at))
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }

    /// Keys removed by expiry since the last call, for the append-only file.
    pub fn take_expired(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.expired_log)
    }

    /// Picks up to `n` random keys that have a TTL.
    pub fn sample_expiring(&self, n: usize, rng: &mut impl Rng) -> Vec<Vec<u8>> {
        self.expiring.sample(n, rng)
    }

    pub fn exists(&mut self, key: &[u8]) -> bool {
        self.expire_if_needed(key);
        self.map.contains_key(key)
    }

    /// Stores `obj` under `key`, replacing any previous value of any type and
    /// clearing any TTL, as SET does.
    pub fn insert(&mut self, key: Vec<u8>, obj: Object) {
        self.expiring.remove(&key);
        self.map.insert(
            key,
            Entry {
                obj,
                expire_at: None,
            },
        );
    }

    /// Removes a key. Returns whether a live key existed.
    pub fn remove(&mut self, key: &[u8]) -> bool {
        self.expire_if_needed(key);
        self.delete(key)
    }

    /// Unconditional removal with no expiry check.
    fn delete(&mut self, key: &[u8]) -> bool {
        self.expiring.remove(key);
        self.map.remove(key).is_some()
    }

    pub fn get_obj_mut(&mut self, key: &[u8]) -> Option<&mut Object> {
        self.expire_if_needed(key);
        self.map.get_mut(key).map(|e| &mut e.obj)
    }

    pub fn get_obj(&mut self, key: &[u8]) -> Option<&Object> {
        self.expire_if_needed(key);
        self.map.get(key).map(|e| &e.obj)
    }

    /// Looks up a string value; a key of another type yields a WRONGTYPE error.
    pub fn get_str_mut(&mut self, key: &[u8]) -> Result<Option<&mut Vec<u8>>, Value> {
        match self.get_obj_mut(key) {
            None => Ok(None),
            Some(Object::Str(s)) => Ok(Some(s)),
            Some(_) => Err(wrongtype()),
        }
    }

    /// Looks up a list; a key of another type yields a WRONGTYPE error.
    pub fn get_list_mut(&mut self, key: &[u8]) -> Result<Option<&mut VecDeque<Vec<u8>>>, Value> {
        match self.get_obj_mut(key) {
            None => Ok(None),
            Some(Object::List(l)) => Ok(Some(l)),
            Some(_) => Err(wrongtype()),
        }
    }

    /// Looks up a hash; a key of another type yields a WRONGTYPE error.
    pub fn get_hash_mut(&mut self, key: &[u8]) -> Result<Option<&mut FieldMap>, Value> {
        match self.get_obj_mut(key) {
            None => Ok(None),
            Some(Object::Hash(h)) => Ok(Some(h)),
            Some(_) => Err(wrongtype()),
        }
    }

    /// Sets an absolute deadline. Returns false if the key does not exist.
    pub fn set_expire(&mut self, key: &[u8], at_ms: u64) -> bool {
        self.expire_if_needed(key);
        match self.map.get_mut(key) {
            Some(entry) => {
                entry.expire_at = Some(at_ms);
                self.expiring.insert(key);
                true
            }
            None => false,
        }
    }

    /// Removes a TTL. Returns whether the key had one.
    pub fn persist(&mut self, key: &[u8]) -> bool {
        self.expire_if_needed(key);
        match self.map.get_mut(key) {
            Some(entry) if entry.expire_at.is_some() => {
                entry.expire_at = None;
                self.expiring.remove(key);
                true
            }
            _ => false,
        }
    }

    pub fn ttl(&mut self, key: &[u8]) -> Ttl {
        self.expire_if_needed(key);
        let now = self.now_ms();
        match self.map.get(key) {
            None => Ttl::Missing,
            Some(Entry {
                expire_at: None, ..
            }) => Ttl::NoExpiry,
            Some(Entry {
                expire_at: Some(at),
                ..
            }) => Ttl::Remaining(at.saturating_sub(now)),
        }
    }

    /// All live keys matching a glob pattern, sorted for stable output.
    pub fn keys(&self, pattern: &[u8]) -> Vec<Vec<u8>> {
        let mut found: Vec<Vec<u8>> = self
            .map
            .iter()
            .filter(|(_, e)| !self.is_expired(e))
            .filter(|(k, _)| glob_match(pattern, k))
            .map(|(k, _)| k.clone())
            .collect();
        found.sort();
        found
    }

    pub fn flush(&mut self) {
        self.map.clear();
        self.expiring.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expiry::ManualClock;

    fn db() -> (Db, ManualClock) {
        let clock = ManualClock::new(1_000);
        (Db::new(Arc::new(clock.clone())), clock)
    }

    fn s(v: &str) -> Object {
        Object::Str(v.as_bytes().to_vec())
    }

    #[test]
    fn insert_get_remove() {
        let (mut db, _) = db();
        assert!(db.is_empty());
        db.insert(b"a".to_vec(), s("1"));
        assert_eq!(db.len(), 1);
        assert!(db.exists(b"a"));
        assert_eq!(db.get_obj(b"a"), Some(&s("1")));
        assert!(db.remove(b"a"));
        assert!(!db.remove(b"a"));
        assert!(!db.exists(b"a"));
    }

    #[test]
    fn insert_replaces_across_types() {
        let (mut db, _) = db();
        db.insert(b"k".to_vec(), Object::List(VecDeque::new()));
        db.insert(b"k".to_vec(), s("v"));
        assert_eq!(db.get_obj(b"k").unwrap().type_name(), "string");
    }

    #[test]
    fn typed_lookup_reports_wrongtype() {
        let (mut db, _) = db();
        db.insert(b"l".to_vec(), Object::List(VecDeque::new()));
        db.insert(b"s".to_vec(), s("x"));
        assert_eq!(db.get_str_mut(b"l").unwrap_err(), wrongtype());
        assert_eq!(db.get_str_mut(b"nope").unwrap(), None);
        assert_eq!(db.get_str_mut(b"s").unwrap().unwrap(), &mut b"x".to_vec());
    }

    #[test]
    fn list_lookup_reports_wrongtype() {
        let (mut db, _) = db();
        db.insert(b"s".to_vec(), s("x"));
        db.insert(b"l".to_vec(), Object::List(VecDeque::from([b"a".to_vec()])));
        assert_eq!(db.get_list_mut(b"s").unwrap_err(), wrongtype());
        assert_eq!(db.get_list_mut(b"nope").unwrap(), None);
        assert_eq!(db.get_list_mut(b"l").unwrap().unwrap().len(), 1);
    }

    #[test]
    fn hash_lookup_reports_wrongtype() {
        let (mut db, _) = db();
        db.insert(b"s".to_vec(), s("x"));
        let mut h = IndexMap::new();
        h.insert(b"f".to_vec(), b"v".to_vec());
        db.insert(b"h".to_vec(), Object::Hash(h));
        assert_eq!(db.get_hash_mut(b"s").unwrap_err(), wrongtype());
        assert_eq!(db.get_hash_mut(b"nope").unwrap(), None);
        assert_eq!(db.get_hash_mut(b"h").unwrap().unwrap().len(), 1);
    }

    #[test]
    fn type_names() {
        assert_eq!(Object::Str(vec![]).type_name(), "string");
        assert_eq!(Object::List(VecDeque::new()).type_name(), "list");
        assert_eq!(Object::Hash(IndexMap::new()).type_name(), "hash");
    }

    #[test]
    fn lazy_expiry_on_every_access_path() {
        let (mut db, clock) = db();
        for k in ["a", "b", "c", "d", "e", "f"] {
            db.insert(k.into(), s("v"));
            assert!(db.set_expire(k.as_bytes(), 1_500));
        }
        clock.set(1_500);
        // A key is still alive exactly at its deadline.
        assert!(db.exists(b"a"));
        clock.set(1_501);
        assert!(!db.exists(b"a"));
        assert!(db.get_obj(b"b").is_none());
        assert!(db.get_obj_mut(b"c").is_none());
        assert!(!db.remove(b"d"));
        assert_eq!(db.ttl(b"e"), Ttl::Missing);
        assert!(!db.set_expire(b"f", 9_999));
        assert!(db.is_empty());
        assert_eq!(db.expiring_len(), 0);
    }

    #[test]
    fn insert_clears_ttl_but_in_place_edits_keep_it() {
        let (mut db, _) = db();
        db.insert(b"k".to_vec(), s("1"));
        db.set_expire(b"k", 5_000);
        db.get_str_mut(b"k").unwrap().unwrap().push(b'2');
        assert_eq!(db.ttl(b"k"), Ttl::Remaining(4_000));
        db.insert(b"k".to_vec(), s("new"));
        assert_eq!(db.ttl(b"k"), Ttl::NoExpiry);
        assert_eq!(db.expiring_len(), 0);
    }

    #[test]
    fn ttl_and_persist() {
        let (mut db, clock) = db();
        assert_eq!(db.ttl(b"nope"), Ttl::Missing);
        db.insert(b"k".to_vec(), s("v"));
        assert_eq!(db.ttl(b"k"), Ttl::NoExpiry);
        assert!(!db.persist(b"k"));
        db.set_expire(b"k", 3_000);
        clock.advance(500);
        assert_eq!(db.ttl(b"k"), Ttl::Remaining(1_500));
        assert!(db.persist(b"k"));
        assert_eq!(db.ttl(b"k"), Ttl::NoExpiry);
        assert!(!db.persist(b"nope"));
    }

    #[test]
    fn keys_skip_expired_and_sort() {
        let (mut db, clock) = db();
        for k in ["b2", "a1", "b1", "c"] {
            db.insert(k.into(), s("v"));
        }
        db.set_expire(b"b1", 1_100);
        assert_eq!(db.keys(b"b*"), vec![b"b1".to_vec(), b"b2".to_vec()]);
        clock.advance(200);
        assert_eq!(db.keys(b"b*"), vec![b"b2".to_vec()]);
        assert_eq!(db.keys(b"*").len(), 3);
        // KEYS only reads, so the stale key is still stored until touched.
        assert_eq!(db.len(), 4);
    }

    #[test]
    fn deadline_and_dump_do_not_apply_expiry() {
        let (mut db, clock) = db();
        db.insert(b"b".to_vec(), s("2"));
        db.insert(b"a".to_vec(), s("1"));
        db.set_expire(b"a", 1_100);
        assert_eq!(db.deadline(b"a"), Some(Some(1_100)));
        assert_eq!(db.deadline(b"b"), Some(None));
        assert_eq!(db.deadline(b"zzz"), None);
        clock.set(9_000);
        let dump = db.dump();
        assert_eq!(dump.len(), 2);
        assert_eq!(dump[0], (b"a".to_vec(), s("1"), Some(1_100)));
        assert_eq!(dump[1], (b"b".to_vec(), s("2"), None));
    }

    #[test]
    fn memory_estimate_grows_with_data() {
        let (mut db, _) = db();
        assert_eq!(db.memory_estimate(), 0);
        db.insert(b"k".to_vec(), s("v"));
        let one = db.memory_estimate();
        assert!(one > 2);
        db.insert(b"big".to_vec(), Object::Str(vec![0; 10_000]));
        assert!(db.memory_estimate() > one + 10_000);
        let before = db.memory_estimate();
        db.set_expire(b"k", 5_000);
        assert!(db.memory_estimate() > before);
        let mut list = VecDeque::new();
        list.push_back(vec![1; 100]);
        db.insert(b"l".to_vec(), Object::List(list));
        let mut hash = FieldMap::new();
        hash.insert(vec![1; 10], vec![2; 90]);
        db.insert(b"h".to_vec(), Object::Hash(hash));
        db.flush();
        assert_eq!(db.memory_estimate(), 0);
    }

    #[test]
    fn counts_every_expired_key() {
        let (mut db, clock) = db();
        for k in ["a", "b", "c"] {
            db.insert(k.into(), s("v"));
            db.set_expire(k.as_bytes(), 1_001);
        }
        clock.set(2_000);
        assert!(!db.exists(b"a"));
        assert!(!db.exists(b"a"));
        assert!(!db.exists(b"b"));
        assert_eq!(db.expired_total(), 2);
    }

    #[test]
    fn flush_clears_everything() {
        let (mut db, _) = db();
        db.insert(b"a".to_vec(), s("1"));
        db.set_expire(b"a", 9_999);
        db.flush();
        assert!(db.is_empty());
        assert_eq!(db.expiring_len(), 0);
    }

    #[test]
    fn loading_mode_keeps_expired_keys() {
        let (mut db, clock) = db();
        db.insert(b"k".to_vec(), s("v"));
        db.set_expire(b"k", 1_100);
        clock.set(5_000);
        db.loading = true;
        assert!(db.exists(b"k"));
        db.loading = false;
        assert!(!db.exists(b"k"));
    }

    #[test]
    fn expired_keys_are_logged_only_when_tracking() {
        let (mut db, clock) = db();
        db.insert(b"a".to_vec(), s("v"));
        db.set_expire(b"a", 1_001);
        db.insert(b"b".to_vec(), s("v"));
        db.set_expire(b"b", 1_001);
        clock.set(2_000);
        assert!(!db.exists(b"a"));
        assert!(db.take_expired().is_empty());
        db.track_expired = true;
        assert!(!db.exists(b"b"));
        assert_eq!(db.take_expired(), vec![b"b".to_vec()]);
        assert!(db.take_expired().is_empty());
    }
}
