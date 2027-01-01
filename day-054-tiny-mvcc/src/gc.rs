//! Vacuum: removes versions that no live snapshot can see.
//!
//! The horizon is the oldest snapshot of any running transaction (or the
//! current time if none is running). A version whose end timestamp is at or
//! before the horizon was replaced before every running snapshot began, so no
//! one can read it again. The newest version before the horizon stays: it is
//! what the oldest snapshot sees. A key whose only remaining version is a
//! tombstone everyone can see is dropped entirely.

use crate::txn::Db;

/// What one vacuum pass did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VacuumStats {
    pub horizon: u64,
    pub keys_before: usize,
    pub keys_after: usize,
    pub versions_removed: usize,
}

/// Runs one vacuum pass over every shard.
pub fn vacuum(db: &Db) -> VacuumStats {
    let horizon = db.horizon();
    let keys_before = db.storage.stats().0;
    let mut removed = 0;
    db.storage.for_each_mut(|_, chain| removed += chain.prune(horizon));
    VacuumStats { horizon, keys_before, keys_after: db.storage.stats().0, versions_removed: removed }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::txn::{Config, IsolationLevel::*};

    #[test]
    fn vacuum_respects_running_snapshots() {
        let db = Db::new(Config { gc_interval: 0, ..Config::default() });
        for i in 0..5u8 {
            let mut t = db.begin(ReadCommitted);
            t.put(b"x", &[i]).unwrap();
            t.put(b"gone", &[i]).unwrap();
            t.commit().unwrap();
        }
        let mut old = db.begin(SnapshotIsolation);
        let mut t = db.begin(ReadCommitted);
        t.put(b"x", &[9]).unwrap();
        t.delete(b"gone").unwrap();
        t.commit().unwrap();
        assert_eq!(db.storage_stats(), (2, 12));
        let s = vacuum(&db);
        assert_eq!(s.horizon, 5);
        assert_eq!(s.versions_removed, 8);
        assert_eq!(old.get(b"x").unwrap(), Some(vec![4]));
        assert_eq!(old.get(b"gone").unwrap(), Some(vec![4]));
        old.commit().unwrap();
        let s = vacuum(&db);
        assert_eq!(s.horizon, 6);
        assert_eq!(s.versions_removed, 3);
        assert_eq!((s.keys_before, s.keys_after), (2, 1));
        assert_eq!(db.storage_stats(), (1, 1));
    }

    #[test]
    fn auto_vacuum_runs_on_commit_interval() {
        let db = Db::new(Config { gc_interval: 4, ..Config::default() });
        for i in 0..8u8 {
            let mut t = db.begin(ReadCommitted);
            t.put(b"k", &[i]).unwrap();
            t.commit().unwrap();
        }
        assert_eq!(db.storage_stats(), (1, 1));
    }
}
