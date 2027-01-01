//! Transaction manager: snapshots, reads, writes, commit and abort.
//!
//! Timestamps come from one logical clock. A commit takes the commit lock,
//! publishes every pending write with timestamp `clock + 1`, and only then
//! advances the clock, so a snapshot (a plain load of the clock) always sees
//! either all of a transaction's writes or none of them.
//!
//! Serializable transactions also go through the SSI state under one mutex
//! (PostgreSQL's `SerializableXactHashLock` plays the same role): a read takes
//! its SIREAD locks and reports the writers it could not see, a write reports
//! the readers holding locks on its key, and commit runs the pre-commit
//! dangerous-structure check before publishing.

use crate::history::{History, Outcome, Read, Recorder, TxnRecord};
use crate::lock::{LockConfig, RangeKind, Target, WriteKind};
use crate::ssi::{Reason, SsiState, SsiStats, Start};
use crate::storage::{KeyRange, Storage, DEFAULT_SHARDS};
use crate::version::{Ts, TxnId, Value, INIT_TXN};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The three isolation levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IsolationLevel {
    /// Each statement reads the latest committed data.
    ReadCommitted,
    /// One snapshot per transaction, first committer wins on write conflicts.
    SnapshotIsolation,
    /// Snapshot isolation plus rw-antidependency tracking (SSI).
    Serializable,
}

impl IsolationLevel {
    /// Parses `rc`, `si` or `ssi` (and a few spellings of each).
    pub fn parse(s: &str) -> Option<IsolationLevel> {
        match s.to_ascii_lowercase().as_str() {
            "rc" | "read-committed" | "read_committed" => Some(IsolationLevel::ReadCommitted),
            "si" | "snapshot" | "repeatable-read" | "rr" => Some(IsolationLevel::SnapshotIsolation),
            "ssi" | "serializable" => Some(IsolationLevel::Serializable),
            _ => None,
        }
    }

    /// Short name used in reports.
    pub fn short(self) -> &'static str {
        match self {
            IsolationLevel::ReadCommitted => "RC",
            IsolationLevel::SnapshotIsolation => "SI",
            IsolationLevel::Serializable => "SSI",
        }
    }

    /// All three, weakest first.
    pub const ALL: [IsolationLevel; 3] =
        [IsolationLevel::ReadCommitted, IsolationLevel::SnapshotIsolation, IsolationLevel::Serializable];
}

/// Why an operation failed. Every error aborts the transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// SSI found a possible anomaly (PostgreSQL: "could not serialize access
    /// due to read/write dependencies among transactions").
    Serialization(Reason),
    /// A write-write conflict (PostgreSQL: "could not serialize access due to
    /// concurrent update").
    WriteConflict,
    /// A write in a transaction declared READ ONLY.
    ReadOnly,
    /// An insert of a key that already exists.
    Duplicate,
    /// The transaction already failed; only rollback is possible.
    Aborted,
    /// The transaction already committed or rolled back.
    Finished,
    /// A DEFERRABLE transaction is still waiting for a safe snapshot (this
    /// one does not abort).
    WouldBlock,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Serialization(_) => {
                write!(f, "could not serialize access due to read/write dependencies among transactions")
            }
            Error::WriteConflict => write!(f, "could not serialize access due to concurrent update"),
            Error::ReadOnly => write!(f, "cannot execute a write in a read-only transaction"),
            Error::Duplicate => write!(f, "duplicate key value violates unique constraint"),
            Error::Aborted => {
                write!(f, "current transaction is aborted, commands ignored until end of transaction block")
            }
            Error::Finished => write!(f, "transaction is already finished"),
            Error::WouldBlock => write!(f, "waiting for a safe snapshot"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Engine settings.
#[derive(Clone, Debug)]
pub struct Config {
    /// Number of storage shards.
    pub shards: usize,
    /// Run a vacuum after every this many commits (0 turns it off).
    pub gc_interval: u64,
    /// Record every transaction's reads and writes for the checker.
    pub record_history: bool,
    /// SIREAD lock promotion thresholds.
    pub locks: LockConfig,
}

impl Default for Config {
    fn default() -> Config {
        Config { shards: DEFAULT_SHARDS, gc_interval: 1024, record_history: false, locks: LockConfig::default() }
    }
}

/// Options for one transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxnOptions {
    pub level: IsolationLevel,
    pub read_only: bool,
}

impl TxnOptions {
    /// A read-write transaction at `level`.
    pub fn new(level: IsolationLevel) -> TxnOptions {
        TxnOptions { level, read_only: false }
    }
}

/// Counters for reports.
#[derive(Default, Debug)]
pub struct Stats {
    pub commits: AtomicU64,
    pub aborts: AtomicU64,
    pub write_conflicts: AtomicU64,
    pub serialization_failures: AtomicU64,
}

/// Transactions that are running, with their snapshots.
#[derive(Default)]
struct Active {
    txns: BTreeMap<TxnId, Ts>,
}

/// The database.
pub struct Db {
    cfg: Config,
    pub(crate) storage: Storage,
    clock: AtomicU64,
    next_txn: AtomicU64,
    commit_lock: Mutex<()>,
    active: Mutex<Active>,
    ssi: Mutex<SsiState>,
    history: Option<Recorder>,
    pub stats: Stats,
}

impl Db {
    /// A new, empty database.
    pub fn new(cfg: Config) -> Arc<Db> {
        Arc::new(Db {
            storage: Storage::new(cfg.shards),
            clock: AtomicU64::new(0),
            next_txn: AtomicU64::new(INIT_TXN + 1),
            commit_lock: Mutex::new(()),
            active: Mutex::new(Active::default()),
            ssi: Mutex::new(SsiState::new(cfg.locks)),
            history: if cfg.record_history { Some(Recorder::default()) } else { None },
            stats: Stats::default(),
            cfg,
        })
    }

    /// The last commit timestamp.
    pub fn now(&self) -> Ts {
        self.clock.load(Ordering::SeqCst)
    }

    /// Starts a read-write transaction.
    pub fn begin(self: &Arc<Self>, level: IsolationLevel) -> Txn {
        self.begin_with(TxnOptions::new(level))
    }

    /// Starts a transaction with options.
    pub fn begin_with(self: &Arc<Self>, opts: TxnOptions) -> Txn {
        let id = self.next_txn.fetch_add(1, Ordering::SeqCst);
        let (snapshot, tracked) = if opts.level == IsolationLevel::Serializable {
            let mut ssi = self.ssi.lock().unwrap();
            let s = self.register(id);
            (s, ssi.begin(id, s, opts.read_only) == Start::Tracked)
        } else {
            (self.register(id), false)
        };
        Txn {
            db: Arc::clone(self),
            id,
            opts,
            snapshot,
            tracked,
            waiting: false,
            state: State::Active,
            writes: Vec::new(),
            written: HashMap::new(),
            rec: self.history.as_ref().map(|_| TxnRecord::new(id, opts.level, snapshot)),
        }
    }

    /// Starts a SERIALIZABLE READ ONLY DEFERRABLE transaction. Until
    /// [`Txn::try_ready`] returns true it waits for a snapshot that no
    /// running writer can make unsafe; after that it never aborts and takes
    /// no SIREAD locks (PostgreSQL's GetSafeSnapshot).
    pub fn begin_deferrable(self: &Arc<Self>) -> Txn {
        let mut t = self.begin_with(TxnOptions { level: IsolationLevel::Serializable, read_only: true });
        t.waiting = t.tracked;
        t
    }

    fn register(&self, id: TxnId) -> Ts {
        let mut active = self.active.lock().unwrap();
        let s = self.now();
        active.txns.insert(id, s);
        s
    }

    /// Everything recorded so far (with `record_history` on).
    pub fn history(&self) -> Option<History> {
        self.history.as_ref().map(Recorder::snapshot)
    }

    /// Number of running transactions.
    pub fn active_count(&self) -> usize {
        self.active.lock().unwrap().txns.len()
    }

    /// Number of keys and stored versions.
    pub fn storage_stats(&self) -> (usize, usize) {
        self.storage.stats()
    }

    /// SSI counters, number of tracked transactions and SIREAD locks held.
    pub fn ssi_stats(&self) -> (SsiStats, usize, usize) {
        let s = self.ssi.lock().unwrap();
        (s.stats, s.len(), s.locks.len())
    }

    fn finish(&self, id: TxnId) {
        self.active.lock().unwrap().txns.remove(&id);
    }

    /// The oldest snapshot any running transaction may still read at: every
    /// version that ended at or before it is invisible to everyone.
    pub fn horizon(&self) -> Ts {
        let active = self.active.lock().unwrap();
        let now = self.now();
        active.txns.values().copied().min().unwrap_or(now).min(now)
    }

    /// Settings.
    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Active,
    Failed,
    Committed,
    RolledBack,
}

/// How a range read takes its SIREAD locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    /// A range scan: one predicate lock over the range.
    Range,
    /// A sequential scan: a predicate lock, and every version is examined.
    Seq,
    /// An index scan: a gap lock plus a key lock on every row returned.
    Index,
}

/// A transaction. Dropping an unfinished transaction rolls it back.
pub struct Txn {
    db: Arc<Db>,
    id: TxnId,
    opts: TxnOptions,
    snapshot: Ts,
    /// Tracked by SSI (serializable and not yet known to be safe).
    tracked: bool,
    /// DEFERRABLE and still waiting for a safe snapshot.
    waiting: bool,
    state: State,
    writes: Vec<Vec<u8>>,
    /// Key -> true if the latest write was a delete.
    written: HashMap<Vec<u8>, bool>,
    rec: Option<TxnRecord>,
}

type Row = (Vec<u8>, Value);

impl Txn {
    /// This transaction's id.
    pub fn id(&self) -> TxnId {
        self.id
    }

    /// Its isolation level.
    pub fn level(&self) -> IsolationLevel {
        self.opts.level
    }

    /// The snapshot taken at begin (Read Committed takes a new one per read).
    pub fn snapshot(&self) -> Ts {
        self.snapshot
    }

    /// True until commit, rollback or a failure.
    pub fn is_active(&self) -> bool {
        self.state == State::Active
    }

    /// True while SSI tracks this transaction. A serializable read-only
    /// transaction stops being tracked once its snapshot is known to be safe.
    pub fn is_tracked(&self) -> bool {
        self.tracked
    }

    /// True while a DEFERRABLE transaction waits for a safe snapshot.
    pub fn is_waiting(&self) -> bool {
        self.waiting
    }

    /// For a DEFERRABLE transaction: checks whether its snapshot became safe
    /// (ready), or was found unsafe, in which case it takes a new snapshot
    /// and waits again. Always true for other transactions.
    pub fn try_ready(&mut self) -> bool {
        if !self.waiting {
            return true;
        }
        let mut ssi = self.db.ssi.lock().unwrap();
        let (safe, unsafe_) = match ssi.get(self.id) {
            Some(s) => (s.is_ro_safe(), s.is_ro_unsafe()),
            None => (true, false),
        };
        if safe {
            ssi.take_ro_safe(self.id);
            self.tracked = false;
            self.waiting = false;
            return true;
        }
        if unsafe_ {
            ssi.release(self.id, false, None);
            let snap = self.db.register(self.id);
            self.snapshot = snap;
            if let Some(rec) = &mut self.rec {
                rec.start = snap;
            }
            if ssi.begin(self.id, snap, true) == Start::Safe {
                self.tracked = false;
                self.waiting = false;
                return true;
            }
        }
        false
    }

    /// Spins until [`Txn::try_ready`] succeeds.
    pub fn wait_ready(&mut self) {
        while !self.try_ready() {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }

    fn check(&mut self) -> Result<()> {
        if self.waiting && self.state == State::Active && !self.try_ready() {
            return Err(Error::WouldBlock);
        }
        match self.state {
            State::Active => Ok(()),
            State::Failed => Err(Error::Aborted),
            State::Committed | State::RolledBack => Err(Error::Finished),
        }
    }

    fn read_ts(&self) -> Ts {
        match self.opts.level {
            IsolationLevel::ReadCommitted => self.db.now(),
            _ => self.snapshot,
        }
    }

    fn fail(&mut self, e: Error) -> Error {
        if self.state == State::Active {
            self.undo();
            self.state = State::Failed;
            self.db.stats.aborts.fetch_add(1, Ordering::Relaxed);
            let outcome = match e {
                Error::WriteConflict => {
                    self.db.stats.write_conflicts.fetch_add(1, Ordering::Relaxed);
                    Outcome::WriteConflict
                }
                Error::Serialization(_) => {
                    self.db.stats.serialization_failures.fetch_add(1, Ordering::Relaxed);
                    Outcome::Serialization
                }
                _ => Outcome::RolledBack,
            };
            self.record(outcome, None);
        }
        e
    }

    fn record(&mut self, outcome: Outcome, commit: Option<Ts>) {
        if let Some(mut rec) = self.rec.take() {
            rec.outcome = outcome;
            rec.commit = commit;
            rec.end = self.db.now();
            rec.writes = self.writes.iter().map(|k| (k.clone(), self.written[k])).collect();
            if let Some(h) = &self.db.history {
                h.push(rec);
            }
        }
    }

    fn undo(&mut self) {
        for key in &self.writes {
            self.db.storage.with_chain_mut(key, |c| c.abort(self.id));
        }
        if self.tracked {
            self.db.ssi.lock().unwrap().release(self.id, false, None);
            self.tracked = false;
        }
        self.db.finish(self.id);
    }

    /// A read-only serializable transaction whose concurrent writers all
    /// finished without making it unsafe stops paying for SSI.
    fn refresh_safe(&mut self) {
        if self.tracked && self.opts.read_only && self.db.ssi.lock().unwrap().take_ro_safe(self.id) {
            self.tracked = false;
        }
    }

    /// Reads one key.
    pub fn get(&mut self, key: &[u8]) -> Result<Option<Value>> {
        self.check()?;
        self.refresh_safe();
        let snap = self.read_ts();
        let id = self.id;
        let storage = &self.db.storage;
        let read = |unseen: Option<&mut Vec<TxnId>>| {
            storage.with_chain(key, |c| match c {
                Some(c) => {
                    let s = c.read(snap, id);
                    if let Some(u) = unseen {
                        c.unseen_writers(snap, id, false, u);
                    }
                    (s.writer, s.value.cloned(), s.own)
                }
                None => (INIT_TXN, None, false),
            })
        };
        let (writer, value, failed) = if self.tracked {
            let mut ssi = self.db.ssi.lock().unwrap();
            if let Err(reason) = ssi.check_doomed(id, false) {
                drop(ssi);
                return Err(self.fail(Error::Serialization(reason)));
            }
            let mut unseen = Vec::new();
            let (writer, value, own) = read(Some(&mut unseen));
            let failed = unseen.into_iter().find_map(|w| ssi.conflict_out(id, w).err());
            if failed.is_none() && !own {
                ssi.lock(id, Target::Key(key.to_vec()));
            }
            (writer, value, failed)
        } else {
            let (w, v, _) = read(None);
            (w, v, None)
        };
        if let Some(rec) = &mut self.rec {
            // "Nothing visible" may be a key not born yet or a delete that
            // vacuum removed; the checker tells them apart from `at`.
            let observed = if writer == INIT_TXN { crate::history::DERIVE } else { writer };
            rec.reads.push(Read::Item { key: key.to_vec(), observed, at: snap });
        }
        // A read that failed is still recorded: it is the read that would
        // have closed the cycle.
        if let Some(reason) = failed {
            return Err(self.fail(Error::Serialization(reason)));
        }
        Ok(value)
    }

    /// Reads every live key in `range`, in key order. Under SSI the whole
    /// range is predicate-locked, so inserts into it (phantoms) conflict.
    pub fn scan(&mut self, range: &KeyRange) -> Result<Vec<Row>> {
        self.read_ranges(std::slice::from_ref(range), range, Access::Range)
    }

    /// A sequential scan of `range` as PostgreSQL does it: a predicate lock on
    /// the range (the relation lock) and every version examined.
    pub fn seq_scan(&mut self, range: &KeyRange) -> Result<Vec<Row>> {
        self.read_ranges(std::slice::from_ref(range), range, Access::Seq)
    }

    /// An index scan as PostgreSQL's btree does it: a gap lock over `gap` (the
    /// index pages visited), then a key lock on every row returned from
    /// `ranges`.
    pub fn index_scan(&mut self, ranges: &[KeyRange], gap: &KeyRange) -> Result<Vec<Row>> {
        self.read_ranges(ranges, gap, Access::Index)
    }

    fn read_ranges(&mut self, ranges: &[KeyRange], lock_range: &KeyRange, access: Access) -> Result<Vec<Row>> {
        self.check()?;
        self.refresh_safe();
        let snap = self.read_ts();
        let id = self.id;
        let tracked = self.tracked;
        let all = access == Access::Seq;
        let storage = &self.db.storage;
        type Found = Vec<(Vec<u8>, (TxnId, Option<Value>, bool, Vec<TxnId>))>;
        let scan = |range: &KeyRange| -> Found {
            storage.scan(range, |_, c| {
                let s = c.read(snap, id);
                let mut unseen = Vec::new();
                if tracked {
                    c.unseen_writers(snap, id, all, &mut unseen);
                }
                Some((s.writer, s.value.cloned(), s.own, unseen))
            })
        };
        let (found, failed): (Vec<Found>, Option<Reason>) = if tracked {
            let mut ssi = self.db.ssi.lock().unwrap();
            if let Err(reason) = ssi.check_doomed(id, false) {
                drop(ssi);
                return Err(self.fail(Error::Serialization(reason)));
            }
            let kind = if access == Access::Index { RangeKind::Gap } else { RangeKind::Predicate };
            ssi.lock(id, Target::Range(lock_range.clone(), kind));
            let mut out = Vec::new();
            let mut failed = None;
            'ranges: for range in ranges {
                let f = scan(range);
                for (key, (_, value, own, unseen)) in &f {
                    if let Some(r) = unseen.iter().find_map(|&w| ssi.conflict_out(id, w).err()) {
                        failed = Some(r);
                        out.push(f);
                        break 'ranges;
                    }
                    if access == Access::Index && value.is_some() && !own {
                        ssi.lock(id, Target::Key(key.clone()));
                    }
                }
                out.push(f);
            }
            (out, failed)
        } else {
            (ranges.iter().map(scan).collect(), None)
        };
        let mut rows = Vec::new();
        for (range, f) in ranges.iter().zip(found) {
            if let Some(rec) = &mut self.rec {
                let observed = f.iter().filter(|(_, (w, ..))| *w != INIT_TXN).map(|(k, (w, ..))| (k.clone(), *w)).collect();
                rec.reads.push(Read::Range { range: range.clone(), observed, at: snap });
            }
            rows.extend(f.into_iter().filter_map(|(k, (_, v, ..))| v.map(|v| (k, v))));
        }
        if let Some(reason) = failed {
            return Err(self.fail(Error::Serialization(reason)));
        }
        Ok(rows)
    }

    /// Writes a value (insert or update).
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        self.write(key, Some(value.to_vec()), None)
    }

    /// Inserts a key that must not exist yet.
    pub fn insert(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        self.write(key, Some(value.to_vec()), Some(WriteKind::Insert))
    }

    /// Replaces the value of an existing key (a no-op returning false if the
    /// key is not visible).
    pub fn update(&mut self, key: &[u8], value: &[u8]) -> Result<bool> {
        self.check()?;
        if !self.exists(key) {
            return Ok(false);
        }
        self.write(key, Some(value.to_vec()), Some(WriteKind::Update))?;
        Ok(true)
    }

    /// Deletes a key. Returns whether it existed.
    pub fn delete(&mut self, key: &[u8]) -> Result<bool> {
        self.check()?;
        if !self.exists(key) {
            return Ok(false);
        }
        self.write(key, None, Some(WriteKind::Delete))?;
        Ok(true)
    }

    fn exists(&self, key: &[u8]) -> bool {
        let snap = self.read_ts();
        self.db.storage.with_chain(key, |c| c.is_some_and(|c| c.exists(snap, self.id)))
    }

    fn write(&mut self, key: &[u8], value: Option<Value>, kind: Option<WriteKind>) -> Result<()> {
        self.check()?;
        if self.opts.read_only {
            return Err(self.fail(Error::ReadOnly));
        }
        let id = self.id;
        let fcw = self.opts.level != IsolationLevel::ReadCommitted;
        let snap = self.read_ts();
        let tombstone = value.is_none();
        let storage = &self.db.storage;
        let has_value = !tombstone;
        let check = || -> std::result::Result<WriteKind, Error> {
            let (conflict, exists) = storage.with_chain(key, |c| match c {
                Some(c) => (fcw && c.committed_after(snap).is_some(), c.exists(snap, id)),
                None => (false, false),
            });
            if conflict {
                return Err(Error::WriteConflict);
            }
            let kind = kind.unwrap_or(match (has_value, exists) {
                (false, _) => WriteKind::Delete,
                (true, true) => WriteKind::Update,
                (true, false) => WriteKind::Insert,
            });
            if kind == WriteKind::Insert && exists {
                return Err(Error::Duplicate);
            }
            Ok(kind)
        };
        let r = if self.tracked {
            let mut ssi = self.db.ssi.lock().unwrap();
            let r = (|| {
                ssi.check_doomed(id, true).map_err(Error::Serialization)?;
                let kind = check()?;
                ssi.assign_xid(id);
                ssi.conflict_in(id, key, kind).map_err(Error::Serialization)?;
                storage.with_chain_mut(key, |c| c.write(id, value));
                Ok(())
            })();
            drop(ssi);
            r
        } else {
            check().map(|_| storage.with_chain_mut(key, |c| c.write(id, value)))
        };
        if let Err(e) = r {
            // Keep the write SSI refused in the record: it is the write that
            // would have closed the cycle.
            if matches!(e, Error::Serialization(_)) && self.written.insert(key.to_vec(), tombstone).is_none() {
                self.writes.push(key.to_vec());
            }
            return Err(self.fail(e));
        }
        if self.written.insert(key.to_vec(), tombstone).is_none() {
            self.writes.push(key.to_vec());
        }
        Ok(())
    }

    /// Commits. Returns the commit timestamp (`None` for a transaction that
    /// wrote nothing).
    pub fn commit(&mut self) -> Result<Option<Ts>> {
        self.check()?;
        let db = Arc::clone(&self.db);
        let mut ssi = if self.tracked { Some(db.ssi.lock().unwrap()) } else { None };
        let mut ts = None;
        let guard = db.commit_lock.lock().unwrap();
        // First committer wins: a key committed by someone else after our
        // snapshot means we lost the race.
        if self.opts.level != IsolationLevel::ReadCommitted {
            let snap = self.snapshot;
            let lost = self.writes.iter().any(|key| {
                db.storage.with_chain(key, |c| c.is_some_and(|c| c.committed_after(snap).is_some()))
            });
            if lost {
                drop(guard);
                drop(ssi);
                return Err(self.fail(Error::WriteConflict));
            }
        }
        if let Some(s) = ssi.as_mut() {
            if let Err(reason) = s.precommit(self.id) {
                drop(guard);
                drop(ssi);
                return Err(self.fail(Error::Serialization(reason)));
            }
        }
        if !self.writes.is_empty() {
            let t = db.now() + 1;
            for key in &self.writes {
                db.storage.with_chain_mut(key, |c| c.commit(self.id, t));
            }
            db.clock.store(t, Ordering::SeqCst);
            ts = Some(t);
        }
        drop(guard);
        if let Some(mut s) = ssi {
            s.release(self.id, true, ts);
            self.tracked = false;
        }
        db.finish(self.id);
        self.state = State::Committed;
        self.record(Outcome::Committed, ts);
        let n = db.stats.commits.fetch_add(1, Ordering::Relaxed) + 1;
        if db.cfg.gc_interval > 0 && n % db.cfg.gc_interval == 0 {
            crate::gc::vacuum(&db);
        }
        Ok(ts)
    }

    /// Rolls back. Safe to call on a failed transaction.
    pub fn rollback(&mut self) {
        match self.state {
            State::Active => {
                self.undo();
                self.state = State::RolledBack;
                self.db.stats.aborts.fetch_add(1, Ordering::Relaxed);
                self.record(Outcome::RolledBack, None);
            }
            State::Failed => self.state = State::RolledBack,
            _ => {}
        }
    }
}

impl Drop for Txn {
    fn drop(&mut self) {
        self.rollback();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use IsolationLevel::*;

    fn db() -> Arc<Db> {
        Db::new(Config::default())
    }

    fn load(db: &Arc<Db>, pairs: &[(&str, &str)]) {
        let mut t = db.begin(ReadCommitted);
        for (k, v) in pairs {
            t.put(k.as_bytes(), v.as_bytes()).unwrap();
        }
        t.commit().unwrap();
    }

    fn get(t: &mut Txn, k: &str) -> Option<String> {
        t.get(k.as_bytes()).unwrap().map(|v| String::from_utf8(v).unwrap())
    }

    #[test]
    fn parse_levels() {
        assert_eq!(IsolationLevel::parse("RC"), Some(ReadCommitted));
        assert_eq!(IsolationLevel::parse("si"), Some(SnapshotIsolation));
        assert_eq!(IsolationLevel::parse("ssi"), Some(Serializable));
        assert_eq!(IsolationLevel::parse("x"), None);
        assert_eq!(Serializable.short(), "SSI");
        assert_eq!(ReadCommitted.short(), "RC");
        assert_eq!(SnapshotIsolation.short(), "SI");
        assert_eq!(IsolationLevel::ALL.len(), 3);
    }

    #[test]
    fn no_dirty_reads_and_own_writes_visible() {
        let db = db();
        load(&db, &[("x", "1")]);
        let mut a = db.begin(ReadCommitted);
        let mut b = db.begin(ReadCommitted);
        a.put(b"x", b"2").unwrap();
        assert_eq!(get(&mut a, "x").as_deref(), Some("2"));
        assert_eq!(get(&mut b, "x").as_deref(), Some("1"));
        a.commit().unwrap();
        // Read Committed: the next statement sees the new commit.
        assert_eq!(get(&mut b, "x").as_deref(), Some("2"));
        b.commit().unwrap();
        assert_eq!(db.active_count(), 0);
    }

    #[test]
    fn snapshot_reads_are_stable() {
        let db = db();
        load(&db, &[("x", "1"), ("y", "1")]);
        let mut s = db.begin(SnapshotIsolation);
        let mut w = db.begin(ReadCommitted);
        w.put(b"x", b"2").unwrap();
        w.delete(b"y").unwrap();
        w.put(b"z", b"new").unwrap();
        w.commit().unwrap();
        assert_eq!(get(&mut s, "x").as_deref(), Some("1"));
        assert_eq!(get(&mut s, "y").as_deref(), Some("1"));
        assert_eq!(get(&mut s, "z"), None);
        let rows = s.scan(&KeyRange::all()).unwrap();
        assert_eq!(rows.len(), 2);
        s.commit().unwrap();
        let mut r = db.begin(SnapshotIsolation);
        let rows = r.scan(&KeyRange::all()).unwrap();
        let keys: Vec<_> = rows.iter().map(|(k, _)| String::from_utf8(k.clone()).unwrap()).collect();
        assert_eq!(keys, vec!["x", "z"]);
    }

    #[test]
    fn rollback_and_drop_discard_writes() {
        let db = db();
        load(&db, &[("x", "1")]);
        let mut a = db.begin(SnapshotIsolation);
        a.put(b"x", b"9").unwrap();
        a.put(b"new", b"9").unwrap();
        a.rollback();
        assert_eq!(a.get(b"x"), Err(Error::Finished));
        {
            let mut b = db.begin(SnapshotIsolation);
            b.put(b"x", b"8").unwrap();
        }
        let mut c = db.begin(SnapshotIsolation);
        assert_eq!(get(&mut c, "x").as_deref(), Some("1"));
        assert_eq!(get(&mut c, "new"), None);
        assert!(!c.delete(b"missing").unwrap());
        assert_eq!(db.storage_stats(), (1, 1));
        assert_eq!(db.stats.aborts.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn read_only_rejects_writes() {
        let db = db();
        let mut t = db.begin_with(TxnOptions { level: SnapshotIsolation, read_only: true });
        assert_eq!(t.put(b"x", b"1"), Err(Error::ReadOnly));
        assert!(!t.is_active());
        assert_eq!(t.get(b"x"), Err(Error::Aborted));
        assert_eq!(t.commit(), Err(Error::Aborted));
        t.rollback();
        assert_eq!(t.commit(), Err(Error::Finished));
    }

    #[test]
    fn commit_timestamps_and_accessors() {
        let db = db();
        let mut t = db.begin(Serializable);
        assert_eq!(t.level(), Serializable);
        assert_eq!(t.snapshot(), 0);
        assert!(t.id() > INIT_TXN);
        t.put(b"a", b"1").unwrap();
        assert_eq!(t.commit(), Ok(Some(1)));
        let mut r = db.begin(Serializable);
        assert_eq!(r.commit(), Ok(None));
        assert_eq!(db.now(), 1);
        assert_eq!(db.stats.commits.load(Ordering::Relaxed), 2);
        for e in [Error::WriteConflict, Error::ReadOnly, Error::Duplicate, Error::Aborted, Error::Finished] {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn first_committer_wins_under_snapshot_isolation() {
        let db = db();
        load(&db, &[("x", "0")]);
        // Both read, one commits first, the other's write then fails.
        let mut a = db.begin(SnapshotIsolation);
        let mut b = db.begin(SnapshotIsolation);
        assert_eq!(get(&mut a, "x").as_deref(), Some("0"));
        assert_eq!(get(&mut b, "x").as_deref(), Some("0"));
        a.put(b"x", b"1").unwrap();
        a.commit().unwrap();
        assert_eq!(b.put(b"x", b"1"), Err(Error::WriteConflict));
        assert_eq!(b.commit(), Err(Error::Aborted));
        // Both write before either commits: the second commit fails.
        let mut c = db.begin(Serializable);
        let mut d = db.begin(SnapshotIsolation);
        c.put(b"x", b"2").unwrap();
        d.put(b"x", b"3").unwrap();
        c.commit().unwrap();
        assert_eq!(d.commit(), Err(Error::WriteConflict));
        assert_eq!(db.stats.write_conflicts.load(Ordering::Relaxed), 2);
        // Read Committed has no such check: the later commit wins.
        let mut e = db.begin(ReadCommitted);
        let mut f = db.begin(ReadCommitted);
        e.put(b"x", b"4").unwrap();
        f.put(b"x", b"5").unwrap();
        e.commit().unwrap();
        f.commit().unwrap();
        let mut r = db.begin(SnapshotIsolation);
        assert_eq!(get(&mut r, "x").as_deref(), Some("5"));
    }

    #[test]
    fn snapshot_isolation_allows_write_skew() {
        let db = db();
        load(&db, &[("alice", "on"), ("bob", "on")]);
        let mut a = db.begin(SnapshotIsolation);
        let mut b = db.begin(SnapshotIsolation);
        let on = |t: &mut Txn| ["alice", "bob"].iter().filter(|k| get(t, k).as_deref() == Some("on")).count();
        assert_eq!(on(&mut a), 2);
        assert_eq!(on(&mut b), 2);
        a.put(b"alice", b"off").unwrap();
        b.put(b"bob", b"off").unwrap();
        a.commit().unwrap();
        b.commit().unwrap();
        let mut r = db.begin(SnapshotIsolation);
        assert_eq!(on(&mut r), 0);
    }

    #[test]
    fn horizon_tracks_oldest_snapshot() {
        let db = db();
        assert_eq!(db.horizon(), 0);
        load(&db, &[("x", "1")]);
        let old = db.begin(SnapshotIsolation);
        load(&db, &[("x", "2")]);
        assert_eq!(db.horizon(), 1);
        drop(old);
        assert_eq!(db.horizon(), 2);
        assert_eq!(db.config().gc_interval, 1024);
    }

    #[test]
    fn history_records_observed_versions_and_checker_finds_anomalies() {
        use crate::checker::{check, Anomaly};
        let db = Db::new(Config { record_history: true, ..Config::default() });
        load(&db, &[("alice", "on"), ("bob", "on")]);
        // Write skew under SI.
        let mut a = db.begin(SnapshotIsolation);
        let mut b = db.begin(SnapshotIsolation);
        a.scan(&KeyRange::all()).unwrap();
        b.get(b"alice").unwrap();
        b.get(b"bob").unwrap();
        a.put(b"alice", b"off").unwrap();
        b.put(b"bob", b"off").unwrap();
        b.delete(b"bob").unwrap();
        a.commit().unwrap();
        b.commit().unwrap();
        // A write conflict and a rollback are recorded too.
        let mut c = db.begin(SnapshotIsolation);
        let mut d = db.begin(SnapshotIsolation);
        c.put(b"alice", b"x").unwrap();
        d.put(b"alice", b"y").unwrap();
        c.commit().unwrap();
        assert!(d.commit().is_err());
        let mut e = db.begin(ReadCommitted);
        e.put(b"carol", b"on").unwrap();
        e.rollback();
        let h = db.history().unwrap();
        assert_eq!(h.outcomes(), [4, 1, 0, 1]);
        let rec_b = h.txns.iter().find(|t| t.id == b.id()).unwrap();
        assert_eq!(rec_b.writes, vec![(b"bob".to_vec(), true)]);
        assert!(matches!(&rec_b.reads[0], Read::Item { observed, .. } if *observed != INIT_TXN));
        let r = check(&h);
        assert_eq!(r.count(Anomaly::G2), 1, "{r}");
        assert!(Db::new(Config::default()).history().is_none());
    }

    #[test]
    fn concurrent_increments_under_read_committed_lose_updates_but_never_tear() {
        let db = db();
        load(&db, &[("a", "0"), ("b", "0")]);
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let db = Arc::clone(&db);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let mut t = db.begin(ReadCommitted);
                        let a: u64 = String::from_utf8(t.get(b"a").unwrap().unwrap()).unwrap().parse().unwrap();
                        let v = (a + 1).to_string();
                        t.put(b"a", v.as_bytes()).unwrap();
                        t.put(b"b", v.as_bytes()).unwrap();
                        t.commit().unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Both keys are always written together, so every snapshot agrees.
        let mut s = db.begin(SnapshotIsolation);
        assert_eq!(s.get(b"a").unwrap(), s.get(b"b").unwrap());
        assert_eq!(db.stats.commits.load(Ordering::Relaxed), 801);
    }
}
