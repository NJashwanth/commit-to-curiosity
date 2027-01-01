//! Serializable Snapshot Isolation: rw-antidependency tracking.
//!
//! This is a port of the algorithm in PostgreSQL's
//! `src/backend/storage/lmgr/predicate.c` (Ports and Grittner, VLDB 2012),
//! which refines Cahill, Röhm and Fekete (SIGMOD 2008).
//!
//! Snapshot isolation only lets through anomalies whose dependency graph
//! contains a *dangerous structure*: two consecutive rw-antidependencies
//! between concurrent transactions,
//!
//! ```text
//!     T_in --rw--> T_pivot --rw--> T_out
//! ```
//!
//! where T_out commits first. SSI records every rw edge as it appears (a
//! reader finds a version it cannot see, or a writer finds a SIREAD lock) and
//! aborts one transaction when an edge would complete such a structure, or
//! when a commit would make one real. Read-only transactions get extra
//! slack: they can only be T_in if T_out committed before their snapshot.
//!
//! Sequence numbers follow PostgreSQL: each serializable commit takes two
//! (`prepare_seq` at the pre-commit check, `commit_seq` after it), and
//! `last_commit_before_snapshot` is the last one issued when the transaction
//! took its snapshot.

use crate::lock::{LockConfig, LockTable, Target, WriteKind};
use crate::version::{Ts, TxnId};
use std::collections::HashMap;
use std::fmt;

/// Commit sequence numbers.
pub type Seq = u64;
/// "Not set".
pub const INVALID_SEQ: Seq = Seq::MAX;

const COMMITTED: u32 = 1;
const PREPARED: u32 = 2;
const DOOMED: u32 = 4;
const ROLLED_BACK: u32 = 8;
const READ_ONLY: u32 = 16;
const RO_SAFE: u32 = 32;
const RO_UNSAFE: u32 = 64;
const CONFLICT_OUT: u32 = 128;
const DID_WRITE: u32 = 256;

/// Why SSI cancelled a transaction (PostgreSQL's "reason code").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    /// It wrote and became the pivot of a dangerous structure.
    PivotDuringWrite,
    /// It read a version written by a committed pivot.
    ConflictOutToPivotDuringRead,
    /// Another transaction marked it as the pivot; it found out at commit.
    PivotDuringCommit,
    /// It was marked as the pivot and found out while reading.
    DoomedDuringRead,
    /// It was marked as the pivot and found out while writing.
    DoomedDuringWrite,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Reason::PivotDuringWrite => "Canceled on identification as a pivot, during write.",
            Reason::ConflictOutToPivotDuringRead => "Canceled on conflict out to pivot, during read.",
            Reason::PivotDuringCommit => "Canceled on identification as a pivot, during commit attempt.",
            Reason::DoomedDuringRead => "Canceled on identification as a pivot, during conflict out checking.",
            Reason::DoomedDuringWrite => "Canceled on identification as a pivot, during conflict in checking.",
        })
    }
}

/// One serializable transaction (PostgreSQL's SERIALIZABLEXACT).
#[derive(Clone, Debug)]
pub struct Sxact {
    pub id: TxnId,
    flags: u32,
    /// Engine snapshot (for "did the reader see this writer's commit?").
    pub snapshot: Ts,
    /// Engine commit timestamp once committed with writes.
    pub commit_ts: Option<Ts>,
    /// Transaction-id style counters used to decide whether a committed lock
    /// holder was concurrent with a writer: the oldest write-transaction id
    /// running at snapshot time, and the next id when this one finished.
    pub xid: Option<u64>,
    pub xmin: u64,
    pub finished_before: u64,
    pub last_commit_before_snapshot: Seq,
    pub prepare_seq: Seq,
    pub commit_seq: Seq,
    pub earliest_out_conflict_commit: Seq,
    /// Writers this transaction has an rw edge to (it read, they wrote).
    pub out_conflicts: Vec<TxnId>,
    /// Readers with an rw edge to this transaction.
    pub in_conflicts: Vec<TxnId>,
    /// Read-only: the writers that could still make it unsafe. Read-write:
    /// the read-only transactions it could make unsafe.
    pub possible_unsafe: Vec<TxnId>,
}

impl Sxact {
    fn has(&self, f: u32) -> bool {
        self.flags & f != 0
    }
    pub fn is_committed(&self) -> bool {
        self.has(COMMITTED)
    }
    pub fn is_prepared(&self) -> bool {
        self.has(PREPARED)
    }
    pub fn is_doomed(&self) -> bool {
        self.has(DOOMED)
    }
    pub fn is_read_only(&self) -> bool {
        self.has(READ_ONLY)
    }
    pub fn is_ro_safe(&self) -> bool {
        self.has(RO_SAFE)
    }
    pub fn is_ro_unsafe(&self) -> bool {
        self.has(RO_UNSAFE)
    }
    pub fn has_conflict_out(&self) -> bool {
        self.has(CONFLICT_OUT)
    }
    fn is_active(&self) -> bool {
        !self.has(COMMITTED | ROLLED_BACK)
    }
}

/// How a serializable transaction starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Tracked by SSI.
    Tracked,
    /// A read-only transaction with no concurrent writers: its snapshot is
    /// already safe and it runs as plain snapshot isolation.
    Safe,
}

/// Counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SsiStats {
    pub rw_conflicts: u64,
    pub dooms: u64,
    pub safe_snapshots: u64,
}

/// All SSI state. Every method expects the caller to hold the one SSI mutex.
pub struct SsiState {
    sxacts: HashMap<TxnId, Sxact>,
    pub locks: LockTable,
    last_commit_seq: Seq,
    writable: usize,
    next_xid: u64,
    /// Committed transactions kept because some running one overlaps them.
    finished: Vec<TxnId>,
    pub stats: SsiStats,
}

impl SsiState {
    /// Empty state.
    pub fn new(cfg: LockConfig) -> SsiState {
        SsiState {
            sxacts: HashMap::new(),
            locks: LockTable::new(cfg),
            last_commit_seq: 1,
            writable: 0,
            next_xid: 3,
            finished: Vec::new(),
            stats: SsiStats::default(),
        }
    }

    /// Looks up a transaction.
    pub fn get(&self, id: TxnId) -> Option<&Sxact> {
        self.sxacts.get(&id)
    }

    /// Number of tracked transactions (running and retained committed ones).
    pub fn len(&self) -> usize {
        self.sxacts.len()
    }

    /// True if nothing is tracked.
    pub fn is_empty(&self) -> bool {
        self.sxacts.is_empty()
    }

    fn sx(&self, id: TxnId) -> &Sxact {
        &self.sxacts[&id]
    }

    fn sx_mut(&mut self, id: TxnId) -> &mut Sxact {
        self.sxacts.get_mut(&id).unwrap()
    }

    fn xmin_now(&self) -> u64 {
        self.sxacts.values().filter(|s| s.is_active()).filter_map(|s| s.xid).min().unwrap_or(self.next_xid)
    }

    /// GetSerializableTransactionSnapshotInt: registers a transaction whose
    /// snapshot was taken while holding the SSI mutex.
    pub fn begin(&mut self, id: TxnId, snapshot: Ts, read_only: bool) -> Start {
        if read_only && self.writable == 0 {
            self.stats.safe_snapshots += 1;
            return Start::Safe;
        }
        let sx = Sxact {
            id,
            flags: if read_only { READ_ONLY } else { 0 },
            snapshot,
            commit_ts: None,
            xid: None,
            xmin: self.xmin_now(),
            finished_before: u64::MAX,
            last_commit_before_snapshot: self.last_commit_seq,
            prepare_seq: INVALID_SEQ,
            commit_seq: INVALID_SEQ,
            earliest_out_conflict_commit: INVALID_SEQ,
            out_conflicts: Vec::new(),
            in_conflicts: Vec::new(),
            possible_unsafe: Vec::new(),
        };
        if read_only {
            let writers: Vec<TxnId> = self
                .sxacts
                .values()
                .filter(|o| !o.is_committed() && !o.is_doomed() && !o.is_read_only())
                .map(|o| o.id)
                .collect();
            if writers.is_empty() {
                self.stats.safe_snapshots += 1;
                return Start::Safe;
            }
            let mut writers = writers;
            writers.sort();
            for &w in &writers {
                self.sx_mut(w).possible_unsafe.push(id);
            }
            let mut sx = sx;
            sx.possible_unsafe = writers;
            self.sxacts.insert(id, sx);
        } else {
            self.writable += 1;
            self.sxacts.insert(id, sx);
        }
        Start::Tracked
    }

    /// Gives a writing transaction its transaction-id counter.
    pub fn assign_xid(&mut self, id: TxnId) {
        let next = self.next_xid;
        let s = self.sx_mut(id);
        if s.xid.is_none() {
            s.xid = Some(next);
            self.next_xid += 1;
        }
    }

    /// Records a SIREAD lock.
    pub fn lock(&mut self, id: TxnId, target: Target) {
        self.locks.acquire(id, target);
    }

    /// Fails if another transaction already doomed `id`.
    pub fn check_doomed(&self, id: TxnId, writing: bool) -> Result<(), Reason> {
        if self.sx(id).is_doomed() {
            return Err(if writing { Reason::DoomedDuringWrite } else { Reason::DoomedDuringRead });
        }
        Ok(())
    }

    /// True if a read-only transaction has become safe. The caller then stops
    /// SSI checks for it; its state is released.
    pub fn take_ro_safe(&mut self, id: TxnId) -> bool {
        if self.sx(id).is_ro_safe() {
            self.release(id, false, None);
            self.stats.safe_snapshots += 1;
            return true;
        }
        false
    }

    fn conflict_exists(&self, reader: TxnId, writer: TxnId) -> bool {
        self.sx(reader).out_conflicts.contains(&writer)
    }

    /// CheckForSerializableConflictOut: `reader` read a key and did not see
    /// the version `writer` made.
    pub fn conflict_out(&mut self, reader: TxnId, writer: TxnId) -> Result<(), Reason> {
        if writer == reader {
            return Ok(());
        }
        let Some(w) = self.sxacts.get(&writer) else {
            return Ok(()); // not serializable, rolled back, or long finished
        };
        if w.is_doomed() {
            return Ok(());
        }
        let r = self.sx(reader);
        if r.is_read_only()
            && w.is_committed()
            && (!w.has_conflict_out() || r.last_commit_before_snapshot < w.earliest_out_conflict_commit)
        {
            // The read-only reader can appear to run before the writer.
            return Ok(());
        }
        let concurrent = match w.commit_ts {
            Some(ts) => ts > r.snapshot,
            None => !w.is_committed(),
        };
        if !concurrent || self.conflict_exists(reader, writer) {
            return Ok(());
        }
        self.flag(reader, writer, reader)
    }

    /// CheckForSerializableConflictIn: `writer` is about to write `key`.
    /// Returns an error if the writer must abort.
    pub fn conflict_in(&mut self, writer: TxnId, key: &[u8], kind: WriteKind) -> Result<(), Reason> {
        self.sx_mut(writer).flags |= DID_WRITE;
        let xmin = self.sx(writer).xmin;
        for holder in self.locks.holders(key, kind) {
            if holder == writer {
                continue;
            }
            let Some(h) = self.sxacts.get(&holder) else { continue };
            if !h.is_doomed()
                && (!h.is_committed() || xmin < h.finished_before)
                && !self.conflict_exists(holder, writer)
            {
                self.flag(holder, writer, writer)?;
            }
        }
        // The writer's own tuple-level lock is redundant now.
        self.locks.release_key(writer, key);
        Ok(())
    }

    /// FlagRWConflict: checks for a dangerous structure, then records
    /// `reader --rw--> writer`. `me` is the transaction doing the check.
    fn flag(&mut self, reader: TxnId, writer: TxnId, me: TxnId) -> Result<(), Reason> {
        self.on_conflict_check(reader, writer, me)?;
        self.sx_mut(reader).out_conflicts.push(writer);
        self.sx_mut(writer).in_conflicts.push(reader);
        self.stats.rw_conflicts += 1;
        Ok(())
    }

    /// OnConflict_CheckForSerializationFailure.
    fn on_conflict_check(&mut self, reader: TxnId, writer: TxnId, me: TxnId) -> Result<(), Reason> {
        let r = self.sx(reader);
        let w = self.sx(writer);
        // R --> W --> T2 with W already committed and flagged: W's out
        // conflict committed first.
        let mut failure = w.is_committed() && w.has_conflict_out();
        // W became a pivot with an out-conflict T2 that committed first.
        if !failure {
            for &t2id in &w.out_conflicts {
                let t2 = self.sx(t2id);
                if t2.is_prepared()
                    && (!r.is_committed() || t2.prepare_seq <= r.commit_seq)
                    && (!w.is_committed() || t2.prepare_seq <= w.commit_seq)
                    && (!r.is_read_only() || t2.prepare_seq <= r.last_commit_before_snapshot)
                {
                    failure = true;
                    break;
                }
            }
        }
        // T0 --> R --> W with W committed: R is the pivot.
        if !failure && w.is_prepared() && !r.is_read_only() {
            for &t0id in &r.in_conflicts {
                let t0 = self.sx(t0id);
                if !t0.is_doomed()
                    && (!t0.is_committed() || t0.commit_seq >= w.prepare_seq)
                    && (!t0.is_read_only() || t0.last_commit_before_snapshot >= w.prepare_seq)
                {
                    failure = true;
                    break;
                }
            }
        }
        if !failure {
            return Ok(());
        }
        if me == writer {
            return Err(Reason::PivotDuringWrite);
        }
        if self.sx(writer).is_prepared() {
            return Err(Reason::ConflictOutToPivotDuringRead);
        }
        self.stats.dooms += 1;
        self.sx_mut(writer).flags |= DOOMED;
        Ok(())
    }

    /// PreCommit_CheckForSerializationFailure.
    pub fn precommit(&mut self, id: TxnId) -> Result<(), Reason> {
        if self.sx(id).is_doomed() {
            return Err(Reason::PivotDuringCommit);
        }
        let mut doom = Vec::new();
        for &near in &self.sx(id).in_conflicts {
            let n = self.sx(near);
            if !n.is_committed() && !n.is_doomed() {
                for &far in &n.in_conflicts {
                    let f = self.sx(far);
                    if far == id || (!f.is_committed() && !f.is_read_only() && !f.is_doomed()) {
                        doom.push(near);
                        break;
                    }
                }
            }
        }
        for near in doom {
            self.stats.dooms += 1;
            self.sx_mut(near).flags |= DOOMED;
        }
        self.last_commit_seq += 1;
        let seq = self.last_commit_seq;
        let s = self.sx_mut(id);
        s.prepare_seq = seq;
        s.flags |= PREPARED;
        Ok(())
    }

    fn remove_edge(&mut self, reader: TxnId, writer: TxnId) {
        if let Some(r) = self.sxacts.get_mut(&reader) {
            r.out_conflicts.retain(|&x| x != writer);
        }
        if let Some(w) = self.sxacts.get_mut(&writer) {
            w.in_conflicts.retain(|&x| x != reader);
        }
    }

    fn remove_unsafe_link(&mut self, a: TxnId, b: TxnId) {
        if let Some(x) = self.sxacts.get_mut(&a) {
            x.possible_unsafe.retain(|&y| y != b);
        }
        if let Some(x) = self.sxacts.get_mut(&b) {
            x.possible_unsafe.retain(|&y| y != a);
        }
    }

    /// FlagSxactUnsafe.
    fn flag_unsafe(&mut self, ro: TxnId) {
        self.sx_mut(ro).flags |= RO_UNSAFE;
        for w in std::mem::take(&mut self.sx_mut(ro).possible_unsafe) {
            self.remove_unsafe_link(ro, w);
        }
    }

    /// ReleasePredicateLocks: the transaction committed (with its engine
    /// commit timestamp, if it wrote) or rolled back.
    pub fn release(&mut self, id: TxnId, commit: bool, commit_ts: Option<Ts>) {
        let next_xid = self.next_xid;
        let declared_ro;
        {
            let s = self.sx_mut(id);
            declared_ro = s.is_read_only();
            s.finished_before = next_xid;
            if commit {
                s.flags |= COMMITTED;
                s.commit_ts = commit_ts;
                if !s.has(DID_WRITE) {
                    s.flags |= READ_ONLY;
                }
            } else {
                s.flags |= DOOMED | ROLLED_BACK;
                s.flags &= !PREPARED;
            }
        }
        if commit {
            self.last_commit_seq += 1;
            let seq = self.last_commit_seq;
            self.sx_mut(id).commit_seq = seq;
        }
        if !declared_ro {
            self.writable -= 1;
        } else {
            for w in std::mem::take(&mut self.sx_mut(id).possible_unsafe) {
                self.remove_unsafe_link(id, w);
            }
        }
        // Out conflicts to committed transactions set CONFLICT_OUT.
        let outs = self.sx(id).out_conflicts.clone();
        for w in outs {
            let (w_committed, w_prep, w_lcbs) = {
                let x = self.sx(w);
                (x.is_committed(), x.prepare_seq, x.last_commit_before_snapshot)
            };
            let me = self.sx_mut(id);
            if commit && !me.is_read_only() && w_committed {
                if !me.has_conflict_out() || w_prep < me.earliest_out_conflict_commit {
                    me.earliest_out_conflict_commit = w_prep;
                }
                me.flags |= CONFLICT_OUT;
            }
            if !commit || w_committed || w_lcbs >= self.last_commit_seq {
                self.remove_edge(id, w);
            }
        }
        let ins = self.sx(id).in_conflicts.clone();
        for r in ins {
            let x = self.sx(r);
            if !commit || x.is_committed() || x.is_read_only() {
                self.remove_edge(r, id);
            }
        }
        if !declared_ro {
            let did_write = self.sx(id).has(DID_WRITE);
            let ros = self.sx(id).possible_unsafe.clone();
            for ro in ros {
                let me = self.sx(id);
                let unsafe_now = commit
                    && did_write
                    && me.has_conflict_out()
                    && me.earliest_out_conflict_commit <= self.sx(ro).last_commit_before_snapshot;
                if unsafe_now {
                    self.flag_unsafe(ro);
                } else {
                    self.remove_unsafe_link(id, ro);
                    let r = self.sx_mut(ro);
                    if r.possible_unsafe.is_empty() && !r.is_ro_unsafe() {
                        r.flags |= RO_SAFE;
                    }
                }
            }
        }
        if commit {
            self.finished.push(id);
        } else {
            self.free(id);
        }
        self.clear_old();
    }

    /// Removes a transaction and everything pointing at it.
    fn free(&mut self, id: TxnId) {
        if let Some(s) = self.sxacts.remove(&id) {
            for w in s.out_conflicts {
                if let Some(x) = self.sxacts.get_mut(&w) {
                    x.in_conflicts.retain(|&y| y != id);
                }
            }
            for r in s.in_conflicts {
                if let Some(x) = self.sxacts.get_mut(&r) {
                    x.out_conflicts.retain(|&y| y != id);
                }
            }
            for o in s.possible_unsafe {
                if let Some(x) = self.sxacts.get_mut(&o) {
                    x.possible_unsafe.retain(|&y| y != id);
                }
            }
        }
        self.locks.release(id);
    }

    /// ClearOldPredicateLocks: drops committed transactions that finished
    /// before every running transaction's xmin.
    fn clear_old(&mut self) {
        let active_xmin = self.sxacts.values().filter(|s| s.is_active()).map(|s| s.xmin).min();
        let (gone, keep): (Vec<TxnId>, Vec<TxnId>) = self
            .finished
            .iter()
            .partition(|&&id| active_xmin.is_none_or(|x| self.sx(id).finished_before <= x));
        self.finished = keep;
        for id in gone {
            self.free(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lock::RangeKind;
    use crate::storage::KeyRange;

    fn state() -> SsiState {
        SsiState::new(LockConfig::default())
    }

    #[test]
    fn reasons_have_text() {
        for r in [
            Reason::PivotDuringWrite,
            Reason::ConflictOutToPivotDuringRead,
            Reason::PivotDuringCommit,
            Reason::DoomedDuringRead,
            Reason::DoomedDuringWrite,
        ] {
            assert!(r.to_string().starts_with("Canceled"));
        }
    }

    #[test]
    fn write_skew_dooms_the_second_committer() {
        // T1 and T2 both read x and y, T1 writes x, T2 writes y.
        let mut s = state();
        assert_eq!(s.begin(1, 0, false), Start::Tracked);
        assert_eq!(s.begin(2, 0, false), Start::Tracked);
        for t in [1, 2] {
            s.lock(t, Target::Key(b"x".to_vec()));
            s.lock(t, Target::Key(b"y".to_vec()));
        }
        s.assign_xid(1);
        s.conflict_in(1, b"x", WriteKind::Update).unwrap();
        s.assign_xid(2);
        s.conflict_in(2, b"y", WriteKind::Update).unwrap();
        assert_eq!(s.get(1).unwrap().in_conflicts, vec![2]);
        assert_eq!(s.get(1).unwrap().out_conflicts, vec![2]);
        s.precommit(1).unwrap();
        s.release(1, true, Some(1));
        assert!(s.get(2).unwrap().is_doomed());
        assert_eq!(s.check_doomed(2, true), Err(Reason::DoomedDuringWrite));
        assert_eq!(s.check_doomed(2, false), Err(Reason::DoomedDuringRead));
        assert_eq!(s.precommit(2), Err(Reason::PivotDuringCommit));
        s.release(2, false, None);
        assert!(s.is_empty());
        assert!(s.locks.is_empty());
        assert_eq!(s.stats.dooms, 1);
    }

    #[test]
    fn pivot_during_write_after_out_conflict_committed() {
        // T2 reads y (T3 writes y and commits: T2 -rw-> T3), then T1 reads x
        // and T2 writes x: T1 -rw-> T2 -rw-> T3 with T3 first. T2 fails.
        let mut s = state();
        for t in [1, 2, 3] {
            s.begin(t, 0, false);
        }
        s.lock(2, Target::Key(b"y".to_vec()));
        s.assign_xid(3);
        s.conflict_in(3, b"y", WriteKind::Update).unwrap();
        s.precommit(3).unwrap();
        s.release(3, true, Some(1));
        s.lock(1, Target::Key(b"x".to_vec()));
        s.assign_xid(2);
        assert_eq!(s.conflict_in(2, b"x", WriteKind::Update), Err(Reason::PivotDuringWrite));
        assert!(s.len() >= 2);
    }

    #[test]
    fn conflict_out_to_committed_pivot_fails_the_reader() {
        // T2 -rw-> T3 (T3 committed first), T2 commits with CONFLICT_OUT.
        // Then T1 reads something T2 wrote that it cannot see: T1 fails.
        let mut s = state();
        for t in [1, 2, 3] {
            s.begin(t, 0, false);
        }
        s.lock(2, Target::Key(b"y".to_vec()));
        s.assign_xid(3);
        s.conflict_in(3, b"y", WriteKind::Update).unwrap();
        s.precommit(3).unwrap();
        s.release(3, true, Some(1));
        s.assign_xid(2);
        s.conflict_in(2, b"x", WriteKind::Update).unwrap();
        s.precommit(2).unwrap();
        s.release(2, true, Some(2));
        assert!(s.get(2).unwrap().has_conflict_out());
        assert_eq!(s.conflict_out(1, 2), Err(Reason::ConflictOutToPivotDuringRead));
        // Writers that are unknown, the reader itself, or already visible are ignored.
        assert_eq!(s.conflict_out(1, 99), Ok(()));
        assert_eq!(s.conflict_out(1, 1), Ok(()));
    }

    #[test]
    fn read_only_reader_can_serialize_first() {
        // A committed writer with no conflict out is no threat to a
        // read-only transaction that missed its write.
        let mut s = state();
        s.begin(1, 0, false);
        assert_eq!(s.begin(2, 0, true), Start::Tracked);
        assert_eq!(s.get(2).unwrap().possible_unsafe, vec![1]);
        s.assign_xid(1);
        s.conflict_in(1, b"x", WriteKind::Insert).unwrap();
        s.precommit(1).unwrap();
        s.release(1, true, Some(1));
        assert_eq!(s.conflict_out(2, 1), Ok(()));
        assert!(s.get(2).unwrap().out_conflicts.is_empty());
        // With no writers left it became safe.
        assert!(s.take_ro_safe(2));
        assert!(s.get(2).is_none());
        assert_eq!(s.begin(3, 1, true), Start::Safe);
        assert_eq!(s.stats.safe_snapshots, 2);
    }

    #[test]
    fn unsafe_read_only_snapshot() {
        // W1 reads y, W2 writes y and commits (W1 -rw-> W2). A read-only R
        // takes its snapshot now; W1 then writes x and commits with a
        // conflict out to W2, which committed before R's snapshot: R unsafe.
        let mut s = state();
        s.begin(1, 0, false);
        s.begin(2, 0, false);
        s.lock(1, Target::Key(b"y".to_vec()));
        s.assign_xid(2);
        s.conflict_in(2, b"y", WriteKind::Update).unwrap();
        s.precommit(2).unwrap();
        s.release(2, true, Some(1));
        assert_eq!(s.begin(3, 1, true), Start::Tracked);
        assert!(!s.take_ro_safe(3));
        s.assign_xid(1);
        s.conflict_in(1, b"x", WriteKind::Update).unwrap();
        s.precommit(1).unwrap();
        s.release(1, true, Some(2));
        let r = s.get(3).unwrap();
        assert!(r.is_ro_unsafe() && !r.is_ro_safe());
        assert!(r.possible_unsafe.is_empty());
    }

    #[test]
    fn ranges_and_cleanup() {
        let mut s = state();
        s.begin(1, 0, false);
        s.lock(1, Target::Range(KeyRange::prefix(b"room/"), RangeKind::Predicate));
        s.begin(2, 0, false);
        s.assign_xid(2);
        s.conflict_in(2, b"room/9", WriteKind::Insert).unwrap();
        assert_eq!(s.get(2).unwrap().in_conflicts, vec![1]);
        s.precommit(1).unwrap();
        s.release(1, true, None);
        // T1 is kept while T2 still runs.
        assert!(s.get(1).is_some());
        s.precommit(2).unwrap();
        s.release(2, true, Some(1));
        assert!(s.is_empty());
    }
}
