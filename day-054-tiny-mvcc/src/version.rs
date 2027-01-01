//! Version chains. Each committed version carries the commit timestamp of the
//! transaction that created it (`begin`, like PostgreSQL's xmin) and of the
//! one that replaced it (`end`, like xmax). Uncommitted writes sit in a small
//! pending list until their transaction commits or aborts.
//!
//! A snapshot `s` sees the committed version with `begin <= s < end`, or its
//! own pending write if it has one.

/// Transaction identifier. 0 is reserved for the initial (empty) state.
pub type TxnId = u64;
/// Commit timestamp. A snapshot is the last commit timestamp it can see.
pub type Ts = u64;
/// Stored values are plain bytes.
pub type Value = Vec<u8>;

/// The pseudo transaction that "wrote" every key's initial, absent version.
pub const INIT_TXN: TxnId = 0;
/// End timestamp of a version that has not been replaced.
pub const TS_INF: Ts = Ts::MAX;

/// A committed version. `value == None` is a tombstone (the key was deleted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version {
    pub writer: TxnId,
    pub begin: Ts,
    pub end: Ts,
    pub value: Option<Value>,
}

/// An uncommitted write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pending {
    pub writer: TxnId,
    pub value: Option<Value>,
}

/// What a read returned: the version's writer (`INIT_TXN` if nothing was
/// visible), its value (`None` for absent or deleted), and whether it was the
/// reader's own uncommitted write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen<'a> {
    pub writer: TxnId,
    pub value: Option<&'a Value>,
    pub own: bool,
}

/// All versions of one key, oldest committed first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    pub committed: Vec<Version>,
    pub pending: Vec<Pending>,
}

impl Chain {
    /// Index of the committed version visible at snapshot `snap`.
    pub fn visible_index(&self, snap: Ts) -> Option<usize> {
        let n = self.committed.partition_point(|v| v.begin <= snap);
        if n == 0 {
            return None;
        }
        let v = &self.committed[n - 1];
        debug_assert!(v.end > snap);
        Some(n - 1)
    }

    /// The reader's own pending write, if any.
    pub fn own_pending(&self, me: TxnId) -> Option<&Pending> {
        self.pending.iter().find(|p| p.writer == me)
    }

    /// Reads the key at snapshot `snap` as transaction `me`.
    pub fn read(&self, snap: Ts, me: TxnId) -> Seen<'_> {
        if let Some(p) = self.own_pending(me) {
            return Seen { writer: me, value: p.value.as_ref(), own: true };
        }
        match self.visible_index(snap) {
            Some(i) => {
                let v = &self.committed[i];
                Seen { writer: v.writer, value: v.value.as_ref(), own: false }
            }
            None => Seen { writer: INIT_TXN, value: None, own: false },
        }
    }

    /// True if a live (non-tombstone) value is visible to `me` at `snap`.
    pub fn exists(&self, snap: Ts, me: TxnId) -> bool {
        self.read(snap, me).value.is_some()
    }

    /// Stages an uncommitted write by `me`, replacing an earlier one.
    pub fn write(&mut self, me: TxnId, value: Option<Value>) {
        if let Some(p) = self.pending.iter_mut().find(|p| p.writer == me) {
            p.value = value;
        } else {
            self.pending.push(Pending { writer: me, value });
        }
    }

    /// Publishes `me`'s pending write with commit timestamp `ts`.
    /// Returns false if `me` had nothing pending here.
    pub fn commit(&mut self, me: TxnId, ts: Ts) -> bool {
        let Some(pos) = self.pending.iter().position(|p| p.writer == me) else {
            return false;
        };
        let p = self.pending.remove(pos);
        if let Some(last) = self.committed.last_mut() {
            debug_assert!(last.begin < ts);
            last.end = ts;
        }
        self.committed.push(Version { writer: me, begin: ts, end: TS_INF, value: p.value });
        true
    }

    /// Drops `me`'s pending write.
    pub fn abort(&mut self, me: TxnId) {
        self.pending.retain(|p| p.writer != me);
    }

    /// The newest committed version.
    pub fn latest(&self) -> Option<&Version> {
        self.committed.last()
    }

    /// Writer of the newest committed version if it committed after `snap`
    /// (a write-write conflict for a snapshot transaction).
    pub fn committed_after(&self, snap: Ts) -> Option<TxnId> {
        self.latest().filter(|v| v.begin > snap).map(|v| v.writer)
    }

    /// Transactions whose writes to this key a reader at `snap` did not see,
    /// in the order PostgreSQL's heap access would find them:
    ///
    /// - the writer of the version that replaced the visible one (its xmax),
    /// - if nothing is visible, the creators of the invisible versions,
    /// - with `all` (a sequential scan, which examines every tuple), also the
    ///   creators of every newer invisible version.
    ///
    /// Deletes count as versions here: a key inserted and deleted by a
    /// concurrent transaction was still written by it.
    pub fn unseen_writers(&self, snap: Ts, me: TxnId, all: bool, out: &mut Vec<TxnId>) {
        if self.own_pending(me).is_some() {
            return;
        }
        let push = |w: TxnId, out: &mut Vec<TxnId>| {
            if w != me && w != INIT_TXN && !out.contains(&w) {
                out.push(w);
            }
        };
        let vis = self.visible_index(snap);
        let first_newer = match vis {
            Some(i) => {
                if i + 1 < self.committed.len() {
                    push(self.committed[i + 1].writer, out);
                } else {
                    for p in &self.pending {
                        push(p.writer, out);
                    }
                }
                i + 1
            }
            None => {
                for v in &self.committed {
                    push(v.writer, out);
                }
                for p in &self.pending {
                    push(p.writer, out);
                }
                self.committed.len()
            }
        };
        if all {
            for v in &self.committed[first_newer.min(self.committed.len())..] {
                push(v.writer, out);
            }
            for p in &self.pending {
                push(p.writer, out);
            }
        }
    }

    /// Removes versions that no snapshot at or after `horizon` can see.
    /// Returns the number of versions removed.
    pub fn prune(&mut self, horizon: Ts) -> usize {
        let keep_from = self.committed.partition_point(|v| v.end <= horizon);
        self.committed.drain(..keep_from);
        let mut removed = keep_from;
        // A lone tombstone that everyone sees carries no information.
        if self.pending.is_empty()
            && self.committed.len() == 1
            && self.committed[0].value.is_none()
            && self.committed[0].begin <= horizon
        {
            self.committed.clear();
            removed += 1;
        }
        removed
    }

    /// True when the chain holds nothing and can be removed from storage.
    pub fn is_empty(&self) -> bool {
        self.committed.is_empty() && self.pending.is_empty()
    }

    /// Number of stored versions, committed and pending.
    pub fn len(&self) -> usize {
        self.committed.len() + self.pending.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Option<Value> {
        Some(s.as_bytes().to_vec())
    }

    fn chain_with(commits: &[(TxnId, Ts, Option<&str>)]) -> Chain {
        let mut c = Chain::default();
        for &(w, ts, val) in commits {
            c.write(w, val.map(|s| s.as_bytes().to_vec()));
            assert!(c.commit(w, ts));
        }
        c
    }

    #[test]
    fn constants() {
        assert_eq!(INIT_TXN, 0);
        assert!(TS_INF > 1 << 60);
    }

    #[test]
    fn visibility_by_snapshot() {
        let c = chain_with(&[(1, 10, Some("a")), (2, 20, Some("b")), (3, 30, None)]);
        assert_eq!(c.read(5, 9).writer, INIT_TXN);
        assert_eq!(c.read(5, 9).value, None);
        assert_eq!(c.read(10, 9).value, v("a").as_ref());
        assert_eq!(c.read(19, 9).writer, 1);
        assert_eq!(c.read(20, 9).value, v("b").as_ref());
        assert_eq!(c.read(30, 9).writer, 3);
        assert_eq!(c.read(30, 9).value, None);
        assert!(c.exists(25, 9));
        assert!(!c.exists(35, 9));
        assert_eq!(c.committed[0].end, 20);
        assert_eq!(c.committed[2].end, TS_INF);
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn own_pending_wins_and_abort_discards() {
        let mut c = chain_with(&[(1, 10, Some("a"))]);
        c.write(5, v("mine"));
        c.write(6, v("theirs"));
        let seen = c.read(10, 5);
        assert!(seen.own);
        assert_eq!(seen.value, v("mine").as_ref());
        assert_eq!(c.read(10, 7).value, v("a").as_ref());
        c.write(5, None);
        assert_eq!(c.read(10, 5).value, None);
        assert_eq!(c.pending.len(), 2);
        c.abort(5);
        assert_eq!(c.pending.len(), 1);
        assert!(!c.commit(5, 11));
        assert!(c.commit(6, 11));
        assert_eq!(c.read(11, 7).value, v("theirs").as_ref());
        assert_eq!(c.committed_after(10), Some(6));
        assert_eq!(c.committed_after(11), None);
        assert_eq!(c.latest().unwrap().writer, 6);
    }

    #[test]
    fn unseen_writers_rules() {
        let mut c = chain_with(&[(1, 10, Some("a")), (2, 20, Some("b")), (3, 30, Some("c"))]);
        c.write(4, v("d"));
        let mut out = vec![];
        // Sees version 1: its successor (2) replaced it.
        c.unseen_writers(15, 9, false, &mut out);
        assert_eq!(out, vec![2]);
        out.clear();
        c.unseen_writers(15, 9, true, &mut out);
        assert_eq!(out, vec![2, 3, 4]);
        out.clear();
        // Sees the newest committed version: the pending writer replaces it.
        c.unseen_writers(35, 9, false, &mut out);
        assert_eq!(out, vec![4]);
        out.clear();
        // Sees nothing: every creator is unseen.
        c.unseen_writers(5, 9, false, &mut out);
        assert_eq!(out, vec![1, 2, 3, 4]);
        out.clear();
        // A concurrent insert that was then deleted still counts.
        let mut d = Chain::default();
        d.write(7, None);
        d.unseen_writers(5, 9, false, &mut out);
        assert_eq!(out, vec![7]);
        out.clear();
        // Own pending write: nothing to report.
        c.unseen_writers(5, 4, true, &mut out);
        assert!(out.is_empty());
        // The reader itself is never reported.
        c.unseen_writers(15, 2, false, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn prune_keeps_what_horizon_needs() {
        let mut c = chain_with(&[(1, 10, Some("a")), (2, 20, Some("b")), (3, 30, Some("c"))]);
        assert_eq!(c.prune(5), 0);
        assert_eq!(c.prune(25), 1);
        assert_eq!(c.read(25, 9).value, v("b").as_ref());
        assert_eq!(c.read(30, 9).value, v("c").as_ref());
        assert_eq!(c.prune(1000), 1);
        assert_eq!(c.committed.len(), 1);
        let mut d = chain_with(&[(1, 10, Some("a")), (2, 20, None)]);
        assert_eq!(d.prune(20), 2);
        assert!(d.is_empty());
        let mut e = chain_with(&[(1, 10, None)]);
        e.write(7, v("x"));
        assert_eq!(e.prune(50), 0);
        assert!(!e.is_empty());
    }
}
