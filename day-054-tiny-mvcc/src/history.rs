//! History recording: every read and write with the version it observed.
//!
//! A version is named by the transaction that wrote it, so a read records the
//! writer of what it saw (`INIT_TXN` for "nothing there yet"). A range read
//! records the range plus the writer of every key it found, live or deleted.
//! Every read also records its snapshot timestamp, so for a key it did not
//! find the checker can tell "not born yet" from "deleted, and vacuumed since".
//! That is enough to rebuild Adya's graph, predicate reads included.

use crate::storage::KeyRange;
use crate::txn::IsolationLevel;
use crate::version::{Ts, TxnId};
use std::sync::Mutex;

/// "Work out what was visible from the snapshot timestamp": recorded when a
/// point read saw no version (not written yet, or deleted and vacuumed).
pub const DERIVE: TxnId = TxnId::MAX;

/// One read, with the snapshot timestamp `at` it read at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Read {
    /// A point read of `key` that saw the version written by `observed`.
    Item { key: Vec<u8>, observed: TxnId, at: Ts },
    /// A range read that found these keys (with their writers). Keys in the
    /// range that it did not list saw whatever was committed at `at`: either
    /// nothing yet, or a delete that vacuum has since removed.
    Range { range: KeyRange, observed: Vec<(Vec<u8>, TxnId)>, at: Ts },
}

/// How a transaction ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Committed,
    /// Aborted by the engine because of a write-write conflict.
    WriteConflict,
    /// Aborted by SSI as a possible serialization anomaly.
    Serialization,
    /// Rolled back by the client or failed for another reason.
    RolledBack,
}

/// Everything one transaction did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxnRecord {
    pub id: TxnId,
    pub level: IsolationLevel,
    /// Snapshot at begin.
    pub start: Ts,
    /// Commit timestamp (`None` if it wrote nothing or did not commit).
    pub commit: Option<Ts>,
    /// The clock when it finished (commit or abort).
    pub end: Ts,
    pub outcome: Outcome,
    pub reads: Vec<Read>,
    /// Keys written, with `true` for a delete. For an aborted transaction
    /// these are the writes it had staged.
    pub writes: Vec<(Vec<u8>, bool)>,
}

impl TxnRecord {
    /// An empty record.
    pub fn new(id: TxnId, level: IsolationLevel, start: Ts) -> TxnRecord {
        TxnRecord {
            id,
            level,
            start,
            commit: None,
            end: start,
            outcome: Outcome::RolledBack,
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }

    /// True if it committed.
    pub fn committed(&self) -> bool {
        self.outcome == Outcome::Committed
    }
}

/// A finished history.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct History {
    pub txns: Vec<TxnRecord>,
}

impl History {
    /// Committed transactions only.
    pub fn committed(&self) -> impl Iterator<Item = &TxnRecord> {
        self.txns.iter().filter(|t| t.committed())
    }

    /// Number of transactions with each outcome: committed, write conflict,
    /// serialization failure, rolled back.
    pub fn outcomes(&self) -> [usize; 4] {
        let mut n = [0; 4];
        for t in &self.txns {
            n[match t.outcome {
                Outcome::Committed => 0,
                Outcome::WriteConflict => 1,
                Outcome::Serialization => 2,
                Outcome::RolledBack => 3,
            }] += 1;
        }
        n
    }
}

/// Thread-safe collector of finished transactions.
#[derive(Default)]
pub struct Recorder {
    txns: Mutex<Vec<TxnRecord>>,
}

impl Recorder {
    /// Stores a finished transaction.
    pub fn push(&self, rec: TxnRecord) {
        self.txns.lock().unwrap().push(rec);
    }

    /// A copy of everything recorded so far, in finish order.
    pub fn snapshot(&self) -> History {
        History { txns: self.txns.lock().unwrap().clone() }
    }

    /// Number of recorded transactions.
    pub fn len(&self) -> usize {
        self.txns.lock().unwrap().len()
    }

    /// True if nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorder_collects() {
        let r = Recorder::default();
        assert!(r.is_empty());
        let mut a = TxnRecord::new(1, IsolationLevel::Serializable, 0);
        a.outcome = Outcome::Committed;
        r.push(a);
        let mut b = TxnRecord::new(2, IsolationLevel::Serializable, 0);
        b.outcome = Outcome::Serialization;
        r.push(b);
        let mut c = TxnRecord::new(3, IsolationLevel::Serializable, 0);
        c.outcome = Outcome::WriteConflict;
        r.push(c);
        r.push(TxnRecord::new(4, IsolationLevel::ReadCommitted, 0));
        assert_eq!(r.len(), 4);
        let h = r.snapshot();
        assert_eq!(h.committed().count(), 1);
        assert_eq!(h.outcomes(), [1, 1, 1, 1]);
    }
}
