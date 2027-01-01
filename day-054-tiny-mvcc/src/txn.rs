//! Transaction manager: snapshots, reads, writes, commit and abort.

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_levels() {
        assert_eq!(IsolationLevel::parse("RC"), Some(IsolationLevel::ReadCommitted));
        assert_eq!(IsolationLevel::parse("si"), Some(IsolationLevel::SnapshotIsolation));
        assert_eq!(IsolationLevel::parse("ssi"), Some(IsolationLevel::Serializable));
        assert_eq!(IsolationLevel::parse("x"), None);
        assert_eq!(IsolationLevel::Serializable.short(), "SSI");
        assert_eq!(IsolationLevel::ReadCommitted.short(), "RC");
        assert_eq!(IsolationLevel::SnapshotIsolation.short(), "SI");
    }
}
