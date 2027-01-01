//! tiny-mvcc: an in-memory transactional key-value engine with multi-version
//! concurrency control and three isolation levels (Read Committed, Snapshot
//! Isolation and Serializable Snapshot Isolation).
//!
//! Module map:
//! - [`version`]: version chains with begin/end commit timestamps (xmin/xmax).
//! - [`storage`]: a sharded map from keys to version chains.
//! - [`txn`]: the transaction manager, snapshots, reads, writes, commit, abort.
//! - [`gc`]: vacuum of versions that no live snapshot can see.
//! - [`history`]: a recorder of every read and write with the version observed.
//! - [`checker`]: Adya's direct serialization graph and anomaly classes.
//! - [`lock`]: SIREAD predicate locks on keys and ranges, with promotion.
//! - [`ssi`]: rw-antidependency tracking and dangerous structure detection.
//! - [`sql`]: a small SQL layer, enough to run PostgreSQL's isolation specs.
//! - [`spec`]: a parser and runner for PostgreSQL isolation `.spec` files.
//! - [`stress`]: multithreaded random workloads with full checking.
//! - [`demo`]: step-by-step demos of the classic anomalies.
//! - [`cli`]: the `tiny-mvcc` command line.

pub mod checker;
pub mod demo;
pub mod cli;
pub mod gc;
pub mod history;
pub mod lock;
pub mod sql;
pub mod spec;
pub mod ssi;
pub mod storage;
pub mod stress;
pub mod txn;
pub mod version;
