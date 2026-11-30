//! Append-only file persistence.
//!
//! Every write command that succeeds is appended to the file in RESP, the same
//! encoding clients use, so the file is replayed by feeding it back through the
//! normal parser and command table. Three details keep replay exact:
//!
//! * Relative expiry (`EX`, `EXPIRE`) is rewritten to an absolute deadline
//!   (`PXAT`, `PEXPIREAT`), so a key does not get a fresh TTL on every restart.
//! * A key removed by expiry is logged as `DEL`, so a later command that
//!   re-creates the key as a different type replays against the same state.
//! * A transaction is logged as `MULTI ... EXEC`. A tail that stops before its
//!   `EXEC` is dropped as a whole, so half a transaction never applies.
//!
//! A crash can leave a partial last entry. [`load`] detects it, skips it and
//! reports where the valid data ends so the file can be truncated there.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::watch;

use crate::commands::{self, Exec};
use crate::db::Db;
use crate::resp::{parse_request, Value};

/// When to call fsync on the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsyncPolicy {
    /// After every write: no acknowledged command is ever lost, but slowest.
    Always,
    /// Once a second in the background: lose at most about a second of writes.
    EverySec,
    /// Never explicitly; the operating system decides.
    No,
}

impl FsyncPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            FsyncPolicy::Always => "always",
            FsyncPolicy::EverySec => "everysec",
            FsyncPolicy::No => "no",
        }
    }
}

impl FromStr for FsyncPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "always" => Ok(FsyncPolicy::Always),
            "everysec" => Ok(FsyncPolicy::EverySec),
            "no" => Ok(FsyncPolicy::No),
            other => Err(format!(
                "invalid fsync policy '{other}' (use always, everysec or no)"
            )),
        }
    }
}

/// Appends one command to `out` as a RESP array of bulk strings.
pub fn encode_command(args: &[Vec<u8>], out: &mut Vec<u8>) {
    out.push(b'*');
    out.extend_from_slice(args.len().to_string().as_bytes());
    out.extend_from_slice(b"\r\n");
    for arg in args {
        out.push(b'$');
        out.extend_from_slice(arg.len().to_string().as_bytes());
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(arg);
        out.extend_from_slice(b"\r\n");
    }
}

/// An open append-only file.
pub struct Aof {
    file: Mutex<File>,
    policy: FsyncPolicy,
    dirty: AtomicBool,
    path: PathBuf,
}

impl Aof {
    /// Opens `path` for appending, creating it and its directory if needed.
    pub fn open(path: &Path, policy: FsyncPolicy) -> io::Result<Aof> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Aof {
            file: Mutex::new(file),
            policy,
            dirty: AtomicBool::new(false),
            path: path.to_path_buf(),
        })
    }

    pub fn policy(&self) -> FsyncPolicy {
        self.policy
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes commands to the file in one `write`, then fsyncs if the policy
    /// is `always`.
    pub fn append(&self, commands: &[Vec<Vec<u8>>]) -> io::Result<()> {
        if commands.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::new();
        for args in commands {
            encode_command(args, &mut buf);
        }
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.write_all(&buf)?;
        if self.policy == FsyncPolicy::Always {
            file.sync_data()?;
        } else {
            self.dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Forces buffered data to disk now.
    pub fn sync(&self) -> io::Result<()> {
        let file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.sync_data()?;
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// Syncs only if something was written since the last sync. Returns whether
    /// it did.
    pub fn sync_if_dirty(&self) -> io::Result<bool> {
        if self.dirty.swap(false, Ordering::AcqRel) {
            let file = self.file.lock().unwrap_or_else(|e| e.into_inner());
            file.sync_data()?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }
}

/// Background task for the `everysec` policy.
pub async fn everysec_task(aof: Arc<Aof>, mut stop: watch::Receiver<bool>, period: Duration) {
    let mut ticker = tokio::time::interval(period);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let aof = aof.clone();
                if let Ok(Err(e)) = tokio::task::spawn_blocking(move || aof.sync_if_dirty()).await {
                    eprintln!("aof: fsync failed: {e}");
                }
            }
            _ = stop.changed() => return,
        }
    }
}

/// Commands whose reply `0` means "nothing happened", so they are not logged.
const NOOP_ON_ZERO: &[&str] = &[
    "del",
    "expire",
    "pexpire",
    "expireat",
    "pexpireat",
    "persist",
    "hdel",
];

/// Whether a command that just ran belongs in the file.
pub fn should_log(name: &str, write: bool, reply: &Value) -> bool {
    if !write || reply.is_error() || *reply == Value::Null {
        return false;
    }
    !(*reply == Value::Integer(0) && NOOP_ON_ZERO.contains(&name))
}

/// The form of a command that is stored in the file, chosen after the command
/// has run so it can use the exact deadline the database ended up with.
pub fn rewrite_for_aof(db: &Db, args: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let name = args[0].to_ascii_lowercase();
    let del = || vec![b"DEL".to_vec(), args[1].clone()];
    match name.as_slice() {
        b"set" => match db.deadline(&args[1]) {
            // A deadline already in the past stored nothing.
            None => del(),
            Some(None) => vec![b"SET".to_vec(), args[1].clone(), args[2].clone()],
            Some(Some(at)) => vec![
                b"SET".to_vec(),
                args[1].clone(),
                args[2].clone(),
                b"PXAT".to_vec(),
                at.to_string().into_bytes(),
            ],
        },
        b"expire" | b"pexpire" | b"expireat" | b"pexpireat" => match db.deadline(&args[1]) {
            Some(Some(at)) => vec![
                b"PEXPIREAT".to_vec(),
                args[1].clone(),
                at.to_string().into_bytes(),
            ],
            // The deadline was in the past, so the key was deleted.
            _ => del(),
        },
        _ => args.to_vec(),
    }
}

/// What [`load`] found in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadReport {
    /// Commands applied, counting each `MULTI ... EXEC` block as one.
    pub commands: usize,
    /// Length in bytes of the valid prefix of the file.
    pub valid_len: u64,
    pub file_len: u64,
}

impl LoadReport {
    /// True if the file ended in a partial entry that was skipped.
    pub fn truncated(&self) -> bool {
        self.file_len > self.valid_len
    }
}

fn corrupt(pos: usize, what: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("corrupt append-only file at byte {pos}: {what}"),
    )
}

/// Applies one logged command to the database.
fn apply(db: &mut Db, args: &[Vec<u8>], pos: usize) -> io::Result<()> {
    let spec = commands::lookup(&args[0]).ok_or_else(|| corrupt(pos, "unknown command"))?;
    match spec.exec {
        Exec::Db(handler) if commands::arity_ok(spec.arity, args.len()) => {
            handler(db, args);
            Ok(())
        }
        _ => Err(corrupt(pos, format!("cannot replay '{}'", spec.name))),
    }
}

/// Replays a file into `db`.
///
/// A partial entry at the very end is skipped and reported through the returned
/// [`LoadReport`]. Anything that is complete but invalid, or garbage before the
/// end, is an error: that is damage, not an interrupted write.
pub fn load(path: &Path, db: &mut Db) -> io::Result<LoadReport> {
    let data = match fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
    };
    db.loading = true;
    let result = replay(&data, db);
    db.loading = false;
    let (commands, valid) = result?;
    Ok(LoadReport {
        commands,
        valid_len: valid as u64,
        file_len: data.len() as u64,
    })
}

fn replay(data: &[u8], db: &mut Db) -> io::Result<(usize, usize)> {
    let mut pos = 0;
    let mut valid = 0;
    let mut applied = 0;
    let mut open_tx: Option<Vec<Vec<Vec<u8>>>> = None;
    while pos < data.len() {
        if data[pos] != b'*' {
            return Err(corrupt(pos, "entry does not start with '*'"));
        }
        let (args, used) = match parse_request(&data[pos..]) {
            Ok(Some(parsed)) => parsed,
            // Ran out of bytes in the middle of an entry.
            Ok(None) => break,
            Err(e) => return Err(corrupt(pos, e)),
        };
        let at = pos;
        pos += used;
        let Some(name) = args.first() else {
            valid = pos;
            continue;
        };
        match name.to_ascii_uppercase().as_slice() {
            b"MULTI" => {
                if open_tx.is_some() {
                    return Err(corrupt(at, "nested MULTI"));
                }
                open_tx = Some(Vec::new());
            }
            b"EXEC" => {
                let queued = open_tx
                    .take()
                    .ok_or_else(|| corrupt(at, "EXEC without MULTI"))?;
                for cmd in &queued {
                    apply(db, cmd, at)?;
                }
                applied += 1;
                valid = pos;
            }
            _ => match open_tx.as_mut() {
                Some(queue) => queue.push(args),
                None => {
                    apply(db, &args, at)?;
                    applied += 1;
                    valid = pos;
                }
            },
        }
    }
    // An unfinished MULTI block is dropped, and `valid` still points before it.
    Ok((applied, valid))
}

/// Replays `path` into `db`, trims any partial tail off the file, and opens it
/// for appending.
pub fn load_and_open(
    path: &Path,
    policy: FsyncPolicy,
    db: &mut Db,
) -> io::Result<(Aof, LoadReport)> {
    let report = load(path, db)?;
    if report.truncated() {
        let file = OpenOptions::new().write(true).open(path)?;
        file.set_len(report.valid_len)?;
        file.sync_all()?;
    }
    Ok((Aof::open(path, policy)?, report))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tempfile::TempDir;

    use super::*;
    use crate::expiry::ManualClock;
    use crate::session::{Session, Shared};

    fn s(strs: &[&str]) -> Vec<Vec<u8>> {
        strs.iter().map(|p| p.as_bytes().to_vec()).collect()
    }

    /// A database logging to `dir/appendonly.aof`.
    struct Rig {
        session: Session,
        shared: Arc<Shared>,
        clock: ManualClock,
        path: PathBuf,
    }

    fn rig(dir: &TempDir, policy: FsyncPolicy) -> Rig {
        let clock = ManualClock::new(1_000_000);
        let path = dir.path().join("appendonly.aof");
        let mut db = Db::new(Arc::new(clock.clone()));
        let (aof, _) = load_and_open(&path, policy, &mut db).unwrap();
        db.track_expired = true;
        let shared = Shared::with_aof(db, Arc::new(aof));
        Rig {
            session: Session::new(shared.clone()),
            shared,
            clock,
            path,
        }
    }

    fn fresh_db(clock: &ManualClock) -> Db {
        Db::new(Arc::new(clock.clone()))
    }

    fn file(path: &Path) -> Vec<u8> {
        fs::read(path).unwrap()
    }

    fn run(r: &mut Rig, cmds: &[&[&str]]) {
        for c in cmds {
            r.session.exec_all(c);
        }
    }

    #[test]
    fn encodes_commands_as_resp_arrays() {
        let mut out = Vec::new();
        encode_command(&s(&["SET", "k", "v"]), &mut out);
        assert_eq!(out, b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n");
        let mut bin = Vec::new();
        encode_command(&[b"SET".to_vec(), vec![0, 13, 10]], &mut bin);
        assert_eq!(bin, b"*2\r\n$3\r\nSET\r\n$3\r\n\0\r\n\r\n");
    }

    #[test]
    fn fsync_policy_parsing() {
        assert_eq!("always".parse(), Ok(FsyncPolicy::Always));
        assert_eq!("EverySec".parse(), Ok(FsyncPolicy::EverySec));
        assert_eq!("no".parse(), Ok(FsyncPolicy::No));
        assert!("sometimes"
            .parse::<FsyncPolicy>()
            .unwrap_err()
            .contains("invalid fsync"));
        assert_eq!(FsyncPolicy::EverySec.as_str(), "everysec");
        assert_eq!(FsyncPolicy::Always.as_str(), "always");
        assert_eq!(FsyncPolicy::No.as_str(), "no");
    }

    #[test]
    fn writes_are_logged_and_reads_are_not() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "a", "1"],
                &["GET", "a"],
                &["INCR", "a"],
                &["EXISTS", "a"],
                &["TTL", "a"],
            ],
        );
        let mut want = Vec::new();
        encode_command(&s(&["SET", "a", "1"]), &mut want);
        encode_command(&s(&["INCR", "a"]), &mut want);
        assert_eq!(file(&r.path), want);
    }

    #[test]
    fn failed_and_no_op_commands_are_not_logged() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "text", "abc"],
                &["INCR", "text"],           // error
                &["LPUSH", "text", "x"],     // WRONGTYPE
                &["SET", "text", "z", "NX"], // condition failed
                &["DEL", "missing"],         // removed nothing
                &["EXPIRE", "missing", "5"], // no such key
                &["PERSIST", "text"],        // no TTL to remove
                &["LPOP", "missing"],        // nothing popped
                &["HDEL", "missing", "f"],
                &["PUBLISH", "ch", "x"],
                &["SUBSCRIBE", "ch"],
            ],
        );
        let mut want = Vec::new();
        encode_command(&s(&["SET", "text", "abc"]), &mut want);
        assert_eq!(file(&r.path), want);
    }

    #[test]
    fn hset_that_only_updates_is_still_logged() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[&["HSET", "h", "f", "1"], &["HSET", "h", "f", "2"]],
        );
        let mut fresh = fresh_db(&r.clock);
        load(&r.path, &mut fresh).unwrap();
        assert_eq!(fresh.dump(), r.shared.db().dump());
    }

    #[test]
    fn relative_expiry_is_stored_as_an_absolute_deadline() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "a", "1", "EX", "10"],
                &["SET", "b", "1"],
                &["EXPIRE", "b", "20"],
                &["SET", "c", "1", "PX", "1500"],
            ],
        );
        let mut want = Vec::new();
        encode_command(&s(&["SET", "a", "1", "PXAT", "1010000"]), &mut want);
        encode_command(&s(&["SET", "b", "1"]), &mut want);
        encode_command(&s(&["PEXPIREAT", "b", "1020000"]), &mut want);
        encode_command(&s(&["SET", "c", "1", "PXAT", "1001500"]), &mut want);
        assert_eq!(file(&r.path), want);
    }

    #[test]
    fn expire_in_the_past_is_logged_as_del() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "k", "v"],
                &["EXPIRE", "k", "-1"],
                &["SET", "j", "v", "PXAT", "5"],
            ],
        );
        let mut want = Vec::new();
        encode_command(&s(&["SET", "k", "v"]), &mut want);
        encode_command(&s(&["DEL", "k"]), &mut want);
        encode_command(&s(&["DEL", "j"]), &mut want);
        assert_eq!(file(&r.path), want);
    }

    #[test]
    fn replay_restores_state_exactly() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "str", "hello"],
                &["SET", "ttl", "v", "EX", "3600"],
                &["MSET", "a", "1", "b", "2"],
                &["INCRBY", "a", "41"],
                &["APPEND", "str", " world"],
                &["RPUSH", "list", "1", "2", "3"],
                &["LPUSH", "list", "0"],
                &["LPOP", "list"],
                &["HSET", "hash", "f1", "v1", "f2", "v2", "f3", "v3"],
                &["HDEL", "hash", "f2"],
                &["HINCRBY", "hash", "count", "7"],
                &["EXPIRE", "hash", "100"],
                &["DEL", "b"],
                &["SET", "gone", "x"],
                &["DEL", "gone"],
                &["MULTI"],
                &["SET", "tx1", "1"],
                &["RPUSH", "list", "tx"],
                &["EXEC"],
                &["SET", "persisted", "v", "EX", "50"],
                &["PERSIST", "persisted"],
            ],
        );
        let mut fresh = fresh_db(&r.clock);
        let report = load(&r.path, &mut fresh).unwrap();
        assert!(!report.truncated());
        assert_eq!(report.valid_len, file(&r.path).len() as u64);
        assert_eq!(fresh.dump(), r.shared.db().dump());
        assert!(!fresh.dump().is_empty());
    }

    #[test]
    fn replay_keeps_deadlines_that_passed_while_the_server_was_down() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["SET", "short", "v", "EX", "5"],
                &["SET", "long", "v", "EX", "5000"],
            ],
        );
        r.clock.advance(60_000);
        let mut fresh = fresh_db(&r.clock);
        load(&r.path, &mut fresh).unwrap();
        // Both are loaded; the short one is simply expired from now on.
        assert_eq!(fresh.len(), 2);
        assert!(!fresh.exists(b"short"));
        assert!(fresh.exists(b"long"));
    }

    #[test]
    fn expired_keys_are_logged_so_replay_stays_consistent() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(&mut r, &[&["SET", "k", "v", "PX", "100"]]);
        r.clock.advance(500);
        // The string expired, so this creates a brand new list under the same
        // key. Replaying RPUSH on top of a string would be WRONGTYPE.
        run(&mut r, &[&["RPUSH", "k", "item"]]);
        let text = String::from_utf8_lossy(&file(&r.path)).into_owned();
        assert!(text.contains("DEL"), "expiry must be logged: {text:?}");
        let mut fresh = fresh_db(&r.clock);
        load(&r.path, &mut fresh).unwrap();
        assert_eq!(fresh.dump(), r.shared.db().dump());
        assert_eq!(fresh.get_obj(b"k").unwrap().type_name(), "list");
    }

    #[test]
    fn active_sweep_logs_the_keys_it_deletes() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        for i in 0..30 {
            r.session
                .exec_all(&["SET", &format!("k{i}"), "v", "PX", "100"]);
        }
        r.session.exec_all(&["SET", "keep", "v"]);
        r.clock.advance(1_000);
        let mut removed = 0;
        for _ in 0..20 {
            removed += r.shared.sweep_expired();
        }
        assert_eq!(removed, 30);
        let mut fresh = fresh_db(&r.clock);
        load(&r.path, &mut fresh).unwrap();
        assert_eq!(fresh.dump(), r.shared.db().dump());
        assert_eq!(fresh.len(), 1);
    }

    #[test]
    fn transactions_are_logged_as_one_block() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["MULTI"],
                &["SET", "a", "1"],
                &["INCR", "a"],
                &["GET", "a"],
                &["EXEC"],
            ],
        );
        let mut want = Vec::new();
        for c in [
            &["MULTI"][..],
            &["SET", "a", "1"],
            &["INCR", "a"],
            &["EXEC"],
        ] {
            encode_command(&s(c), &mut want);
        }
        assert_eq!(file(&r.path), want);
    }

    #[test]
    fn read_only_transactions_log_nothing() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(
            &mut r,
            &[
                &["MULTI"],
                &["GET", "a"],
                &["EXEC"],
                &["MULTI"],
                &["SET", "x", "1"],
                &["DISCARD"],
            ],
        );
        assert!(file(&r.path).is_empty());
    }

    #[test]
    fn a_truncated_last_entry_is_skipped_at_every_cut_point() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::No);
        run(&mut r, &[&["SET", "a", "1"], &["RPUSH", "l", "x", "y"]]);
        let whole = file(&r.path);
        let mut prefix = Vec::new();
        encode_command(&s(&["SET", "a", "1"]), &mut prefix);
        let prefix_len = prefix.len();
        let mut expect = fresh_db(&r.clock);
        load(&r.path, &mut expect).unwrap();

        for cut in prefix_len..whole.len() {
            let p = dir.path().join(format!("cut{cut}.aof"));
            fs::write(&p, &whole[..cut]).unwrap();
            let mut db = fresh_db(&r.clock);
            let report = load(&p, &mut db).unwrap();
            assert_eq!(report.valid_len, prefix_len as u64, "cut {cut}");
            assert_eq!(report.truncated(), cut > prefix_len, "cut {cut}");
            assert_eq!(report.commands, 1, "cut {cut}");
            assert_eq!(db.len(), 1, "cut {cut}");
            assert!(db.exists(b"a"));
        }
        // The full file replays everything.
        assert_eq!(expect.len(), 2);
    }

    #[test]
    fn opening_trims_the_partial_tail_so_new_writes_stay_valid() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("a.aof");
        let mut good = Vec::new();
        encode_command(&s(&["SET", "a", "1"]), &mut good);
        let mut damaged = good.clone();
        damaged.extend_from_slice(b"*3\r\n$3\r\nSET\r\n$1\r\nb\r\n$5\r\nhel");
        fs::write(&path, &damaged).unwrap();

        let clock = ManualClock::new(0);
        let mut db = fresh_db(&clock);
        let (aof, report) = load_and_open(&path, FsyncPolicy::Always, &mut db).unwrap();
        assert!(report.truncated());
        assert_eq!(file(&path), good);
        aof.append(&[s(&["SET", "c", "3"])]).unwrap();

        let mut again = fresh_db(&clock);
        let report = load(&path, &mut again).unwrap();
        assert!(!report.truncated());
        assert_eq!(report.commands, 2);
        assert_eq!(again.len(), 2);
        assert!(again.exists(b"c"));
        assert!(!again.exists(b"b"));
    }

    #[test]
    fn an_unfinished_transaction_is_dropped_whole() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("a.aof");
        let mut data = Vec::new();
        for c in [
            &["SET", "before", "1"][..],
            &["MULTI"],
            &["SET", "x", "1"],
            &["SET", "y", "2"],
        ] {
            encode_command(&s(c), &mut data);
        }
        fs::write(&path, &data).unwrap();
        let clock = ManualClock::new(0);
        let mut db = fresh_db(&clock);
        let report = load(&path, &mut db).unwrap();
        assert_eq!(db.len(), 1);
        assert!(db.exists(b"before"));
        assert!(report.truncated());
        let mut first = Vec::new();
        encode_command(&s(&["SET", "before", "1"]), &mut first);
        assert_eq!(report.valid_len, first.len() as u64);
    }

    #[test]
    fn a_transaction_cut_inside_exec_is_dropped_whole() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("a.aof");
        let mut data = Vec::new();
        for c in [&["MULTI"][..], &["SET", "x", "1"], &["EXEC"]] {
            encode_command(&s(c), &mut data);
        }
        data.truncate(data.len() - 3);
        fs::write(&path, &data).unwrap();
        let mut db = fresh_db(&ManualClock::new(0));
        let report = load(&path, &mut db).unwrap();
        assert!(db.is_empty());
        assert_eq!(report.valid_len, 0);
        assert_eq!(report.commands, 0);
    }

    #[test]
    fn damage_that_is_not_a_truncated_tail_is_an_error() {
        let dir = TempDir::new().unwrap();
        let clock = ManualClock::new(0);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("garbage first", b"hello world\r\n".to_vec()),
            ("bad bulk length", b"*1\r\n$x\r\nSET\r\n".to_vec()),
            ("unknown command", b"*1\r\n$5\r\nBOGUS\r\n".to_vec()),
            (
                "not replayable",
                b"*2\r\n$9\r\nSUBSCRIBE\r\n$1\r\nc\r\n".to_vec(),
            ),
            ("bad arity", b"*1\r\n$3\r\nSET\r\n".to_vec()),
            ("exec alone", b"*1\r\n$4\r\nEXEC\r\n".to_vec()),
            (
                "nested multi",
                b"*1\r\n$5\r\nMULTI\r\n*1\r\n$5\r\nMULTI\r\n".to_vec(),
            ),
        ];
        for (name, bytes) in cases {
            let p = dir.path().join("bad.aof");
            fs::write(&p, &bytes).unwrap();
            let err = load(&p, &mut fresh_db(&clock)).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{name}");
            assert!(
                err.to_string().contains("corrupt append-only file"),
                "{name}: {err}"
            );
        }
    }

    #[test]
    fn a_missing_file_is_an_empty_database() {
        let dir = TempDir::new().unwrap();
        let mut db = fresh_db(&ManualClock::new(0));
        let report = load(&dir.path().join("nope.aof"), &mut db).unwrap();
        assert_eq!(
            report,
            LoadReport {
                commands: 0,
                valid_len: 0,
                file_len: 0
            }
        );
    }

    #[test]
    fn open_creates_missing_directories() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("data/nested/appendonly.aof");
        let aof = Aof::open(&path, FsyncPolicy::No).unwrap();
        assert!(path.exists());
        assert_eq!(aof.path(), path);
        assert_eq!(aof.policy(), FsyncPolicy::No);
        assert!(aof.append(&[]).is_ok());
    }

    #[test]
    fn always_policy_syncs_on_every_append() {
        let dir = TempDir::new().unwrap();
        let aof = Aof::open(&dir.path().join("a.aof"), FsyncPolicy::Always).unwrap();
        aof.append(&[s(&["SET", "a", "1"])]).unwrap();
        assert!(!aof.is_dirty());
        assert!(!aof.sync_if_dirty().unwrap());
    }

    #[test]
    fn everysec_and_no_defer_the_sync() {
        for policy in [FsyncPolicy::EverySec, FsyncPolicy::No] {
            let dir = TempDir::new().unwrap();
            let aof = Aof::open(&dir.path().join("a.aof"), policy).unwrap();
            aof.append(&[s(&["SET", "a", "1"])]).unwrap();
            assert!(aof.is_dirty());
            assert!(aof.sync_if_dirty().unwrap());
            assert!(!aof.is_dirty());
            assert!(!aof.sync_if_dirty().unwrap());
            aof.append(&[s(&["SET", "a", "2"])]).unwrap();
            aof.sync().unwrap();
            assert!(!aof.is_dirty());
        }
    }

    #[tokio::test]
    async fn everysec_task_flushes_in_the_background() {
        let dir = TempDir::new().unwrap();
        let aof = Arc::new(Aof::open(&dir.path().join("a.aof"), FsyncPolicy::EverySec).unwrap());
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = tokio::spawn(everysec_task(
            aof.clone(),
            stop_rx,
            Duration::from_millis(10),
        ));
        aof.append(&[s(&["SET", "a", "1"])]).unwrap();
        for _ in 0..200 {
            if !aof.is_dirty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(!aof.is_dirty());
        stop_tx.send(true).unwrap();
        task.await.unwrap();
    }

    #[test]
    fn log_decision_table() {
        assert!(should_log("set", true, &Value::ok()));
        assert!(should_log("hset", true, &Value::Integer(0)));
        assert!(should_log("del", true, &Value::Integer(2)));
        assert!(!should_log("del", true, &Value::Integer(0)));
        assert!(!should_log("get", false, &Value::Null));
        assert!(!should_log("set", true, &Value::Null));
        assert!(!should_log("incr", true, &Value::error("ERR x")));
    }

    #[test]
    fn replay_is_idempotent_across_restarts() {
        let dir = TempDir::new().unwrap();
        let mut r = rig(&dir, FsyncPolicy::Always);
        run(
            &mut r,
            &[
                &["SET", "a", "1"],
                &["RPUSH", "l", "x"],
                &["SET", "t", "v", "EX", "100"],
            ],
        );
        let before = r.shared.db().dump();
        drop(r.session);
        drop(r.shared);
        // "Restart" twice, adding a write in between.
        let mut second = rig(&dir, FsyncPolicy::Always);
        assert_eq!(second.shared.db().dump(), before);
        run(&mut second, &[&["INCR", "n"]]);
        let after = second.shared.db().dump();
        drop(second.session);
        drop(second.shared);
        let third = rig(&dir, FsyncPolicy::Always);
        assert_eq!(third.shared.db().dump(), after);
    }
}
