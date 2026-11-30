//! Executes commands on behalf of one client.
//!
//! A `Session` owns the per-connection state and talks to the shared state in
//! [`Shared`]. Keeping it separate from the socket code means every command can
//! be tested without any networking.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::aof::{self, Aof};
use crate::commands::{self, Exec, Handler, SessionCmd, Spec};
use crate::db::Db;
use crate::expiry::active_expire_cycle;
use crate::info::{self, Snapshot, Stats};
use crate::pubsub::{self, PubSub};
use crate::resp::Value;

/// State shared by every connection.
pub struct Shared {
    db: Mutex<Db>,
    pubsub: Mutex<PubSub>,
    aof: Option<Arc<Aof>>,
    stats: Stats,
    next_client_id: AtomicU64,
}

impl Shared {
    pub fn new(db: Db) -> Arc<Shared> {
        Shared::build(db, None)
    }

    /// Shared state whose write commands are also appended to `aof`.
    pub fn with_aof(db: Db, aof: Arc<Aof>) -> Arc<Shared> {
        Shared::build(db, Some(aof))
    }

    fn build(mut db: Db, aof: Option<Arc<Aof>>) -> Arc<Shared> {
        db.track_expired = aof.is_some();
        Arc::new(Shared {
            db: Mutex::new(db),
            pubsub: Mutex::new(PubSub::default()),
            aof,
            stats: Stats::new(),
            next_client_id: AtomicU64::new(1),
        })
    }

    pub fn aof(&self) -> Option<&Arc<Aof>> {
        self.aof.as_ref()
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The text for INFO, optionally limited to one section.
    pub fn info(&self, section: Option<&str>) -> String {
        let db = self.db();
        self.info_locked(&db, section)
    }

    /// Like [`Shared::info`] for a caller that already holds the database lock,
    /// such as EXEC. The mutex is not reentrant, so locking again would deadlock.
    fn info_locked(&self, db: &Db, section: Option<&str>) -> String {
        let (keys, keys_with_ttl, expired_keys, used_memory) = (
            db.len(),
            db.expiring_len(),
            db.expired_total(),
            db.memory_estimate(),
        );
        let snapshot = Snapshot {
            uptime_secs: self.stats.uptime().as_secs(),
            connected_clients: self.stats.connected_clients(),
            connections_received: self.stats.connections_received(),
            commands_processed: self.stats.commands_processed(),
            keys,
            keys_with_ttl,
            expired_keys,
            used_memory,
            pubsub_channels: self.pubsub().channel_count(),
            aof_enabled: self.aof.is_some(),
            aof_fsync: self.aof.as_ref().map_or("no", |a| a.policy().as_str()),
        };
        info::render(&snapshot, section)
    }

    /// Runs one active expiration cycle. Returns how many keys it deleted.
    pub fn sweep_expired(&self) -> usize {
        let mut db = self.db();
        let removed = active_expire_cycle(&mut db, &mut rand::thread_rng());
        let mut ops = Vec::new();
        self.collect_expired(&mut db, &mut ops);
        self.log(&ops, false);
        removed
    }

    /// Moves keys deleted by expiry into `ops` as `DEL` commands.
    fn collect_expired(&self, db: &mut Db, ops: &mut Vec<Vec<Vec<u8>>>) {
        if self.aof.is_some() {
            ops.extend(
                db.take_expired()
                    .into_iter()
                    .map(|k| vec![b"DEL".to_vec(), k]),
            );
        }
    }

    /// Runs one database command and records what the append-only file needs.
    /// The caller holds the database lock for as long as `ops` is being built,
    /// which is what keeps the file in the same order as execution.
    fn run_db(
        &self,
        db: &mut Db,
        spec: &Spec,
        handler: Handler,
        args: &[Vec<u8>],
        ops: &mut Vec<Vec<Vec<u8>>>,
    ) -> Value {
        let reply = handler(db, args);
        if self.aof.is_some() {
            // Keys that expired during the command must be deleted first on replay.
            self.collect_expired(db, ops);
            if aof::should_log(spec.name, spec.write, &reply) {
                ops.push(aof::rewrite_for_aof(db, args));
            }
        }
        reply
    }

    /// Appends `ops` to the file, wrapped in MULTI and EXEC when `atomic`.
    fn log(&self, ops: &[Vec<Vec<u8>>], atomic: bool) {
        let Some(aof) = &self.aof else { return };
        if ops.is_empty() {
            return;
        }
        let result = if atomic && ops.len() > 1 {
            let mut all = Vec::with_capacity(ops.len() + 2);
            all.push(vec![b"MULTI".to_vec()]);
            all.extend_from_slice(ops);
            all.push(vec![b"EXEC".to_vec()]);
            aof.append(&all)
        } else {
            aof.append(ops)
        };
        if let Err(e) = result {
            eprintln!("aof: write failed: {e}");
        }
    }

    /// Locks the database. A panic in another connection must not take the
    /// whole server down, so poisoning is ignored.
    pub fn db(&self) -> MutexGuard<'_, Db> {
        self.db.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn pubsub(&self) -> MutexGuard<'_, PubSub> {
        self.pubsub.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What running one request produced.
#[derive(Debug, Default)]
pub struct Outcome {
    pub replies: Vec<Value>,
    /// Close the connection after writing the replies.
    pub close: bool,
}

impl Outcome {
    fn one(value: Value) -> Outcome {
        Outcome {
            replies: vec![value],
            close: false,
        }
    }
}

/// Commands queued between MULTI and EXEC.
#[derive(Default)]
struct Transaction {
    queue: Vec<Vec<Vec<u8>>>,
    /// Set when a command was rejected while queueing; EXEC then refuses to run.
    dirty: bool,
}

pub struct Session {
    shared: Arc<Shared>,
    id: u64,
    push_tx: UnboundedSender<Value>,
    push_rx: Option<UnboundedReceiver<Value>>,
    /// Channels this client is subscribed to.
    channels: BTreeSet<Vec<u8>>,
    /// Present between MULTI and EXEC or DISCARD.
    transaction: Option<Transaction>,
}

impl Session {
    pub fn new(shared: Arc<Shared>) -> Session {
        let id = shared.next_client_id.fetch_add(1, Ordering::Relaxed);
        let (push_tx, push_rx) = unbounded_channel();
        shared.stats.client_connected();
        Session {
            shared,
            id,
            push_tx,
            push_rx: Some(push_rx),
            channels: BTreeSet::new(),
            transaction: None,
        }
    }

    /// Hands the receiving end of the push channel to the connection task, which
    /// writes pushed pub/sub messages to the socket.
    pub fn take_push_rx(&mut self) -> UnboundedReceiver<Value> {
        self.push_rx.take().expect("push receiver already taken")
    }

    /// Messages pushed to this client and not yet collected. For tests and tools
    /// that drive a session directly instead of through a socket.
    pub fn drain_pushes(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        if let Some(rx) = self.push_rx.as_mut() {
            while let Ok(v) = rx.try_recv() {
                out.push(v);
            }
        }
        out
    }

    /// True between MULTI and EXEC or DISCARD.
    pub fn in_transaction(&self) -> bool {
        self.transaction.is_some()
    }

    /// True while the client has at least one channel subscription.
    pub fn is_subscribed(&self) -> bool {
        !self.channels.is_empty()
    }

    /// Runs one request. An empty request yields no replies.
    pub fn execute(&mut self, args: &[Vec<u8>]) -> Outcome {
        let Some(name) = args.first() else {
            return Outcome::default();
        };
        let Some(spec) = commands::lookup(name) else {
            return self.reject(commands::unknown_command(args));
        };
        if !commands::arity_ok(spec.arity, args.len()) {
            return self.reject(commands::wrong_arity(spec.name));
        }
        self.shared.stats.command_processed();
        if self.is_subscribed() {
            match spec.name {
                "subscribe" | "unsubscribe" | "quit" => {}
                "ping" => return Outcome::one(subscribed_ping(args)),
                other => {
                    return Outcome::one(Value::error(format!(
                        "ERR Can't execute '{other}': only (P|S)SUBSCRIBE / (P|S)UNSUBSCRIBE / PING / QUIT / RESET are allowed in this context"
                    )))
                }
            }
        }
        if let Some(tx) = self.transaction.as_mut() {
            let control = matches!(
                spec.exec,
                Exec::Session(SessionCmd::Multi | SessionCmd::Exec | SessionCmd::Discard)
            );
            if !control {
                if matches!(
                    spec.exec,
                    Exec::Session(SessionCmd::Subscribe | SessionCmd::Unsubscribe)
                ) {
                    tx.dirty = true;
                    return Outcome::one(Value::error(format!(
                        "ERR Command not allowed inside a transaction: '{}'",
                        spec.name
                    )));
                }
                tx.queue.push(args.to_vec());
                return Outcome::one(Value::Simple("QUEUED".to_string()));
            }
        }
        match spec.exec {
            Exec::Db(handler) => {
                let shared = self.shared.clone();
                let mut db = shared.db();
                let mut ops = Vec::new();
                let value = shared.run_db(&mut db, spec, handler, args, &mut ops);
                // Logged while the lock is held, so file order matches execution order.
                shared.log(&ops, false);
                Outcome {
                    replies: vec![value],
                    close: spec.name == "quit",
                }
            }
            Exec::Session(cmd) => self.run_session_cmd(cmd, args),
        }
    }

    /// An error found while queueing poisons the open transaction.
    fn reject(&mut self, error: Value) -> Outcome {
        if let Some(tx) = self.transaction.as_mut() {
            tx.dirty = true;
        }
        Outcome::one(error)
    }

    /// EXEC: runs every queued command in one uninterrupted step.
    ///
    /// The database lock is held from the first command to the last, so no
    /// other client can observe or change anything half way through. There is
    /// no rollback: a command that fails reports its error in its own slot and
    /// the rest still run, exactly like Redis.
    fn run_exec(&mut self) -> Outcome {
        let Some(tx) = self.transaction.take() else {
            return Outcome::one(Value::error("ERR EXEC without MULTI"));
        };
        if tx.dirty {
            return Outcome::one(Value::error(
                "EXECABORT Transaction discarded because of previous errors.",
            ));
        }
        let shared = self.shared.clone();
        let mut db = shared.db();
        let mut ops = Vec::new();
        let replies = tx
            .queue
            .iter()
            .map(|args| match commands::lookup(&args[0]) {
                Some(spec) => match spec.exec {
                    Exec::Db(handler) => shared.run_db(&mut db, spec, handler, args, &mut ops),
                    Exec::Session(SessionCmd::Publish) => {
                        let n = shared.pubsub().publish(&args[1], &args[2]);
                        Value::Integer(n as i64)
                    }
                    Exec::Session(SessionCmd::Info) => {
                        let section = args.get(1).map(|a| String::from_utf8_lossy(a).into_owned());
                        Value::Bulk(shared.info_locked(&db, section.as_deref()).into_bytes())
                    }
                    Exec::Session(_) => Value::error("ERR command cannot run inside a transaction"),
                },
                None => Value::error("ERR command cannot run inside a transaction"),
            })
            .collect();
        shared.log(&ops, true);
        Outcome::one(Value::Array(replies))
    }

    fn run_session_cmd(&mut self, cmd: SessionCmd, args: &[Vec<u8>]) -> Outcome {
        match cmd {
            SessionCmd::Subscribe => {
                let mut replies = Vec::with_capacity(args.len() - 1);
                for channel in &args[1..] {
                    if self.channels.insert(channel.clone()) {
                        self.shared
                            .pubsub()
                            .subscribe(channel, self.id, self.push_tx.clone());
                    }
                    replies.push(pubsub::ack("subscribe", Some(channel), self.channels.len()));
                }
                Outcome {
                    replies,
                    close: false,
                }
            }
            SessionCmd::Unsubscribe => {
                let targets: Vec<Vec<u8>> = if args.len() > 1 {
                    args[1..].to_vec()
                } else {
                    self.channels.iter().cloned().collect()
                };
                if targets.is_empty() {
                    return Outcome::one(pubsub::ack("unsubscribe", None, 0));
                }
                let mut replies = Vec::with_capacity(targets.len());
                for channel in &targets {
                    if self.channels.remove(channel) {
                        self.shared.pubsub().unsubscribe(channel, self.id);
                    }
                    replies.push(pubsub::ack(
                        "unsubscribe",
                        Some(channel),
                        self.channels.len(),
                    ));
                }
                Outcome {
                    replies,
                    close: false,
                }
            }
            SessionCmd::Publish => {
                let delivered = self.shared.pubsub().publish(&args[1], &args[2]);
                Outcome::one(Value::Integer(delivered as i64))
            }
            SessionCmd::Info => {
                let section = args.get(1).map(|a| String::from_utf8_lossy(a).into_owned());
                Outcome::one(Value::Bulk(
                    self.shared.info(section.as_deref()).into_bytes(),
                ))
            }
            SessionCmd::Multi => {
                if self.transaction.is_some() {
                    return Outcome::one(Value::error("ERR MULTI calls can not be nested"));
                }
                self.transaction = Some(Transaction::default());
                Outcome::one(Value::ok())
            }
            SessionCmd::Exec => self.run_exec(),
            SessionCmd::Discard => match self.transaction.take() {
                Some(_) => Outcome::one(Value::ok()),
                None => Outcome::one(Value::error("ERR DISCARD without MULTI")),
            },
        }
    }

    /// Direct access to the database, for tests that need to plant values.
    pub fn shared_db(&self) -> MutexGuard<'_, Db> {
        self.shared.db()
    }

    /// Convenience for tests and tools: runs a command given as text and
    /// returns its first reply.
    pub fn exec_strs(&mut self, parts: &[&str]) -> Value {
        self.exec_all(parts)
            .into_iter()
            .next()
            .unwrap_or(Value::Null)
    }

    /// Like [`Session::exec_strs`] but returns every reply.
    pub fn exec_all(&mut self, parts: &[&str]) -> Vec<Value> {
        let args: Vec<Vec<u8>> = parts.iter().map(|p| p.as_bytes().to_vec()).collect();
        self.execute(&args).replies
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.stats.client_disconnected();
        if !self.channels.is_empty() {
            let mut ps = self.shared.pubsub();
            for channel in &self.channels {
                ps.unsubscribe(channel, self.id);
            }
        }
    }
}

/// PING inside subscriber mode replies with a `pong` push-style array.
fn subscribed_ping(args: &[Vec<u8>]) -> Value {
    let payload = args.get(1).cloned().unwrap_or_default();
    Value::Array(vec![Value::bulk("pong"), Value::Bulk(payload)])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::commands::tests::session;
    use crate::db::Db;
    use crate::resp::Value;
    use crate::session::{Session, Shared};

    fn push(channel: &str, payload: &str) -> Value {
        crate::pubsub::message_push(channel.as_bytes(), payload.as_bytes())
    }

    fn ack(kind: &str, channel: &str, count: i64) -> Value {
        Value::Array(vec![
            Value::bulk(kind),
            Value::bulk(channel),
            Value::Integer(count),
        ])
    }

    /// Two more sessions sharing the first one's server state.
    fn peers(first: &Session) -> (Session, Session) {
        (
            Session::new(first.shared.clone()),
            Session::new(first.shared.clone()),
        )
    }

    #[test]
    fn subscribe_acknowledges_each_channel() {
        let mut s = session();
        assert_eq!(
            s.exec_all(&["SUBSCRIBE", "a", "b", "c"]),
            vec![
                ack("subscribe", "a", 1),
                ack("subscribe", "b", 2),
                ack("subscribe", "c", 3)
            ]
        );
        // Subscribing again does not change the count.
        assert_eq!(
            s.exec_all(&["SUBSCRIBE", "a"]),
            vec![ack("subscribe", "a", 3)]
        );
        assert!(s.is_subscribed());
    }

    #[test]
    fn publish_counts_receivers() {
        let mut publisher = session();
        let (mut a, mut b) = peers(&publisher);
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "news", "nobody home"]),
            Value::Integer(0)
        );
        a.exec_strs(&["SUBSCRIBE", "news"]);
        b.exec_strs(&["SUBSCRIBE", "news", "sports"]);
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "news", "hello"]),
            Value::Integer(2)
        );
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "sports", "goal"]),
            Value::Integer(1)
        );
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "weather", "rain"]),
            Value::Integer(0)
        );
    }

    #[test]
    fn every_subscriber_receives_every_message_in_order() {
        let mut publisher = session();
        let (mut a, mut b) = peers(&publisher);
        a.exec_strs(&["SUBSCRIBE", "news"]);
        b.exec_strs(&["SUBSCRIBE", "news"]);
        for m in ["one", "two", "three"] {
            publisher.exec_strs(&["PUBLISH", "news", m]);
        }
        let want = vec![
            push("news", "one"),
            push("news", "two"),
            push("news", "three"),
        ];
        assert_eq!(a.drain_pushes(), want);
        assert_eq!(b.drain_pushes(), want);
        assert!(a.drain_pushes().is_empty());
    }

    #[test]
    fn subscribers_only_get_their_channels() {
        let mut publisher = session();
        let (mut a, mut b) = peers(&publisher);
        a.exec_strs(&["SUBSCRIBE", "x"]);
        b.exec_strs(&["SUBSCRIBE", "y"]);
        publisher.exec_strs(&["PUBLISH", "x", "for a"]);
        assert_eq!(a.drain_pushes(), vec![push("x", "for a")]);
        assert!(b.drain_pushes().is_empty());
    }

    #[test]
    fn unsubscribe_one_all_and_none() {
        let mut s = session();
        s.exec_all(&["SUBSCRIBE", "a", "b", "c"]);
        assert_eq!(
            s.exec_all(&["UNSUBSCRIBE", "b"]),
            vec![ack("unsubscribe", "b", 2)]
        );
        assert_eq!(
            s.exec_all(&["UNSUBSCRIBE"]),
            vec![ack("unsubscribe", "a", 1), ack("unsubscribe", "c", 0)]
        );
        assert!(!s.is_subscribed());
        assert_eq!(
            s.exec_all(&["UNSUBSCRIBE"]),
            vec![Value::Array(vec![
                Value::bulk("unsubscribe"),
                Value::Null,
                Value::Integer(0)
            ])]
        );
        // Unsubscribing from something never subscribed still acknowledges.
        assert_eq!(
            s.exec_all(&["UNSUBSCRIBE", "zzz"]),
            vec![ack("unsubscribe", "zzz", 0)]
        );
    }

    #[test]
    fn unsubscribed_clients_stop_receiving() {
        let mut publisher = session();
        let (mut a, _) = peers(&publisher);
        a.exec_strs(&["SUBSCRIBE", "c"]);
        a.exec_strs(&["UNSUBSCRIBE", "c"]);
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "c", "x"]),
            Value::Integer(0)
        );
        assert!(a.drain_pushes().is_empty());
    }

    #[test]
    fn subscriber_mode_rejects_other_commands() {
        let mut s = session();
        s.exec_strs(&["SUBSCRIBE", "c"]);
        for cmd in [
            vec!["GET", "k"],
            vec!["SET", "k", "v"],
            vec!["PUBLISH", "c", "x"],
            vec!["LPUSH", "l", "x"],
            vec!["KEYS", "*"],
        ] {
            let reply = s.exec_strs(&cmd);
            let name = cmd[0].to_lowercase();
            assert_eq!(
                reply,
                Value::error(format!(
                    "ERR Can't execute '{name}': only (P|S)SUBSCRIBE / (P|S)UNSUBSCRIBE / PING / QUIT / RESET are allowed in this context"
                )),
                "{cmd:?}"
            );
        }
    }

    #[test]
    fn subscriber_mode_allows_ping_subscribe_unsubscribe_quit() {
        let mut s = session();
        s.exec_strs(&["SUBSCRIBE", "c"]);
        assert_eq!(
            s.exec_strs(&["PING"]),
            Value::Array(vec![Value::bulk("pong"), Value::bulk("")])
        );
        assert_eq!(
            s.exec_strs(&["PING", "hi"]),
            Value::Array(vec![Value::bulk("pong"), Value::bulk("hi")])
        );
        assert_eq!(
            s.exec_all(&["SUBSCRIBE", "d"]),
            vec![ack("subscribe", "d", 2)]
        );
        assert_eq!(
            s.exec_all(&["UNSUBSCRIBE", "d"]),
            vec![ack("unsubscribe", "d", 1)]
        );
        let quit = s.execute(&[b"QUIT".to_vec()]);
        assert!(quit.close);
    }

    #[test]
    fn normal_commands_work_again_after_unsubscribing() {
        let mut s = session();
        s.exec_strs(&["SUBSCRIBE", "c"]);
        assert!(s.exec_strs(&["SET", "k", "v"]).is_error());
        s.exec_strs(&["UNSUBSCRIBE"]);
        assert_eq!(s.exec_strs(&["SET", "k", "v"]), Value::ok());
        assert_eq!(s.exec_strs(&["PING"]), Value::Simple("PONG".into()));
    }

    #[test]
    fn unknown_commands_and_arity_errors_still_report_normally() {
        let mut s = session();
        s.exec_strs(&["SUBSCRIBE", "c"]);
        assert!(matches!(s.exec_strs(&["NOPE"]), Value::Error(m) if m.contains("unknown command")));
        assert_eq!(
            s.exec_strs(&["SUBSCRIBE"]),
            Value::error("ERR wrong number of arguments for 'subscribe' command")
        );
        assert_eq!(
            session().exec_strs(&["PUBLISH", "only-channel"]),
            Value::error("ERR wrong number of arguments for 'publish' command")
        );
    }

    #[test]
    fn dropping_a_session_unsubscribes_it() {
        let mut publisher = session();
        let (mut a, _) = peers(&publisher);
        a.exec_strs(&["SUBSCRIBE", "c", "d"]);
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "c", "x"]),
            Value::Integer(1)
        );
        drop(a);
        assert_eq!(
            publisher.exec_strs(&["PUBLISH", "c", "x"]),
            Value::Integer(0)
        );
        assert_eq!(publisher.shared.pubsub().channel_count(), 0);
    }

    #[test]
    fn payloads_are_binary_safe() {
        let mut publisher = session();
        let (mut a, _) = peers(&publisher);
        a.exec_strs(&["SUBSCRIBE", "bin"]);
        publisher.execute(&[b"PUBLISH".to_vec(), b"bin".to_vec(), vec![0, 13, 10, 255]]);
        assert_eq!(
            a.drain_pushes(),
            vec![Value::Array(vec![
                Value::bulk("message"),
                Value::bulk("bin"),
                Value::Bulk(vec![0, 13, 10, 255])
            ])]
        );
    }

    fn queued() -> Value {
        Value::Simple("QUEUED".into())
    }

    fn int(n: i64) -> Value {
        Value::Integer(n)
    }

    #[test]
    fn commands_are_queued_until_exec() {
        let mut s = session();
        let mut other = Session::new(s.shared.clone());
        assert_eq!(s.exec_strs(&["MULTI"]), Value::ok());
        assert!(s.in_transaction());
        assert_eq!(s.exec_strs(&["SET", "a", "1"]), queued());
        assert_eq!(s.exec_strs(&["INCR", "a"]), queued());
        assert_eq!(s.exec_strs(&["GET", "a"]), queued());
        // Nothing has run yet, as another client can confirm.
        assert_eq!(other.exec_strs(&["GET", "a"]), Value::Null);
        assert_eq!(
            s.exec_strs(&["EXEC"]),
            Value::Array(vec![Value::ok(), int(2), Value::bulk("2")])
        );
        assert!(!s.in_transaction());
        assert_eq!(other.exec_strs(&["GET", "a"]), Value::bulk("2"));
    }

    #[test]
    fn exec_of_empty_transaction_is_an_empty_array() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        assert_eq!(s.exec_strs(&["EXEC"]), Value::Array(vec![]));
    }

    #[test]
    fn discard_drops_the_queue() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        s.exec_strs(&["SET", "a", "1"]);
        s.exec_strs(&["SET", "b", "2"]);
        assert_eq!(s.exec_strs(&["DISCARD"]), Value::ok());
        assert!(!s.in_transaction());
        assert_eq!(s.exec_strs(&["EXISTS", "a", "b"]), int(0));
        assert_eq!(
            s.exec_strs(&["EXEC"]),
            Value::error("ERR EXEC without MULTI")
        );
        // A fresh transaction starts with an empty queue.
        s.exec_strs(&["MULTI"]);
        assert_eq!(s.exec_strs(&["EXEC"]), Value::Array(vec![]));
    }

    #[test]
    fn exec_and_discard_without_multi() {
        let mut s = session();
        assert_eq!(
            s.exec_strs(&["EXEC"]),
            Value::error("ERR EXEC without MULTI")
        );
        assert_eq!(
            s.exec_strs(&["DISCARD"]),
            Value::error("ERR DISCARD without MULTI")
        );
    }

    #[test]
    fn multi_cannot_be_nested_but_the_transaction_survives() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        s.exec_strs(&["SET", "a", "1"]);
        assert_eq!(
            s.exec_strs(&["MULTI"]),
            Value::error("ERR MULTI calls can not be nested")
        );
        assert_eq!(s.exec_strs(&["EXEC"]), Value::Array(vec![Value::ok()]));
    }

    #[test]
    fn errors_inside_exec_are_reported_per_command() {
        let mut s = session();
        s.exec_strs(&["SET", "text", "abc"]);
        s.exec_strs(&["RPUSH", "list", "x"]);
        s.exec_strs(&["MULTI"]);
        for cmd in [
            vec!["SET", "a", "1"],
            vec!["INCR", "text"],
            vec!["GET", "list"],
            vec!["INCR", "a"],
            vec!["LPUSH", "text", "y"],
        ] {
            assert_eq!(s.exec_strs(&cmd), queued());
        }
        let Value::Array(replies) = s.exec_strs(&["EXEC"]) else {
            panic!("EXEC must return an array");
        };
        assert_eq!(replies.len(), 5);
        assert_eq!(replies[0], Value::ok());
        assert_eq!(
            replies[1],
            Value::error("ERR value is not an integer or out of range")
        );
        assert_eq!(replies[2], crate::db::wrongtype());
        assert_eq!(replies[3], int(2));
        assert_eq!(replies[4], crate::db::wrongtype());
        // There is no rollback: the commands that worked took effect.
        assert_eq!(s.exec_strs(&["GET", "a"]), Value::bulk("2"));
    }

    #[test]
    fn unknown_command_while_queueing_aborts_exec() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        assert_eq!(s.exec_strs(&["SET", "a", "1"]), queued());
        assert!(
            matches!(s.exec_strs(&["BOGUS"]), Value::Error(m) if m.contains("unknown command"))
        );
        assert_eq!(s.exec_strs(&["SET", "b", "2"]), queued());
        assert_eq!(
            s.exec_strs(&["EXEC"]),
            Value::error("EXECABORT Transaction discarded because of previous errors.")
        );
        assert!(!s.in_transaction());
        assert_eq!(s.exec_strs(&["EXISTS", "a", "b"]), int(0));
    }

    #[test]
    fn wrong_arity_while_queueing_aborts_exec() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        assert_eq!(
            s.exec_strs(&["GET"]),
            Value::error("ERR wrong number of arguments for 'get' command")
        );
        assert_eq!(
            s.exec_strs(&["EXEC"]),
            Value::error("EXECABORT Transaction discarded because of previous errors.")
        );
    }

    #[test]
    fn discard_clears_a_poisoned_transaction() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        s.exec_strs(&["BOGUS"]);
        assert_eq!(s.exec_strs(&["DISCARD"]), Value::ok());
        s.exec_strs(&["MULTI"]);
        s.exec_strs(&["SET", "ok", "1"]);
        assert_eq!(s.exec_strs(&["EXEC"]), Value::Array(vec![Value::ok()]));
    }

    #[test]
    fn transactions_are_per_session() {
        let mut a = session();
        let mut b = Session::new(a.shared.clone());
        a.exec_strs(&["MULTI"]);
        assert_eq!(b.exec_strs(&["SET", "k", "v"]), Value::ok());
        assert!(!b.in_transaction());
        assert_eq!(a.exec_strs(&["SET", "k", "queued"]), queued());
        assert_eq!(b.exec_strs(&["GET", "k"]), Value::bulk("v"));
    }

    #[test]
    fn publish_works_inside_a_transaction_but_subscribe_does_not() {
        let mut publisher = session();
        let mut sub = Session::new(publisher.shared.clone());
        sub.exec_strs(&["SUBSCRIBE", "ch"]);
        publisher.exec_strs(&["MULTI"]);
        assert_eq!(publisher.exec_strs(&["PUBLISH", "ch", "in tx"]), queued());
        assert!(publisher.exec_strs(&["SUBSCRIBE", "x"]).is_error());
        assert!(publisher.exec_strs(&["UNSUBSCRIBE", "x"]).is_error());
        assert_eq!(
            publisher.exec_strs(&["EXEC"]),
            Value::error("EXECABORT Transaction discarded because of previous errors.")
        );
        publisher.exec_strs(&["MULTI"]);
        publisher.exec_strs(&["PUBLISH", "ch", "in tx"]);
        assert_eq!(publisher.exec_strs(&["EXEC"]), Value::Array(vec![int(1)]));
        assert_eq!(sub.drain_pushes(), vec![push("ch", "in tx")]);
    }

    #[test]
    fn multi_exec_discard_arity() {
        let mut s = session();
        for name in ["MULTI", "EXEC", "DISCARD"] {
            assert_eq!(
                s.exec_strs(&[name, "extra"]),
                Value::error(format!(
                    "ERR wrong number of arguments for '{}' command",
                    name.to_lowercase()
                ))
            );
        }
    }

    #[test]
    fn exec_is_atomic_against_concurrent_readers() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut writer = session();
        let done = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..3 {
            let mut reader = Session::new(writer.shared.clone());
            let done = done.clone();
            readers.push(std::thread::spawn(move || {
                let mut checked = 0u32;
                while !done.load(Ordering::Relaxed) {
                    // MGET is one command, so it sees a consistent snapshot.
                    if let Value::Array(v) = reader.exec_strs(&["MGET", "a", "b"]) {
                        assert_eq!(v[0], v[1], "saw half of a transaction");
                        checked += 1;
                    }
                }
                checked
            }));
        }
        for i in 0..2000 {
            let n = i.to_string();
            writer.exec_strs(&["MULTI"]);
            writer.exec_strs(&["SET", "a", &n]);
            writer.exec_strs(&["SET", "b", &n]);
            writer.exec_strs(&["EXEC"]);
        }
        done.store(true, Ordering::Relaxed);
        for r in readers {
            assert!(r.join().unwrap() > 0);
        }
    }

    fn info_text(s: &mut Session, args: &[&str]) -> String {
        let mut cmd = vec!["INFO"];
        cmd.extend_from_slice(args);
        match s.exec_strs(&cmd) {
            Value::Bulk(b) => String::from_utf8(b).unwrap(),
            other => panic!("INFO must reply with a bulk string, got {other:?}"),
        }
    }

    #[test]
    fn info_reports_commands_keys_and_clients() {
        let mut s = session();
        let text = info_text(&mut s, &[]);
        assert!(text.contains("# Server"));
        assert!(text.contains("connected_clients:1\r\n"));
        assert!(text.contains("aof_enabled:0"));
        assert!(!text.contains("db0:"));

        s.exec_strs(&["SET", "a", "1"]);
        s.exec_strs(&["SET", "b", "2", "EX", "100"]);
        s.exec_strs(&["GET", "a"]);
        s.exec_strs(&["BOGUS"]);
        let mut other = Session::new(s.shared.clone());
        let text = info_text(&mut s, &[]);
        assert!(text.contains("db0:keys=2,expires=1"), "{text}");
        assert!(text.contains("connected_clients:2\r\n"), "{text}");
        // Three accepted commands plus the two INFO calls; BOGUS is not counted.
        assert!(text.contains("total_commands_processed:5\r\n"), "{text}");
        assert!(text.contains("total_connections_received:2\r\n"));
        assert!(text.contains("used_memory:"));
        drop(other.exec_strs(&["PING"]));
        drop(other);
        assert!(info_text(&mut s, &[]).contains("connected_clients:1\r\n"));
    }

    #[test]
    fn info_sections_and_arity() {
        let mut s = session();
        let clients = info_text(&mut s, &["clients"]);
        assert!(clients.starts_with("# Clients"));
        assert!(!clients.contains("# Memory"));
        assert_eq!(info_text(&mut s, &["nosuchsection"]), "");
        assert!(info_text(&mut s, &["all"]).contains("# Keyspace"));
    }

    #[test]
    fn info_counts_expired_keys_and_channels() {
        let (mut s, clock) = crate::commands::tests::session_with_clock();
        s.exec_strs(&["SET", "t", "v", "PX", "10"]);
        clock.advance(100);
        s.exec_strs(&["GET", "t"]);
        let mut sub = Session::new(s.shared.clone());
        sub.exec_strs(&["SUBSCRIBE", "news"]);
        let text = info_text(&mut s, &["stats"]);
        assert!(text.contains("expired_keys:1"), "{text}");
        assert!(text.contains("pubsub_channels:1"), "{text}");
    }

    #[test]
    fn info_works_inside_a_transaction_and_is_blocked_while_subscribed() {
        let mut s = session();
        s.exec_strs(&["MULTI"]);
        assert_eq!(
            s.exec_strs(&["INFO", "clients"]),
            Value::Simple("QUEUED".into())
        );
        let Value::Array(replies) = s.exec_strs(&["EXEC"]) else {
            panic!("EXEC must return an array");
        };
        assert!(matches!(&replies[0], Value::Bulk(b) if b.starts_with(b"# Clients")));
        s.exec_strs(&["SUBSCRIBE", "c"]);
        assert!(s.exec_strs(&["INFO"]).is_error());
    }

    #[test]
    fn info_reports_the_aof_when_enabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let clock = crate::expiry::ManualClock::new(1);
        let aof = crate::aof::Aof::open(&dir.path().join("a.aof"), crate::aof::FsyncPolicy::Always)
            .unwrap();
        let shared = Shared::with_aof(Db::new(Arc::new(clock)), Arc::new(aof));
        let mut s = Session::new(shared);
        let text = info_text(&mut s, &["persistence"]);
        assert!(text.contains("aof_enabled:1"));
        assert!(text.contains("aof_fsync:always"));
    }

    #[test]
    fn empty_request_has_no_reply() {
        assert!(session().execute(&[]).replies.is_empty());
    }
}
