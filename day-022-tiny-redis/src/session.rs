//! Executes commands on behalf of one client.
//!
//! A `Session` owns the per-connection state and talks to the shared state in
//! [`Shared`]. Keeping it separate from the socket code means every command can
//! be tested without any networking.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::commands::{self, Exec, SessionCmd};
use crate::db::Db;
use crate::expiry::active_expire_cycle;
use crate::pubsub::{self, PubSub};
use crate::resp::Value;

/// State shared by every connection.
pub struct Shared {
    db: Mutex<Db>,
    pubsub: Mutex<PubSub>,
    next_client_id: AtomicU64,
}

impl Shared {
    pub fn new(db: Db) -> Arc<Shared> {
        Arc::new(Shared {
            db: Mutex::new(db),
            pubsub: Mutex::new(PubSub::default()),
            next_client_id: AtomicU64::new(1),
        })
    }

    /// Runs one active expiration cycle. Returns how many keys it deleted.
    pub fn sweep_expired(&self) -> usize {
        let mut db = self.db();
        active_expire_cycle(&mut db, &mut rand::thread_rng())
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

pub struct Session {
    shared: Arc<Shared>,
    id: u64,
    push_tx: UnboundedSender<Value>,
    push_rx: Option<UnboundedReceiver<Value>>,
    /// Channels this client is subscribed to.
    channels: BTreeSet<Vec<u8>>,
}

impl Session {
    pub fn new(shared: Arc<Shared>) -> Session {
        let id = shared.next_client_id.fetch_add(1, Ordering::Relaxed);
        let (push_tx, push_rx) = unbounded_channel();
        Session {
            shared,
            id,
            push_tx,
            push_rx: Some(push_rx),
            channels: BTreeSet::new(),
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
            return Outcome::one(commands::unknown_command(args));
        };
        if !commands::arity_ok(spec.arity, args.len()) {
            return Outcome::one(commands::wrong_arity(spec.name));
        }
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
        match spec.exec {
            Exec::Db(handler) => {
                let value = handler(&mut self.shared.db(), args);
                Outcome {
                    replies: vec![value],
                    close: spec.name == "quit",
                }
            }
            Exec::Session(cmd) => self.run_session_cmd(cmd, args),
        }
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
    use crate::commands::tests::session;
    use crate::resp::Value;
    use crate::session::Session;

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

    #[test]
    fn empty_request_has_no_reply() {
        assert!(session().execute(&[]).replies.is_empty());
    }
}
