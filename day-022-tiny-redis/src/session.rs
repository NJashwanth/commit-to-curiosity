//! Executes commands on behalf of one client.
//!
//! A `Session` owns the per-connection state and talks to the shared state in
//! [`Shared`]. Keeping it separate from the socket code means every command can
//! be tested without any networking.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::commands;
use crate::db::Db;
use crate::expiry::active_expire_cycle;
use crate::resp::Value;

/// State shared by every connection.
pub struct Shared {
    db: Mutex<Db>,
}

impl Shared {
    pub fn new(db: Db) -> Arc<Shared> {
        Arc::new(Shared { db: Mutex::new(db) })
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
}

impl Session {
    pub fn new(shared: Arc<Shared>) -> Session {
        Session { shared }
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
        let value = {
            let mut db = self.shared.db();
            (spec.handler)(&mut db, args)
        };
        Outcome {
            replies: vec![value],
            close: spec.name == "quit",
        }
    }

    /// Direct access to the database, for tests that need to plant values.
    pub fn shared_db(&self) -> MutexGuard<'_, Db> {
        self.shared.db()
    }

    /// Convenience for tests and tools: runs a command given as text and
    /// returns its first reply.
    pub fn exec_strs(&mut self, parts: &[&str]) -> Value {
        let args: Vec<Vec<u8>> = parts.iter().map(|p| p.as_bytes().to_vec()).collect();
        self.execute(&args)
            .replies
            .into_iter()
            .next()
            .unwrap_or(Value::Null)
    }
}
