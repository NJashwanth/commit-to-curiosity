//! TCP listener, connection tracking and graceful shutdown.

use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::aof::{self, FsyncPolicy, LoadReport};
use crate::connection;
use crate::db::Db;
use crate::expiry::{self, Clock, SystemClock};
use crate::session::Shared;

/// How long shutdown waits for connections to finish before aborting them.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
/// Redis runs its active expiry cycle 10 times a second by default.
const SWEEP_PERIOD: Duration = Duration::from_millis(100);

/// Runtime configuration, normally built from command line flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub bind: String,
    pub port: u16,
    /// Append-only file to replay at startup and append writes to. `None`
    /// keeps the data in memory only.
    pub aof_path: Option<PathBuf>,
    pub fsync: FsyncPolicy,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            bind: "127.0.0.1".to_string(),
            port: 6379,
            aof_path: None,
            fsync: FsyncPolicy::EverySec,
        }
    }
}

impl Config {
    /// Parses flags such as `--port 6380`. The program name must not be included.
    pub fn parse_args<I, S>(args: I) -> Result<Config, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut config = Config::default();
        let mut it = args.into_iter().map(Into::into);
        while let Some(flag) = it.next() {
            let mut value =
                |name: &str| it.next().ok_or_else(|| format!("missing value for {name}"));
            match flag.as_str() {
                "--port" | "-p" => {
                    let v = value("--port")?;
                    config.port = v.parse().map_err(|_| format!("invalid port: {v}"))?;
                }
                "--bind" => config.bind = value("--bind")?,
                "--aof" => config.aof_path = Some(PathBuf::from(value("--aof")?)),
                "--fsync" => config.fsync = value("--fsync")?.parse()?,
                "--help" | "-h" => return Err(usage().to_string()),
                other => return Err(format!("unknown argument: {other}\n{}", usage())),
            }
        }
        Ok(config)
    }
}

pub fn usage() -> &'static str {
    "usage: tiny-redis [--port PORT] [--bind ADDR] [--aof PATH] [--fsync always|everysec|no]"
}

/// A bound server that has not started accepting connections yet.
pub struct Server {
    listener: TcpListener,
    shared: Arc<Shared>,
    loaded: Option<LoadReport>,
}

impl Server {
    pub async fn bind(config: &Config) -> io::Result<Server> {
        Server::bind_with_clock(config, Arc::new(SystemClock)).await
    }

    /// Like [`Server::bind`] with a custom time source, for tests.
    pub async fn bind_with_clock(config: &Config, clock: Arc<dyn Clock>) -> io::Result<Server> {
        let mut db = Db::new(clock);
        // Replay before listening, so no client ever sees a half loaded dataset.
        let (shared, loaded) = match &config.aof_path {
            Some(path) => {
                let (aof, report) = aof::load_and_open(path, config.fsync, &mut db)?;
                (Shared::with_aof(db, Arc::new(aof)), Some(report))
            }
            None => (Shared::new(db), None),
        };
        let listener = TcpListener::bind((config.bind.as_str(), config.port)).await?;
        Ok(Server {
            listener,
            shared,
            loaded,
        })
    }

    /// What was replayed from the append-only file at startup, if one is in use.
    pub fn load_report(&self) -> Option<&LoadReport> {
        self.loaded.as_ref()
    }

    /// The state shared by all connections.
    pub fn shared(&self) -> Arc<Shared> {
        self.shared.clone()
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Accepts connections until `shutdown` resolves, then lets open
    /// connections finish (up to a timeout) before returning.
    pub async fn run(self, shutdown: impl Future<Output = ()>) -> io::Result<()> {
        let (stop_tx, stop_rx) = watch::channel(false);
        let mut connections = JoinSet::new();
        let sweeper = tokio::spawn(expiry::sweeper(
            self.shared.clone(),
            stop_rx.clone(),
            SWEEP_PERIOD,
        ));
        let fsync_task = self
            .shared
            .aof()
            .filter(|a| a.policy() == FsyncPolicy::EverySec)
            .map(|a| {
                tokio::spawn(aof::everysec_task(
                    a.clone(),
                    stop_rx.clone(),
                    Duration::from_secs(1),
                ))
            });
        tokio::pin!(shutdown);

        loop {
            tokio::select! {
                accepted = self.listener.accept() => {
                    let (stream, _peer) = match accepted {
                        Ok(pair) => pair,
                        Err(e) if is_transient(&e) => continue,
                        Err(e) => return Err(e),
                    };
                    let _ = stream.set_nodelay(true);
                    connections.spawn(connection::handle(stream, self.shared.clone(), stop_rx.clone()));
                }
                _ = &mut shutdown => break,
                // Reap finished connection tasks so the set does not grow forever.
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }

        let _ = stop_tx.send(true);
        let _ = sweeper.await;
        if let Some(task) = fsync_task {
            let _ = task.await;
        }
        let drain = async { while connections.join_next().await.is_some() {} };
        if tokio::time::timeout(DRAIN_TIMEOUT, drain).await.is_err() {
            connections.abort_all();
        }
        // Whatever the policy, nothing acknowledged stays only in the page cache.
        if let Some(aof) = self.shared.aof() {
            aof.sync()?;
        }
        Ok(())
    }
}

fn is_transient(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::Interrupted
            | io::ErrorKind::WouldBlock
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let c = Config::parse_args(Vec::<String>::new()).unwrap();
        assert_eq!(c, Config::default());
        assert_eq!(c.bind, "127.0.0.1");
        assert_eq!(c.port, 6379);
        assert_eq!(c.aof_path, None);
        assert_eq!(c.fsync, FsyncPolicy::EverySec);
    }

    #[test]
    fn parses_port_and_bind() {
        let c = Config::parse_args(["--port", "6380", "--bind", "0.0.0.0"]).unwrap();
        assert_eq!(c.port, 6380);
        assert_eq!(c.bind, "0.0.0.0");
        assert_eq!(Config::parse_args(["-p", "1"]).unwrap().port, 1);
    }

    #[test]
    fn parses_aof_flags() {
        let c = Config::parse_args(["--aof", "data/appendonly.aof", "--fsync", "always"]).unwrap();
        assert_eq!(c.aof_path, Some(PathBuf::from("data/appendonly.aof")));
        assert_eq!(c.fsync, FsyncPolicy::Always);
        assert!(Config::parse_args(["--fsync", "never"])
            .unwrap_err()
            .contains("invalid fsync"));
        assert!(Config::parse_args(["--aof"])
            .unwrap_err()
            .contains("missing value"));
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(Config::parse_args(["--port"])
            .unwrap_err()
            .contains("missing value"));
        assert!(Config::parse_args(["--port", "abc"])
            .unwrap_err()
            .contains("invalid port"));
        assert!(Config::parse_args(["--nope"])
            .unwrap_err()
            .contains("unknown argument"));
        assert!(Config::parse_args(["--help"])
            .unwrap_err()
            .contains("usage"));
    }

    #[test]
    fn transient_errors_are_retried() {
        assert!(is_transient(&io::Error::from(
            io::ErrorKind::ConnectionAborted
        )));
        assert!(!is_transient(&io::Error::from(
            io::ErrorKind::PermissionDenied
        )));
    }
}
