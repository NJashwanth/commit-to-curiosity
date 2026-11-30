//! Persistence over real TCP: write, shut the server down, start a new one on
//! the same append-only file and read everything back.

use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use tempfile::TempDir;
use tiny_redis::aof::FsyncPolicy;
use tiny_redis::server::{Config, Server};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

struct Running {
    addr: SocketAddr,
    stop: oneshot::Sender<()>,
    task: JoinHandle<std::io::Result<()>>,
    replayed: Option<usize>,
}

async fn start(path: &Path, fsync: FsyncPolicy) -> Running {
    let config = Config {
        port: 0,
        aof_path: Some(path.to_path_buf()),
        fsync,
        ..Config::default()
    };
    let server = Server::bind(&config).await.unwrap();
    let addr = server.local_addr().unwrap();
    let replayed = server.load_report().map(|r| r.commands);
    let (stop, rx) = oneshot::channel();
    let task = tokio::spawn(server.run(async {
        let _ = rx.await;
    }));
    Running {
        addr,
        stop,
        task,
        replayed,
    }
}

async fn shut_down(s: Running) {
    s.stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(5), s.task)
        .await
        .expect("server did not stop")
        .unwrap()
        .unwrap();
}

fn resp_cmd(parts: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", parts.len()).into_bytes();
    for p in parts {
        out.extend_from_slice(format!("${}\r\n{p}\r\n", p.len()).as_bytes());
    }
    out
}

/// Sends commands and returns the raw reply bytes, reading until `len` bytes.
async fn call(c: &mut TcpStream, parts: &[&str], len: usize) -> Vec<u8> {
    c.write_all(&resp_cmd(parts)).await.unwrap();
    let mut buf = vec![0u8; len];
    tokio::time::timeout(Duration::from_secs(5), c.read_exact(&mut buf))
        .await
        .expect("timed out")
        .unwrap();
    buf
}

#[tokio::test]
async fn data_survives_a_restart() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("data/appendonly.aof");

    let first = start(&path, FsyncPolicy::EverySec).await;
    assert_eq!(first.replayed, Some(0));
    let mut c = TcpStream::connect(first.addr).await.unwrap();
    assert_eq!(
        call(&mut c, &["SET", "greeting", "hello", "EX", "600"], 5).await,
        b"+OK\r\n"
    );
    assert_eq!(
        call(&mut c, &["LPUSH", "days", "22", "21", "20"], 4).await,
        b":3\r\n"
    );
    assert_eq!(
        call(&mut c, &["HSET", "user", "name", "Ada", "lang", "Rust"], 4).await,
        b":2\r\n"
    );
    assert_eq!(
        call(&mut c, &["INCRBY", "counter", "41"], 5).await,
        b":41\r\n"
    );
    assert_eq!(call(&mut c, &["INCR", "counter"], 5).await, b":42\r\n");
    assert_eq!(call(&mut c, &["DEL", "counter"], 4).await, b":1\r\n");
    drop(c);
    shut_down(first).await;

    let second = start(&path, FsyncPolicy::EverySec).await;
    assert_eq!(second.replayed, Some(6));
    let mut c = TcpStream::connect(second.addr).await.unwrap();
    assert_eq!(
        call(&mut c, &["GET", "greeting"], 11).await,
        b"$5\r\nhello\r\n"
    );
    let ttl = call(&mut c, &["TTL", "greeting"], 6).await;
    assert!(ttl == b":600\r\n" || ttl == b":599\r\n", "{ttl:?}");
    let want = b"*3\r\n$2\r\n20\r\n$2\r\n21\r\n$2\r\n22\r\n";
    assert_eq!(
        call(&mut c, &["LRANGE", "days", "0", "-1"], want.len()).await,
        want
    );
    let want = b"*4\r\n$4\r\nname\r\n$3\r\nAda\r\n$4\r\nlang\r\n$4\r\nRust\r\n";
    assert_eq!(call(&mut c, &["HGETALL", "user"], want.len()).await, want);
    assert_eq!(call(&mut c, &["EXISTS", "counter"], 4).await, b":0\r\n");
    drop(c);
    shut_down(second).await;
}

#[tokio::test]
async fn every_fsync_policy_persists() {
    for policy in [FsyncPolicy::Always, FsyncPolicy::EverySec, FsyncPolicy::No] {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("a.aof");
        let first = start(&path, policy).await;
        let mut c = TcpStream::connect(first.addr).await.unwrap();
        assert_eq!(call(&mut c, &["SET", "k", "v"], 5).await, b"+OK\r\n");
        drop(c);
        shut_down(first).await;

        let second = start(&path, policy).await;
        let mut c = TcpStream::connect(second.addr).await.unwrap();
        assert_eq!(
            call(&mut c, &["GET", "k"], 7).await,
            b"$1\r\nv\r\n",
            "{policy:?}"
        );
        drop(c);
        shut_down(second).await;
    }
}

#[tokio::test]
async fn always_policy_has_the_write_on_disk_before_the_reply() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.aof");
    let s = start(&path, FsyncPolicy::Always).await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    call(&mut c, &["SET", "k", "v"], 5).await;
    // No shutdown yet: the file already holds the command.
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk, b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n");
    drop(c);
    shut_down(s).await;
}

#[tokio::test]
async fn a_torn_last_write_is_skipped_on_startup() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.aof");
    let first = start(&path, FsyncPolicy::Always).await;
    let mut c = TcpStream::connect(first.addr).await.unwrap();
    call(&mut c, &["SET", "a", "1"], 5).await;
    call(&mut c, &["SET", "b", "2"], 5).await;
    drop(c);
    shut_down(first).await;

    // Simulate a crash in the middle of writing a third command.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(b"*3\r\n$3\r\nSET\r\n$1\r\nc\r\n$10\r\nonly-part");
    std::fs::write(&path, bytes).unwrap();

    let second = start(&path, FsyncPolicy::Always).await;
    assert_eq!(second.replayed, Some(2));
    let mut c = TcpStream::connect(second.addr).await.unwrap();
    assert_eq!(call(&mut c, &["GET", "b"], 7).await, b"$1\r\n2\r\n");
    assert_eq!(call(&mut c, &["EXISTS", "c"], 4).await, b":0\r\n");
    // New writes land after the repaired tail and survive another restart.
    call(&mut c, &["SET", "d", "4"], 5).await;
    drop(c);
    shut_down(second).await;

    let third = start(&path, FsyncPolicy::Always).await;
    assert_eq!(third.replayed, Some(3));
    let mut c = TcpStream::connect(third.addr).await.unwrap();
    assert_eq!(call(&mut c, &["GET", "d"], 7).await, b"$1\r\n4\r\n");
    drop(c);
    shut_down(third).await;
}

#[tokio::test]
async fn transactions_replay_atomically() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.aof");
    let first = start(&path, FsyncPolicy::Always).await;
    let mut c = TcpStream::connect(first.addr).await.unwrap();
    let mut batch = Vec::new();
    for cmd in [
        &["MULTI"][..],
        &["SET", "x", "1"],
        &["INCR", "x"],
        &["RPUSH", "l", "a"],
        &["EXEC"],
    ] {
        batch.extend_from_slice(&resp_cmd(cmd));
    }
    c.write_all(&batch).await.unwrap();
    let mut sink =
        vec![0u8; b"+OK\r\n+QUEUED\r\n+QUEUED\r\n+QUEUED\r\n*3\r\n+OK\r\n:2\r\n:1\r\n".len()];
    c.read_exact(&mut sink).await.unwrap();
    drop(c);
    shut_down(first).await;

    let second = start(&path, FsyncPolicy::Always).await;
    assert_eq!(second.replayed, Some(1));
    let mut c = TcpStream::connect(second.addr).await.unwrap();
    assert_eq!(call(&mut c, &["GET", "x"], 7).await, b"$1\r\n2\r\n");
    assert_eq!(call(&mut c, &["LLEN", "l"], 4).await, b":1\r\n");
    drop(c);
    shut_down(second).await;
}

#[tokio::test]
async fn startup_fails_cleanly_on_a_damaged_file() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("bad.aof");
    std::fs::write(&path, b"this is not an append-only file\r\n").unwrap();
    let config = Config {
        port: 0,
        aof_path: Some(path),
        ..Config::default()
    };
    let err = Server::bind(&config)
        .await
        .err()
        .expect("must refuse to start");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[tokio::test]
async fn expired_keys_do_not_come_back() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.aof");
    let first = start(&path, FsyncPolicy::Always).await;
    let mut c = TcpStream::connect(first.addr).await.unwrap();
    call(&mut c, &["SET", "temp", "v", "PX", "80"], 5).await;
    call(&mut c, &["SET", "keep", "v"], 5).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    drop(c);
    shut_down(first).await;

    let second = start(&path, FsyncPolicy::Always).await;
    let mut c = TcpStream::connect(second.addr).await.unwrap();
    assert_eq!(call(&mut c, &["EXISTS", "temp"], 4).await, b":0\r\n");
    assert_eq!(call(&mut c, &["EXISTS", "keep"], 4).await, b":1\r\n");
    drop(c);
    shut_down(second).await;
}
