//! Integration tests over real TCP sockets.

use std::net::SocketAddr;
use std::time::Duration;

use tiny_redis::server::{Config, Server};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

struct Running {
    addr: SocketAddr,
    stop: oneshot::Sender<()>,
    task: JoinHandle<std::io::Result<()>>,
}

async fn start() -> Running {
    let config = Config {
        bind: "127.0.0.1".into(),
        port: 0,
    };
    let server = Server::bind(&config).await.unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, rx) = oneshot::channel();
    let task = tokio::spawn(server.run(async {
        let _ = rx.await;
    }));
    Running { addr, stop, task }
}

async fn read_exactly(stream: &mut TcpStream, n: usize) -> Vec<u8> {
    let mut buf = vec![0u8; n];
    tokio::time::timeout(Duration::from_secs(5), stream.read_exact(&mut buf))
        .await
        .expect("timed out")
        .unwrap();
    buf
}

#[tokio::test]
async fn inline_ping() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PING\r\n").await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}

#[tokio::test]
async fn resp_array_ping_and_pipelining() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let one = b"*1\r\n$4\r\nPING\r\n";
    let mut batch = Vec::new();
    for _ in 0..100 {
        batch.extend_from_slice(one);
    }
    c.write_all(&batch).await.unwrap();
    let reply = read_exactly(&mut c, 7 * 100).await;
    assert_eq!(reply, b"+PONG\r\n".repeat(100));
}

#[tokio::test]
async fn many_concurrent_clients() {
    let s = start().await;
    let mut tasks = Vec::new();
    for _ in 0..64 {
        let addr = s.addr;
        tasks.push(tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            for _ in 0..20 {
                c.write_all(b"PING\r\n").await.unwrap();
                assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
}

#[tokio::test]
async fn graceful_shutdown_closes_idle_clients() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PING\r\n").await.unwrap();
    read_exactly(&mut c, 7).await;

    s.stop.send(()).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(5), s.task)
        .await
        .expect("server did not stop");
    result.unwrap().unwrap();

    // The idle client sees EOF rather than hanging.
    let mut rest = Vec::new();
    let n = tokio::time::timeout(Duration::from_secs(5), c.read_to_end(&mut rest))
        .await
        .expect("client still open")
        .unwrap();
    assert_eq!(n, 0);
}

#[tokio::test]
async fn partial_writes_are_reassembled() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PI").await.unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    c.write_all(b"NG\r").await.unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    c.write_all(b"\n").await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}
