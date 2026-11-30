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

/// Reads until EOF, with a timeout, and returns everything received.
async fn read_to_close(stream: &mut TcpStream) -> Vec<u8> {
    let mut rest = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut rest))
        .await
        .expect("connection stayed open")
        .unwrap();
    rest
}

#[tokio::test]
async fn inline_ping() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PING\r\n").await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}

#[tokio::test]
async fn resp_array_commands() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"*2\r\n$4\r\nECHO\r\n$5\r\nhello\r\n")
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut c, 11).await, b"$5\r\nhello\r\n");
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
async fn pipeline_mixes_commands_and_errors_in_order() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PING\r\nNOPE x\r\nECHO a\r\nECHO\r\n")
        .await
        .unwrap();
    let expected: &[u8] = b"+PONG\r\n\
-ERR unknown command 'NOPE', with args beginning with: 'x' \r\n\
$1\r\na\r\n\
-ERR wrong number of arguments for 'echo' command\r\n";
    assert_eq!(read_exactly(&mut c, expected.len()).await, expected);
}

#[tokio::test]
async fn many_concurrent_clients() {
    let s = start().await;
    let mut tasks = Vec::new();
    for i in 0..64 {
        let addr = s.addr;
        tasks.push(tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            for j in 0..20 {
                let msg = format!("c{i}-{j}");
                let req = format!("*2\r\n$4\r\nECHO\r\n${}\r\n{msg}\r\n", msg.len());
                c.write_all(req.as_bytes()).await.unwrap();
                let want = format!("${}\r\n{msg}\r\n", msg.len());
                assert_eq!(read_exactly(&mut c, want.len()).await, want.as_bytes());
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

    assert!(read_to_close(&mut c).await.is_empty());
}

#[tokio::test]
async fn partial_writes_are_reassembled() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    for piece in [&b"*1\r\n$4\r\nPI"[..], b"NG\r", b"\n"] {
        c.write_all(piece).await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}

#[tokio::test]
async fn malformed_input_gets_an_error_then_close() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"*1\r\n$abc\r\n").await.unwrap();
    let reply = read_to_close(&mut c).await;
    assert_eq!(reply, b"-ERR Protocol error: invalid bulk length\r\n");
}

#[tokio::test]
async fn unbalanced_quotes_close_the_connection() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"ECHO \"oops\r\n").await.unwrap();
    let reply = read_to_close(&mut c).await;
    assert!(reply.starts_with(b"-ERR Protocol error: unbalanced quotes"));
}

#[tokio::test]
async fn quit_replies_ok_and_closes() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"PING\r\nQUIT\r\nPING\r\n").await.unwrap();
    // The PING after QUIT is never answered.
    assert_eq!(read_to_close(&mut c).await, b"+PONG\r\n+OK\r\n");
}

#[tokio::test]
async fn blank_lines_are_ignored() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(b"\r\n\r\nPING\r\n").await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}

#[tokio::test]
async fn large_bulk_arrives_in_many_reads() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let payload = vec![b'x'; 300_000];
    let mut req = format!("*2\r\n$4\r\nECHO\r\n${}\r\n", payload.len()).into_bytes();
    req.extend_from_slice(&payload);
    req.extend_from_slice(b"\r\n");
    c.write_all(&req).await.unwrap();
    let head = format!("${}\r\n", payload.len());
    let reply = read_exactly(&mut c, head.len() + payload.len() + 2).await;
    assert!(reply.starts_with(head.as_bytes()));
    assert!(reply[head.len()..head.len() + payload.len()]
        .iter()
        .all(|&b| b == b'x'));
}
