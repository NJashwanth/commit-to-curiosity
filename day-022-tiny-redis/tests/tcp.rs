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
        port: 0,
        ..Config::default()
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

fn resp_cmd(parts: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", parts.len()).into_bytes();
    for p in parts {
        out.extend_from_slice(format!("${}\r\n{p}\r\n", p.len()).as_bytes());
    }
    out
}

#[tokio::test]
async fn strings_over_the_wire() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["SET", "greeting", "hello"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut c, 5).await, b"+OK\r\n");
    c.write_all(&resp_cmd(&["GET", "greeting"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 11).await, b"$5\r\nhello\r\n");
    c.write_all(&resp_cmd(&["INCR", "n"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 4).await, b":1\r\n");
}

#[tokio::test]
async fn pipelined_incr_is_ordered() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let mut batch = Vec::new();
    for _ in 0..500 {
        batch.extend_from_slice(&resp_cmd(&["INCR", "counter"]));
    }
    c.write_all(&batch).await.unwrap();
    let mut expected = Vec::new();
    for i in 1..=500 {
        expected.extend_from_slice(format!(":{i}\r\n").as_bytes());
    }
    assert_eq!(read_exactly(&mut c, expected.len()).await, expected);
}

#[tokio::test]
async fn clients_share_one_keyspace() {
    let s = start().await;
    let mut writer = TcpStream::connect(s.addr).await.unwrap();
    let mut reader = TcpStream::connect(s.addr).await.unwrap();
    writer
        .write_all(&resp_cmd(&["SET", "shared", "yes"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut writer, 5).await, b"+OK\r\n");
    reader
        .write_all(&resp_cmd(&["GET", "shared"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut reader, 9).await, b"$3\r\nyes\r\n");
}

#[tokio::test]
async fn concurrent_increments_are_not_lost() {
    let s = start().await;
    let mut tasks = Vec::new();
    for _ in 0..20 {
        let addr = s.addr;
        tasks.push(tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            let mut batch = Vec::new();
            for _ in 0..50 {
                batch.extend_from_slice(&resp_cmd(&["INCR", "hits"]));
            }
            c.write_all(&batch).await.unwrap();
            // Each reply is ":<n>\r\n"; drain without parsing exactly.
            let mut seen = Vec::new();
            while seen.iter().filter(|&&b| b == b'\n').count() < 50 {
                let mut chunk = [0u8; 1024];
                let n = c.read(&mut chunk).await.unwrap();
                assert!(n > 0);
                seen.extend_from_slice(&chunk[..n]);
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["GET", "hits"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 10).await, b"$4\r\n1000\r\n");
}

#[tokio::test]
async fn keys_expire_over_the_wire() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["SET", "temp", "v", "PX", "60"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut c, 5).await, b"+OK\r\n");
    c.write_all(&resp_cmd(&["GET", "temp"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"$1\r\nv\r\n");
    tokio::time::sleep(Duration::from_millis(120)).await;
    c.write_all(&resp_cmd(&["GET", "temp"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 5).await, b"$-1\r\n");
}

#[tokio::test]
async fn background_sweep_reclaims_keys_nobody_reads() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let mut batch = Vec::new();
    for i in 0..50 {
        batch.extend_from_slice(&resp_cmd(&["SET", &format!("k{i}"), "v", "PX", "30"]));
    }
    batch.extend_from_slice(&resp_cmd(&["SET", "keeper", "v"]));
    c.write_all(&batch).await.unwrap();
    read_exactly(&mut c, 5 * 51).await;

    // DBSIZE counts stored keys without touching them, so it only drops once
    // the sweeper has deleted the expired ones.
    let mut size = String::new();
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        c.write_all(&resp_cmd(&["DBSIZE"])).await.unwrap();
        size = read_line(&mut c).await;
        if size == ":1" {
            break;
        }
    }
    assert_eq!(size, ":1");
}

async fn read_line(stream: &mut TcpStream) -> String {
    let mut line = Vec::new();
    loop {
        let b = read_exactly(stream, 1).await[0];
        if b == b'\n' {
            break;
        }
        line.push(b);
    }
    String::from_utf8(line).unwrap().trim_end().to_string()
}

#[tokio::test]
async fn lists_over_the_wire() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["LPUSH", "days", "22", "21", "20"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut c, 4).await, b":3\r\n");
    c.write_all(&resp_cmd(&["LRANGE", "days", "0", "-1"]))
        .await
        .unwrap();
    let want = b"*3\r\n$2\r\n20\r\n$2\r\n21\r\n$2\r\n22\r\n";
    assert_eq!(read_exactly(&mut c, want.len()).await, want);
    c.write_all(&resp_cmd(&["GET", "days"])).await.unwrap();
    let want = b"-WRONGTYPE Operation against a key holding the wrong kind of value\r\n";
    assert_eq!(read_exactly(&mut c, want.len()).await, want);
}

#[tokio::test]
async fn concurrent_pushes_and_pops_balance_out() {
    let s = start().await;
    let mut tasks = Vec::new();
    for t in 0..8 {
        let addr = s.addr;
        tasks.push(tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            let mut batch = Vec::new();
            for i in 0..100 {
                batch.extend_from_slice(&resp_cmd(&["RPUSH", "queue", &format!("{t}-{i}")]));
            }
            c.write_all(&batch).await.unwrap();
            let mut seen = 0;
            let mut buf = Vec::new();
            while seen < 100 {
                let mut chunk = [0u8; 2048];
                let n = c.read(&mut chunk).await.unwrap();
                assert!(n > 0);
                buf.extend_from_slice(&chunk[..n]);
                seen = buf.iter().filter(|&&b| b == b'\n').count();
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["LLEN", "queue"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 6).await, b":800\r\n");
}

#[tokio::test]
async fn hashes_over_the_wire() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&[
        "HSET", "user:1", "name", "Ada", "lang", "Rust",
    ]))
    .await
    .unwrap();
    assert_eq!(read_exactly(&mut c, 4).await, b":2\r\n");
    c.write_all(&resp_cmd(&["HGETALL", "user:1"]))
        .await
        .unwrap();
    let want = b"*4\r\n$4\r\nname\r\n$3\r\nAda\r\n$4\r\nlang\r\n$4\r\nRust\r\n";
    assert_eq!(read_exactly(&mut c, want.len()).await, want);
    c.write_all(&resp_cmd(&["HINCRBY", "user:1", "visits", "3"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut c, 4).await, b":3\r\n");
}

/// Reads one complete RESP value from the stream and returns its raw bytes.
async fn read_reply(stream: &mut TcpStream) -> Vec<u8> {
    let mut raw = Vec::new();
    let mut pending = 1;
    while pending > 0 {
        let line = read_line(stream).await;
        raw.extend_from_slice(line.as_bytes());
        raw.extend_from_slice(b"\r\n");
        pending -= 1;
        match line.as_bytes()[0] {
            b'*' => pending += line[1..].parse::<i64>().unwrap().max(0) as usize,
            b'$' => {
                let n: i64 = line[1..].parse().unwrap();
                if n >= 0 {
                    let body = read_exactly(stream, n as usize + 2).await;
                    raw.extend_from_slice(&body);
                }
            }
            _ => {}
        }
    }
    raw
}

#[tokio::test]
async fn pubsub_fan_out_over_tcp() {
    let s = start().await;
    let mut subs = Vec::new();
    for _ in 0..3 {
        let mut c = TcpStream::connect(s.addr).await.unwrap();
        c.write_all(&resp_cmd(&["SUBSCRIBE", "news"]))
            .await
            .unwrap();
        let ack = read_reply(&mut c).await;
        assert_eq!(ack, b"*3\r\n$9\r\nsubscribe\r\n$4\r\nnews\r\n:1\r\n");
        subs.push(c);
    }
    let mut publisher = TcpStream::connect(s.addr).await.unwrap();
    publisher
        .write_all(&resp_cmd(&["PUBLISH", "news", "hello"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut publisher, 4).await, b":3\r\n");
    for c in &mut subs {
        let msg = read_reply(c).await;
        assert_eq!(msg, b"*3\r\n$7\r\nmessage\r\n$4\r\nnews\r\n$5\r\nhello\r\n");
    }
}

#[tokio::test]
async fn subscriber_mode_over_tcp() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    c.write_all(&resp_cmd(&["SUBSCRIBE", "ch"])).await.unwrap();
    read_reply(&mut c).await;
    c.write_all(&resp_cmd(&["GET", "k"])).await.unwrap();
    let err = read_reply(&mut c).await;
    assert!(err.starts_with(b"-ERR Can't execute 'get'"));
    c.write_all(&resp_cmd(&["PING"])).await.unwrap();
    assert_eq!(read_reply(&mut c).await, b"*2\r\n$4\r\npong\r\n$0\r\n\r\n");
    c.write_all(&resp_cmd(&["UNSUBSCRIBE"])).await.unwrap();
    assert_eq!(
        read_reply(&mut c).await,
        b"*3\r\n$11\r\nunsubscribe\r\n$2\r\nch\r\n:0\r\n"
    );
    c.write_all(&resp_cmd(&["PING"])).await.unwrap();
    assert_eq!(read_exactly(&mut c, 7).await, b"+PONG\r\n");
}

#[tokio::test]
async fn disconnected_subscribers_are_forgotten() {
    let s = start().await;
    let mut sub = TcpStream::connect(s.addr).await.unwrap();
    sub.write_all(&resp_cmd(&["SUBSCRIBE", "ch"]))
        .await
        .unwrap();
    read_reply(&mut sub).await;
    let mut publisher = TcpStream::connect(s.addr).await.unwrap();
    publisher
        .write_all(&resp_cmd(&["PUBLISH", "ch", "x"]))
        .await
        .unwrap();
    assert_eq!(read_exactly(&mut publisher, 4).await, b":1\r\n");
    read_reply(&mut sub).await;
    drop(sub);
    let mut last = String::new();
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(20)).await;
        publisher
            .write_all(&resp_cmd(&["PUBLISH", "ch", "x"]))
            .await
            .unwrap();
        last = read_line(&mut publisher).await;
        if last == ":0" {
            break;
        }
    }
    assert_eq!(last, ":0");
}

#[tokio::test]
async fn messages_published_while_pipelining_are_not_lost() {
    let s = start().await;
    let mut sub = TcpStream::connect(s.addr).await.unwrap();
    sub.write_all(&resp_cmd(&["SUBSCRIBE", "stream"]))
        .await
        .unwrap();
    read_reply(&mut sub).await;
    let mut publisher = TcpStream::connect(s.addr).await.unwrap();
    let mut batch = Vec::new();
    for i in 0..200 {
        batch.extend_from_slice(&resp_cmd(&["PUBLISH", "stream", &format!("m{i}")]));
    }
    publisher.write_all(&batch).await.unwrap();
    for i in 0..200 {
        let msg = read_reply(&mut sub).await;
        let want = format!(
            "*3\r\n$7\r\nmessage\r\n$6\r\nstream\r\n${}\r\nm{i}\r\n",
            format!("m{i}").len()
        );
        assert_eq!(msg, want.as_bytes());
    }
}

#[tokio::test]
async fn multi_exec_over_tcp() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let mut batch = Vec::new();
    for cmd in [
        &["MULTI"][..],
        &["SET", "a", "1"],
        &["INCR", "a"],
        &["INCR", "text-is-not-a-number"],
        &["GET", "a"],
        &["EXEC"],
    ] {
        batch.extend_from_slice(&resp_cmd(cmd));
    }
    c.write_all(&batch).await.unwrap();
    let want: &[u8] = b"+OK\r\n+QUEUED\r\n+QUEUED\r\n+QUEUED\r\n+QUEUED\r\n\
*4\r\n+OK\r\n:2\r\n:1\r\n$1\r\n2\r\n";
    assert_eq!(read_exactly(&mut c, want.len()).await, want);
}

#[tokio::test]
async fn discard_over_tcp() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let mut batch = Vec::new();
    for cmd in [
        &["MULTI"][..],
        &["SET", "a", "1"],
        &["DISCARD"],
        &["GET", "a"],
    ] {
        batch.extend_from_slice(&resp_cmd(cmd));
    }
    c.write_all(&batch).await.unwrap();
    let want: &[u8] = b"+OK\r\n+QUEUED\r\n+OK\r\n$-1\r\n";
    assert_eq!(read_exactly(&mut c, want.len()).await, want);
}

#[tokio::test]
async fn concurrent_transactions_keep_an_invariant() {
    // Each transaction moves one unit from "from" to "to", so the sum is
    // constant. A reader doing MGET must never see it differ from 1000.
    let s = start().await;
    let mut setup = TcpStream::connect(s.addr).await.unwrap();
    setup
        .write_all(&resp_cmd(&["MSET", "from", "1000", "to", "0"]))
        .await
        .unwrap();
    read_exactly(&mut setup, 5).await;

    let mut movers = Vec::new();
    for _ in 0..4 {
        let addr = s.addr;
        movers.push(tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            for _ in 0..100 {
                let mut batch = Vec::new();
                for cmd in [
                    &["MULTI"][..],
                    &["DECR", "from"],
                    &["INCR", "to"],
                    &["EXEC"],
                ] {
                    batch.extend_from_slice(&resp_cmd(cmd));
                }
                c.write_all(&batch).await.unwrap();
                let want_len = b"+OK\r\n+QUEUED\r\n+QUEUED\r\n".len();
                read_exactly(&mut c, want_len).await;
                let reply = read_reply(&mut c).await;
                assert!(reply.starts_with(b"*2\r\n"));
            }
        }));
    }
    let watcher_addr = s.addr;
    let watcher = tokio::spawn(async move {
        let mut c = TcpStream::connect(watcher_addr).await.unwrap();
        for _ in 0..200 {
            c.write_all(&resp_cmd(&["MGET", "from", "to"]))
                .await
                .unwrap();
            let raw = String::from_utf8(read_reply(&mut c).await).unwrap();
            let nums: Vec<i64> = raw
                .lines()
                .filter(|l| !l.starts_with(['*', '$']))
                .map(|l| l.parse().unwrap())
                .collect();
            assert_eq!(nums.iter().sum::<i64>(), 1000, "saw {raw:?}");
        }
    });
    for m in movers {
        m.await.unwrap();
    }
    watcher.await.unwrap();
    setup.write_all(&resp_cmd(&["GET", "to"])).await.unwrap();
    assert_eq!(read_reply(&mut setup).await, b"$3\r\n400\r\n");
}

#[tokio::test]
async fn info_over_the_wire() {
    let s = start().await;
    let mut c = TcpStream::connect(s.addr).await.unwrap();
    let mut other = TcpStream::connect(s.addr).await.unwrap();
    other
        .write_all(&resp_cmd(&["SET", "a", "1"]))
        .await
        .unwrap();
    read_exactly(&mut other, 5).await;
    c.write_all(&resp_cmd(&["INFO"])).await.unwrap();
    let raw = String::from_utf8(read_reply(&mut c).await).unwrap();
    assert!(raw.starts_with('$'));
    for needle in [
        "# Server",
        "uptime_in_seconds:",
        "connected_clients:2",
        "used_memory:",
        "total_commands_processed:2",
        "db0:keys=1,expires=0",
    ] {
        assert!(raw.contains(needle), "missing {needle} in {raw}");
    }
}
