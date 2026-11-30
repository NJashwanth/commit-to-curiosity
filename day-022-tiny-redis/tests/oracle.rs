//! Oracle tests: drive tiny-redis with the real `redis-cli` and compare what it
//! prints with the expected output.
//!
//! The expected files in `tests/oracle/` were produced by a real Redis 7.0
//! server running the same scripts. When `redis-server` is installed, each
//! script is also run against it live and compared again. Without `redis-cli`
//! the tests skip, because there is nothing to drive the server with.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use tiny_redis::server::{Config, Server};
use tokio::sync::oneshot;

fn available(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

struct Tiny {
    port: u16,
    stop: Option<oneshot::Sender<()>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Tiny {
    fn start() -> Tiny {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (port, stop) = runtime.block_on(async {
            let server = Server::bind(&Config {
                port: 0,
                ..Config::default()
            })
            .await
            .unwrap();
            let port = server.local_addr().unwrap().port();
            let (stop, rx) = oneshot::channel();
            tokio::spawn(server.run(async {
                let _ = rx.await;
            }));
            (port, stop)
        });
        Tiny {
            port,
            stop: Some(stop),
            runtime: Some(runtime),
        }
    }
}

impl Drop for Tiny {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(Duration::from_secs(5));
        }
    }
}

/// A real Redis server on a free port, killed when dropped.
struct RealRedis {
    port: u16,
    child: Child,
}

impl RealRedis {
    fn start() -> Option<RealRedis> {
        if !available("redis-server") {
            return None;
        }
        let port = TcpListener::bind("127.0.0.1:0")
            .ok()?
            .local_addr()
            .ok()?
            .port();
        let dir = tempfile::TempDir::new().ok()?;
        let child = Command::new("redis-server")
            .args([
                "--port",
                &port.to_string(),
                "--save",
                "",
                "--appendonly",
                "no",
                "--dir",
            ])
            .arg(dir.path())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let me = RealRedis { port, child };
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return Some(me);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }
}

impl Drop for RealRedis {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Feeds `script` to `redis-cli` on stdin and returns what it prints.
fn run_script(port: u16, script: &str) -> String {
    let mut child = Command::new("redis-cli")
        .args(["-p", &port.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "redis-cli failed: {:?}", out.status);
    String::from_utf8(out.stdout).unwrap()
}

fn check_script(name: &str, script: &str, expected: &str) {
    if !available("redis-cli") {
        eprintln!("redis-cli not installed, skipping oracle test {name}");
        return;
    }
    let tiny = Tiny::start();
    let got = run_script(tiny.port, script);
    let commands: Vec<&str> = script.lines().collect();
    let (got_lines, want_lines): (Vec<&str>, Vec<&str>) =
        (got.lines().collect(), expected.lines().collect());
    for (i, (g, w)) in got_lines.iter().zip(&want_lines).enumerate() {
        assert_eq!(
            g,
            w,
            "{name}: output line {} differs (script has {} commands)",
            i + 1,
            commands.len()
        );
    }
    assert_eq!(
        got_lines.len(),
        want_lines.len(),
        "{name}: different number of output lines"
    );

    // The same script against real Redis, if it is around.
    if let Some(real) = RealRedis::start() {
        let from_real = run_script(real.port, script);
        assert_eq!(got, from_real, "{name}: tiny-redis and real Redis disagree");
    }
}

#[test]
fn basics_match_real_redis() {
    check_script(
        "basics",
        include_str!("oracle/basics.txt"),
        include_str!("oracle/basics.expected"),
    );
}

#[test]
fn transactions_and_edge_cases_match_real_redis() {
    check_script(
        "transactions",
        include_str!("oracle/transactions.txt"),
        include_str!("oracle/transactions.expected"),
    );
}

#[test]
fn pubsub_between_two_redis_cli_processes() {
    if !available("redis-cli") {
        eprintln!("redis-cli not installed, skipping");
        return;
    }
    let tiny = Tiny::start();
    let mut subscriber = Command::new("redis-cli")
        .args(["-p", &tiny.port.to_string(), "subscribe", "news"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(subscriber.stdout.take().unwrap()).lines();
    let mut next = || lines.next().expect("subscriber closed").unwrap();
    // The acknowledgement: kind, channel, subscription count.
    assert_eq!([next(), next(), next()], ["subscribe", "news", "1"]);

    let delivered = run_script(tiny.port, "PUBLISH news hello\nPUBLISH other nobody\n");
    assert_eq!(delivered, "1\n0\n");
    assert_eq!([next(), next(), next()], ["message", "news", "hello"]);

    let _ = subscriber.kill();
    let _ = subscriber.wait();
}

#[test]
fn redis_cli_pipe_mode_loads_many_commands() {
    if !available("redis-cli") {
        eprintln!("redis-cli not installed, skipping");
        return;
    }
    let tiny = Tiny::start();
    let mut input = String::new();
    for i in 0..2_000 {
        input.push_str(&format!("SET key:{i} value:{i}\r\n"));
    }
    let mut child = Command::new("redis-cli")
        .args(["-p", &tiny.port.to_string(), "--pipe"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("errors: 0, replies: 2000"), "{text}");
    assert_eq!(
        run_script(tiny.port, "DBSIZE\nGET key:1999\n"),
        "2000\nvalue:1999\n"
    );
}

#[test]
fn redis_cli_reads_values_with_spaces_and_binary_safe_quoting() {
    if !available("redis-cli") {
        eprintln!("redis-cli not installed, skipping");
        return;
    }
    let tiny = Tiny::start();
    let out = run_script(
        tiny.port,
        "SET greeting \"hello there\\nworld\"\nSTRLEN greeting\nGET greeting\nSET greeting hello EX 60\nTTL greeting\n",
    );
    assert_eq!(out, "OK\n17\nhello there\nworld\nOK\n60\n");
}
