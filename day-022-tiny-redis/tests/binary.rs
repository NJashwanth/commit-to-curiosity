//! Runs the real `tiny-redis` binary as a child process: argument handling,
//! the startup banner, graceful shutdown on SIGINT, and AOF replay on restart.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use tempfile::TempDir;

struct Proc {
    child: Child,
    addr: String,
}

fn spawn(args: &[&str]) -> Proc {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tiny-redis"))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap());
    let mut banner = String::new();
    lines.read_line(&mut banner).unwrap();
    let addr = banner
        .trim()
        .rsplit(' ')
        .next()
        .expect("banner ends with the address")
        .to_string();
    assert!(
        banner.contains("ready to accept connections"),
        "banner: {banner:?}"
    );
    // Keep the pipe open so the child never gets SIGPIPE when it logs.
    std::mem::forget(lines);
    Proc { child, addr }
}

fn send_signal(child: &Child, sig: &str) {
    let status = Command::new("kill")
        .args([sig, &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
}

fn stop(mut p: Proc) -> std::process::ExitStatus {
    send_signal(&p.child, "-INT");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = p.child.try_wait().unwrap() {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "process did not exit after SIGINT"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn roundtrip(addr: &str, request: &[u8], expect_len: usize) -> Vec<u8> {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(request).unwrap();
    let mut buf = vec![0u8; expect_len];
    s.read_exact(&mut buf).unwrap();
    buf
}

#[test]
fn serves_requests_and_exits_cleanly_on_ctrl_c() {
    let p = spawn(&["--port", "0"]);
    assert_eq!(roundtrip(&p.addr, b"PING\r\n", 7), b"+PONG\r\n");
    let status = stop(p);
    assert!(status.success(), "exit status {status:?}");
}

#[test]
fn restarting_with_an_aof_restores_the_data() {
    let dir = TempDir::new().unwrap();
    let aof = dir.path().join("data/appendonly.aof");
    let aof = aof.to_str().unwrap();

    let p = spawn(&["--port", "0", "--aof", aof, "--fsync", "always"]);
    assert_eq!(
        roundtrip(&p.addr, b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n", 5),
        b"+OK\r\n"
    );
    assert!(stop(p).success());

    let p = spawn(&["--port", "0", "--aof", aof]);
    assert_eq!(
        roundtrip(&p.addr, b"*2\r\n$3\r\nGET\r\n$1\r\nk\r\n", 7),
        b"$1\r\nv\r\n"
    );
    assert!(stop(p).success());
}

#[test]
fn startup_reports_the_replay_and_the_skipped_tail() {
    let dir = TempDir::new().unwrap();
    let aof = dir.path().join("appendonly.aof");
    let mut data = b"*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n".to_vec();
    let good_len = data.len();
    data.extend_from_slice(b"*3\r\n$3\r\nSET\r\n$4\r\nlost\r\n$10\r\nhalf-wri");
    std::fs::write(&aof, &data).unwrap();

    let mut p = spawn(&["--port", "0", "--aof", aof.to_str().unwrap()]);
    let mut stderr = p.child.stderr.take().unwrap();
    assert_eq!(
        roundtrip(&p.addr, b"*2\r\n$3\r\nGET\r\n$1\r\nk\r\n", 7),
        b"$1\r\nv\r\n"
    );
    assert_eq!(
        roundtrip(&p.addr, b"*2\r\n$6\r\nEXISTS\r\n$4\r\nlost\r\n", 4),
        b":0\r\n"
    );
    assert!(stop(p).success());

    let mut log = String::new();
    stderr.read_to_string(&mut log).unwrap();
    let skipped = data.len() - good_len;
    assert!(log.contains("aof: replayed 1 commands"), "{log}");
    assert!(
        log.contains(&format!(
            "skipped {skipped} bytes of a truncated last entry"
        )),
        "{log}"
    );
    // The file was trimmed back to the last complete entry.
    assert_eq!(std::fs::metadata(&aof).unwrap().len() as usize, good_len);
}

#[test]
fn a_clean_aof_start_reports_no_skipped_bytes() {
    let dir = TempDir::new().unwrap();
    let aof = dir.path().join("appendonly.aof");
    let mut p = spawn(&["--port", "0", "--aof", aof.to_str().unwrap()]);
    let mut stderr = p.child.stderr.take().unwrap();
    assert!(stop(p).success());
    let mut log = String::new();
    stderr.read_to_string(&mut log).unwrap();
    assert!(log.contains("aof: replayed 0 commands"), "{log}");
    assert!(!log.contains("skipped"), "{log}");
}

#[test]
fn bad_flags_exit_with_usage() {
    let out = Command::new(env!("CARGO_BIN_EXE_tiny-redis"))
        .args(["--port", "not-a-number"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid port"));
}

#[test]
fn a_damaged_aof_is_refused_with_a_message() {
    let dir = TempDir::new().unwrap();
    let aof = dir.path().join("bad.aof");
    std::fs::write(&aof, b"garbage\r\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_tiny-redis"))
        .args(["--port", "0", "--aof", aof.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("corrupt append-only file"));
}

#[test]
fn sigterm_also_shuts_down_cleanly() {
    let p = spawn(&["--port", "0"]);
    send_signal(&p.child, "-TERM");
    let mut p = p;
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(s) = p.child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success());
}
