//! Per-client connection task.
//!
//! This first version only understands PING, in either inline form (`PING\r\n`)
//! or as a RESP array. It scans complete lines of the input and answers `+PONG`
//! for each `PING`. The next commit replaces the scanner with a real RESP parser.

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;

pub async fn handle(mut stream: TcpStream, mut shutdown: watch::Receiver<bool>) {
    let mut pending: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = tokio::select! {
            read = stream.read(&mut chunk) => match read {
                Ok(0) | Err(_) => return,
                Ok(n) => n,
            },
            _ = shutdown.changed() => return,
        };
        pending.extend_from_slice(&chunk[..n]);

        let mut out = Vec::new();
        while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = pending.drain(..=pos).collect();
            let line = line.trim_ascii();
            if line.eq_ignore_ascii_case(b"PING") {
                out.extend_from_slice(b"+PONG\r\n");
            }
        }
        if !out.is_empty() && stream.write_all(&out).await.is_err() {
            return;
        }
    }
}
