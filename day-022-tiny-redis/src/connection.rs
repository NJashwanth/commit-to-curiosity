//! Per-client connection task.
//!
//! Bytes are read into one growing buffer. Every complete request in the buffer
//! is parsed and executed before anything is written, so a client that
//! pipelines a thousand commands gets all the replies back in one write.

use bytes::{Buf, BytesMut};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;

use std::sync::Arc;

use crate::resp::{parse_request, Value};
use crate::session::{Session, Shared};

/// Connections whose unparsed input grows past this are dropped.
const MAX_BUFFERED: usize = 1024 * 1024 * 1024;

pub async fn handle(
    mut stream: TcpStream,
    shared: Arc<Shared>,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut session = Session::new(shared);
    let mut pushes = session.take_push_rx();
    let mut buf = BytesMut::with_capacity(4096);
    let mut out: Vec<u8> = Vec::with_capacity(4096);
    loop {
        let mut close = false;
        loop {
            match parse_request(&buf) {
                Ok(Some((args, used))) => {
                    buf.advance(used);
                    let outcome = session.execute(&args);
                    for reply in &outcome.replies {
                        reply.encode(&mut out);
                    }
                    if outcome.close {
                        close = true;
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    Value::error(format!("ERR Protocol error: {e}")).encode(&mut out);
                    close = true;
                    break;
                }
            }
        }
        if !out.is_empty() {
            if stream.write_all(&out).await.is_err() {
                return;
            }
            out.clear();
        }
        if close || buf.len() > MAX_BUFFERED {
            let _ = stream.shutdown().await;
            return;
        }

        tokio::select! {
            read = stream.read_buf(&mut buf) => match read {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            },
            Some(first) = pushes.recv() => {
                // A published message: write it, plus anything queued behind it.
                first.encode(&mut out);
                while let Ok(more) = pushes.try_recv() {
                    more.encode(&mut out);
                }
            }
            _ = shutdown.changed() => return,
        }
    }
}
