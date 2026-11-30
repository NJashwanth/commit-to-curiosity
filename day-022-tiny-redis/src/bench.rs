//! Load generator: concurrent clients running a SET/GET mix against a server.
//!
//! Each client owns one connection and sends `pipeline` commands per round
//! trip. Latency is measured per round trip, so with `--pipeline 1` it is the
//! latency of a single command, and with a larger pipeline it is the time for
//! the whole batch to come back.

use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use bytes::BytesMut;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::aof::encode_command;
use crate::resp::{parse, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct BenchConfig {
    pub host: String,
    pub port: u16,
    pub clients: usize,
    /// Total number of commands across all clients.
    pub requests: u64,
    /// Commands sent per round trip.
    pub pipeline: usize,
    /// Size in bytes of each SET value.
    pub data_size: usize,
    /// Number of distinct keys.
    pub keyspace: u64,
    /// Fraction of commands that are SET; the rest are GET.
    pub set_ratio: f64,
    pub seed: u64,
    /// Skip the comparison run of `redis-benchmark`.
    pub skip_redis_benchmark: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        BenchConfig {
            host: "127.0.0.1".to_string(),
            port: 6380,
            clients: 50,
            requests: 100_000,
            pipeline: 1,
            data_size: 64,
            keyspace: 10_000,
            set_ratio: 0.5,
            seed: 42,
            skip_redis_benchmark: false,
        }
    }
}

pub fn usage() -> &'static str {
    "usage: bench [--host HOST] [--port PORT] [--clients N] [--requests N] [--pipeline N]\n\
     \x20            [--data-size BYTES] [--keyspace N] [--set-ratio 0..1] [--seed N] [--no-redis-benchmark]"
}

impl BenchConfig {
    pub fn parse_args<I, S>(args: I) -> Result<BenchConfig, String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut cfg = BenchConfig::default();
        let mut it = args.into_iter().map(Into::into);
        while let Some(flag) = it.next() {
            if flag == "--help" || flag == "-h" {
                return Err(usage().to_string());
            }
            if flag == "--no-redis-benchmark" {
                cfg.skip_redis_benchmark = true;
                continue;
            }
            let value = it
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            fn num<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
                v.parse()
                    .map_err(|_| format!("invalid value for {flag}: {v}"))
            }
            match flag.as_str() {
                "--host" | "-h" => cfg.host = value,
                "--port" | "-p" => cfg.port = num(&flag, &value)?,
                "--clients" | "-c" => cfg.clients = num(&flag, &value)?,
                "--requests" | "-n" => cfg.requests = num(&flag, &value)?,
                "--pipeline" | "-P" => cfg.pipeline = num(&flag, &value)?,
                "--data-size" | "-d" => cfg.data_size = num(&flag, &value)?,
                "--keyspace" => cfg.keyspace = num(&flag, &value)?,
                "--set-ratio" => cfg.set_ratio = num(&flag, &value)?,
                "--seed" => cfg.seed = num(&flag, &value)?,
                other => return Err(format!("unknown argument: {other}\n{}", usage())),
            }
        }
        if cfg.clients == 0 || cfg.requests == 0 || cfg.pipeline == 0 || cfg.keyspace == 0 {
            return Err("clients, requests, pipeline and keyspace must be at least 1".to_string());
        }
        if !(0.0..=1.0).contains(&cfg.set_ratio) {
            return Err("set-ratio must be between 0 and 1".to_string());
        }
        Ok(cfg)
    }

    pub fn addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// The measurements from one run.
#[derive(Debug, Clone)]
pub struct Report {
    pub ops: u64,
    pub errors: u64,
    pub elapsed: Duration,
    /// One entry per round trip, sorted ascending.
    pub latencies: Vec<Duration>,
}

impl Report {
    pub fn ops_per_sec(&self) -> f64 {
        self.ops as f64 / self.elapsed.as_secs_f64().max(f64::EPSILON)
    }

    /// The `q`th quantile (0 to 1) by the nearest rank method.
    pub fn percentile(&self, q: f64) -> Duration {
        if self.latencies.is_empty() {
            return Duration::ZERO;
        }
        let rank = (q * self.latencies.len() as f64).ceil() as usize;
        self.latencies[rank.clamp(1, self.latencies.len()) - 1]
    }

    pub fn p50(&self) -> Duration {
        self.percentile(0.50)
    }

    pub fn p99(&self) -> Duration {
        self.percentile(0.99)
    }

    pub fn max(&self) -> Duration {
        self.latencies.last().copied().unwrap_or(Duration::ZERO)
    }

    pub fn mean(&self) -> Duration {
        if self.latencies.is_empty() {
            return Duration::ZERO;
        }
        let total: Duration = self.latencies.iter().sum();
        total / self.latencies.len() as u32
    }
}

fn ms(d: Duration) -> String {
    format!("{:.3} ms", d.as_secs_f64() * 1000.0)
}

/// Groups digits in threes: `1234567` becomes `1,234,567`.
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn format_report(cfg: &BenchConfig, report: &Report) -> String {
    format!(
        "tiny-redis benchmark: {} clients, {} requests, pipeline {}, {} byte values, {} keys, {:.0}% SET / {:.0}% GET\n\
         \x20 completed:  {} ops in {:.2} s\n\
         \x20 throughput: {} ops/sec\n\
         \x20 latency:    avg {}   p50 {}   p99 {}   max {}\n\
         \x20 errors:     {}",
        cfg.clients,
        thousands(cfg.requests),
        cfg.pipeline,
        cfg.data_size,
        thousands(cfg.keyspace),
        cfg.set_ratio * 100.0,
        (1.0 - cfg.set_ratio) * 100.0,
        thousands(report.ops),
        report.elapsed.as_secs_f64(),
        thousands(report.ops_per_sec().round() as u64),
        ms(report.mean()),
        ms(report.p50()),
        ms(report.p99()),
        ms(report.max()),
        report.errors,
    )
}

/// Reads `n` complete replies and returns how many were errors.
async fn read_replies(stream: &mut TcpStream, buf: &mut BytesMut, n: usize) -> io::Result<u64> {
    let mut errors = 0;
    let mut seen = 0;
    while seen < n {
        match parse(buf) {
            Ok(Some((value, used))) => {
                let _ = buf.split_to(used);
                seen += 1;
                if value.is_error() {
                    errors += 1;
                }
            }
            Ok(None) => {
                if stream.read_buf(buf).await? == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "server closed the connection",
                    ));
                }
            }
            Err(e) => return Err(io::Error::new(io::ErrorKind::InvalidData, e.to_string())),
        }
    }
    Ok(errors)
}

fn key_name(i: u64) -> Vec<u8> {
    format!("bench:key:{i}").into_bytes()
}

/// Stores every key once so the GETs in the mix hit existing data.
async fn prefill(cfg: &BenchConfig) -> io::Result<()> {
    let mut stream = TcpStream::connect(cfg.addr()).await?;
    stream.set_nodelay(true)?;
    let value = vec![b'x'; cfg.data_size];
    let mut buf = BytesMut::new();
    let mut next = 0;
    while next < cfg.keyspace {
        let batch_end = (next + 500).min(cfg.keyspace);
        let mut out = Vec::new();
        for i in next..batch_end {
            encode_command(&[b"SET".to_vec(), key_name(i), value.clone()], &mut out);
        }
        stream.write_all(&out).await?;
        read_replies(&mut stream, &mut buf, (batch_end - next) as usize).await?;
        next = batch_end;
    }
    Ok(())
}

struct ClientResult {
    latencies: Vec<Duration>,
    ops: u64,
    errors: u64,
}

async fn run_client(cfg: BenchConfig, id: u64, quota: u64) -> io::Result<ClientResult> {
    let mut stream = TcpStream::connect(cfg.addr()).await?;
    stream.set_nodelay(true)?;
    let mut rng = StdRng::seed_from_u64(cfg.seed.wrapping_add(id));
    let value = vec![b'x'; cfg.data_size];
    let mut buf = BytesMut::with_capacity(16 * 1024);
    let mut out = Vec::new();
    let mut latencies = Vec::with_capacity((quota as usize / cfg.pipeline).max(1));
    let (mut done, mut errors) = (0, 0);
    while done < quota {
        let batch = (cfg.pipeline as u64).min(quota - done) as usize;
        out.clear();
        for _ in 0..batch {
            let key = key_name(rng.gen_range(0..cfg.keyspace));
            if rng.gen_bool(cfg.set_ratio) {
                encode_command(&[b"SET".to_vec(), key, value.clone()], &mut out);
            } else {
                encode_command(&[b"GET".to_vec(), key], &mut out);
            }
        }
        let started = Instant::now();
        stream.write_all(&out).await?;
        errors += read_replies(&mut stream, &mut buf, batch).await?;
        latencies.push(started.elapsed());
        done += batch as u64;
    }
    Ok(ClientResult {
        latencies,
        ops: done,
        errors,
    })
}

/// Runs the benchmark and returns the measurements.
pub async fn run(cfg: &BenchConfig) -> io::Result<Report> {
    prefill(cfg).await?;
    let clients = cfg.clients as u64;
    let (base, extra) = (cfg.requests / clients, cfg.requests % clients);
    let started = Instant::now();
    let mut tasks = Vec::new();
    for id in 0..clients {
        let quota = base + u64::from(id < extra);
        if quota > 0 {
            tasks.push(tokio::spawn(run_client(cfg.clone(), id, quota)));
        }
    }
    let (mut ops, mut errors, mut latencies) = (0, 0, Vec::new());
    for task in tasks {
        let result = task.await.map_err(io::Error::other)??;
        ops += result.ops;
        errors += result.errors;
        latencies.extend(result.latencies);
    }
    let elapsed = started.elapsed();
    latencies.sort_unstable();
    Ok(Report {
        ops,
        errors,
        elapsed,
        latencies,
    })
}

/// Finds an executable on `PATH`.
pub fn find_in_path(program: &str, path_var: &str) -> Option<PathBuf> {
    std::env::split_paths(path_var)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}

/// The arguments for a comparable `redis-benchmark` run.
pub fn redis_benchmark_args(cfg: &BenchConfig) -> Vec<String> {
    [
        "-h",
        &cfg.host,
        "-p",
        &cfg.port.to_string(),
        "-c",
        &cfg.clients.to_string(),
        "-n",
        &cfg.requests.to_string(),
        "-d",
        &cfg.data_size.to_string(),
        "-P",
        &cfg.pipeline.to_string(),
        "-r",
        &cfg.keyspace.to_string(),
        "-t",
        "set,get",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Runs `redis-benchmark` if it is installed. Returns its output, or `None`
/// when the program is not on `PATH`.
pub fn run_redis_benchmark(cfg: &BenchConfig) -> Option<io::Result<String>> {
    let path_var = std::env::var("PATH").ok()?;
    let program = find_in_path("redis-benchmark", &path_var)?;
    let output = std::process::Command::new(program)
        .args(redis_benchmark_args(cfg))
        .arg("--csv")
        .output();
    Some(output.map(|o| {
        let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
        if !o.status.success() {
            text.push_str(&String::from_utf8_lossy(&o.stderr));
        }
        text
    }))
}

/// Converts a reply into text for assertions and debugging.
pub fn describe(value: &Value) -> String {
    match value {
        Value::Simple(s) | Value::Error(s) => s.clone(),
        Value::Integer(n) => n.to_string(),
        Value::Bulk(b) => String::from_utf8_lossy(b).into_owned(),
        Value::Null | Value::NullArray => "(nil)".to_string(),
        Value::Array(items) => items.iter().map(describe).collect::<Vec<_>>().join(" "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Config, Server};

    fn report(latencies_ms: &[u64]) -> Report {
        let mut latencies: Vec<Duration> = latencies_ms
            .iter()
            .map(|&m| Duration::from_millis(m))
            .collect();
        latencies.sort();
        Report {
            ops: latencies.len() as u64,
            errors: 0,
            elapsed: Duration::from_secs(2),
            latencies,
        }
    }

    #[test]
    fn percentiles_use_nearest_rank() {
        let r = report(&(1..=100).collect::<Vec<_>>());
        assert_eq!(r.p50(), Duration::from_millis(50));
        assert_eq!(r.p99(), Duration::from_millis(99));
        assert_eq!(r.percentile(1.0), Duration::from_millis(100));
        assert_eq!(r.percentile(0.0), Duration::from_millis(1));
        assert_eq!(r.max(), Duration::from_millis(100));
        assert_eq!(r.mean(), Duration::from_micros(50_500));
        assert_eq!(r.ops_per_sec(), 50.0);
    }

    #[test]
    fn percentiles_of_nothing_are_zero() {
        let r = report(&[]);
        assert_eq!(r.p50(), Duration::ZERO);
        assert_eq!(r.max(), Duration::ZERO);
        assert_eq!(r.mean(), Duration::ZERO);
    }

    #[test]
    fn single_sample_is_every_percentile() {
        let r = report(&[7]);
        assert_eq!(r.p50(), Duration::from_millis(7));
        assert_eq!(r.p99(), Duration::from_millis(7));
    }

    #[test]
    fn thousands_separators() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000), "1,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(thousands(100_000), "100,000");
    }

    #[test]
    fn parses_flags() {
        let cfg = BenchConfig::parse_args([
            "--clients",
            "10",
            "--requests",
            "500",
            "--port",
            "7000",
            "--host",
            "example",
            "--pipeline",
            "4",
            "--data-size",
            "16",
            "--keyspace",
            "99",
            "--set-ratio",
            "0.25",
            "--seed",
            "1",
            "--no-redis-benchmark",
        ])
        .unwrap();
        assert_eq!(cfg.clients, 10);
        assert_eq!(cfg.requests, 500);
        assert_eq!(cfg.addr(), "example:7000");
        assert_eq!(cfg.pipeline, 4);
        assert_eq!(cfg.data_size, 16);
        assert_eq!(cfg.keyspace, 99);
        assert_eq!(cfg.set_ratio, 0.25);
        assert_eq!(cfg.seed, 1);
        assert!(cfg.skip_redis_benchmark);
        assert_eq!(
            BenchConfig::parse_args(Vec::<String>::new()).unwrap(),
            BenchConfig::default()
        );
        assert_eq!(
            BenchConfig::parse_args(["-c", "2", "-n", "3"])
                .unwrap()
                .clients,
            2
        );
    }

    #[test]
    fn rejects_bad_flags() {
        for (args, needle) in [
            (vec!["--clients", "0"], "at least 1"),
            (vec!["--requests", "0"], "at least 1"),
            (vec!["--pipeline", "0"], "at least 1"),
            (vec!["--clients", "x"], "invalid value"),
            (vec!["--set-ratio", "1.5"], "between 0 and 1"),
            (vec!["--clients"], "missing value"),
            (vec!["--bogus", "1"], "unknown argument"),
            (vec!["--help"], "usage"),
        ] {
            let err = BenchConfig::parse_args(args.clone()).unwrap_err();
            assert!(err.contains(needle), "{args:?}: {err}");
        }
    }

    #[test]
    fn report_text_mentions_the_key_numbers() {
        let cfg = BenchConfig {
            requests: 100_000,
            clients: 50,
            ..BenchConfig::default()
        };
        let mut r = report(&[1, 2, 3, 4]);
        r.ops = 100_000;
        r.errors = 3;
        let text = format_report(&cfg, &r);
        for needle in [
            "50 clients",
            "100,000 requests",
            "50,000 ops/sec",
            "p50",
            "p99",
            "errors:     3",
            "50% SET / 50% GET",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
        }
    }

    #[test]
    fn finds_programs_on_a_path() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join("redis-benchmark"), b"#!/bin/sh\n").unwrap();
        let path = std::env::join_paths([std::path::Path::new("/definitely/not/here"), dir.path()])
            .unwrap();
        let found = find_in_path("redis-benchmark", path.to_str().unwrap()).unwrap();
        assert_eq!(found, dir.path().join("redis-benchmark"));
        assert_eq!(find_in_path("nope", path.to_str().unwrap()), None);
    }

    #[test]
    fn redis_benchmark_arguments_mirror_the_config() {
        let cfg = BenchConfig {
            port: 7000,
            clients: 5,
            requests: 10,
            pipeline: 2,
            ..BenchConfig::default()
        };
        let args = redis_benchmark_args(&cfg);
        let joined = args.join(" ");
        assert!(joined.starts_with("-h 127.0.0.1 -p 7000 -c 5 -n 10"));
        assert!(joined.contains("-P 2"));
        assert!(joined.ends_with("-t set,get"));
    }

    #[test]
    fn describes_values() {
        assert_eq!(describe(&Value::Integer(5)), "5");
        assert_eq!(describe(&Value::Null), "(nil)");
        assert_eq!(
            describe(&Value::Array(vec![Value::bulk("a"), Value::ok()])),
            "a OK"
        );
    }

    async fn serve() -> (
        u16,
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<io::Result<()>>,
    ) {
        let server = Server::bind(&Config {
            port: 0,
            ..Config::default()
        })
        .await
        .unwrap();
        let port = server.local_addr().unwrap().port();
        let (stop, rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(server.run(async {
            let _ = rx.await;
        }));
        (port, stop, task)
    }

    #[tokio::test]
    async fn runs_against_a_live_server() {
        let (port, stop, task) = serve().await;
        let cfg = BenchConfig {
            port,
            clients: 8,
            requests: 2_003,
            keyspace: 100,
            data_size: 8,
            ..BenchConfig::default()
        };
        let report = run(&cfg).await.unwrap();
        assert_eq!(report.ops, 2_003);
        assert_eq!(report.errors, 0);
        assert_eq!(report.latencies.len(), 2_003);
        assert!(report.p50() <= report.p99() && report.p99() <= report.max());
        assert!(report.ops_per_sec() > 0.0);
        // The prefill stored the keys with the requested value size.
        let mut c = TcpStream::connect(cfg.addr()).await.unwrap();
        c.write_all(b"*2\r\n$6\r\nSTRLEN\r\n$11\r\nbench:key:0\r\n")
            .await
            .unwrap();
        let mut buf = [0u8; 4];
        c.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b":8\r\n");
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn pipelined_runs_count_every_command() {
        let (port, stop, task) = serve().await;
        let cfg = BenchConfig {
            port,
            clients: 3,
            requests: 1_000,
            pipeline: 16,
            keyspace: 50,
            set_ratio: 1.0,
            ..BenchConfig::default()
        };
        let report = run(&cfg).await.unwrap();
        assert_eq!(report.ops, 1_000);
        assert_eq!(report.errors, 0);
        // Fewer round trips than commands, because commands travel in batches.
        assert!(report.latencies.len() < 1_000);
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn fewer_requests_than_clients_still_works() {
        let (port, stop, task) = serve().await;
        let cfg = BenchConfig {
            port,
            clients: 10,
            requests: 3,
            keyspace: 5,
            ..BenchConfig::default()
        };
        let report = run(&cfg).await.unwrap();
        assert_eq!(report.ops, 3);
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn connection_failure_is_an_error() {
        let cfg = BenchConfig {
            port: 1,
            clients: 1,
            requests: 1,
            ..BenchConfig::default()
        };
        assert!(run(&cfg).await.is_err());
    }

    #[tokio::test]
    async fn a_server_that_hangs_up_is_reported() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                drop(stream);
            }
        });
        let cfg = BenchConfig {
            port,
            clients: 1,
            requests: 1,
            keyspace: 1,
            ..BenchConfig::default()
        };
        assert!(run(&cfg).await.is_err());
    }

    #[tokio::test]
    async fn garbage_replies_are_reported() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut sink = [0u8; 4096];
                    let _ = stream.read(&mut sink).await;
                    let _ = stream.write_all(b"?nonsense\r\n").await;
                });
            }
        });
        let cfg = BenchConfig {
            port,
            clients: 1,
            requests: 1,
            keyspace: 1,
            ..BenchConfig::default()
        };
        let err = run(&cfg).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
