//! `cargo run --release --bin bench -- --clients 50 --requests 100000`
//!
//! Runs a SET/GET mix against a running server, reports throughput and latency
//! percentiles, and compares against `redis-benchmark` when it is installed.

use tiny_redis::bench::{self, BenchConfig};

#[tokio::main]
async fn main() {
    let cfg = match BenchConfig::parse_args(std::env::args().skip(1)) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    let report = match bench::run(&cfg).await {
        Ok(report) => report,
        Err(e) => {
            eprintln!("benchmark failed against {}: {e}", cfg.addr());
            eprintln!(
                "is the server running? try: cargo run --release -- --port {}",
                cfg.port
            );
            std::process::exit(1);
        }
    };
    println!("{}", bench::format_report(&cfg, &report));

    if cfg.skip_redis_benchmark {
        return;
    }
    match bench::run_redis_benchmark(&cfg) {
        None => println!("\nredis-benchmark not found on PATH, skipping the comparison run"),
        Some(Ok(output)) => println!("\nredis-benchmark (--csv, requests per second):\n{output}"),
        Some(Err(e)) => eprintln!("\nredis-benchmark failed to start: {e}"),
    }
}
