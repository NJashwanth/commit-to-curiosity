use tiny_redis::server::{Config, Server};

#[tokio::main]
async fn main() {
    let config = match Config::parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    let server = match Server::bind(&config).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to start on {}:{}: {e}", config.bind, config.port);
            std::process::exit(1);
        }
    };
    if let (Some(report), Some(path)) = (server.load_report(), &config.aof_path) {
        let skipped = report.file_len - report.valid_len;
        eprintln!(
            "aof: replayed {} commands from {}{}",
            report.commands,
            path.display(),
            if skipped > 0 {
                format!(" (skipped {skipped} bytes of a truncated last entry)")
            } else {
                String::new()
            }
        );
    }
    println!(
        "tiny-redis ready to accept connections on {}",
        server.local_addr().unwrap()
    );
    if let Err(e) = server.run(shutdown_signal()).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
    println!("tiny-redis stopped");
}

/// Resolves on Ctrl+C or, on unix, SIGTERM.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
