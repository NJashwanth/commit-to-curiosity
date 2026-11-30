//! Server statistics and the text returned by INFO.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Counters that every connection updates.
pub struct Stats {
    started: Instant,
    commands_processed: AtomicU64,
    connections_received: AtomicU64,
    connected_clients: AtomicUsize,
}

impl Default for Stats {
    fn default() -> Self {
        Stats::new()
    }
}

impl Stats {
    pub fn new() -> Stats {
        Stats {
            started: Instant::now(),
            commands_processed: AtomicU64::new(0),
            connections_received: AtomicU64::new(0),
            connected_clients: AtomicUsize::new(0),
        }
    }

    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn command_processed(&self) {
        self.commands_processed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn commands_processed(&self) -> u64 {
        self.commands_processed.load(Ordering::Relaxed)
    }

    pub fn client_connected(&self) {
        self.connections_received.fetch_add(1, Ordering::Relaxed);
        self.connected_clients.fetch_add(1, Ordering::Relaxed);
    }

    pub fn client_disconnected(&self) {
        self.connected_clients.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn connected_clients(&self) -> usize {
        self.connected_clients.load(Ordering::Relaxed)
    }

    pub fn connections_received(&self) -> u64 {
        self.connections_received.load(Ordering::Relaxed)
    }
}

/// Everything INFO reports, gathered while holding the locks briefly.
pub struct Snapshot {
    pub uptime_secs: u64,
    pub connected_clients: usize,
    pub connections_received: u64,
    pub commands_processed: u64,
    pub keys: usize,
    pub keys_with_ttl: usize,
    pub expired_keys: u64,
    pub used_memory: usize,
    pub pubsub_channels: usize,
    pub aof_enabled: bool,
    pub aof_fsync: &'static str,
}

/// Formats a byte count like Redis' `used_memory_human`.
pub fn human_bytes(n: usize) -> String {
    const UNITS: [(&str, f64); 3] = [
        ("G", 1024.0 * 1024.0 * 1024.0),
        ("M", 1024.0 * 1024.0),
        ("K", 1024.0),
    ];
    for (suffix, size) in UNITS {
        if n as f64 >= size {
            return format!("{:.2}{suffix}", n as f64 / size);
        }
    }
    format!("{n}B")
}

/// Sections in the order INFO prints them.
pub const SECTIONS: [&str; 6] = [
    "server",
    "clients",
    "memory",
    "persistence",
    "stats",
    "keyspace",
];

/// Renders INFO. `section` is the argument the client passed, if any.
///
/// With no argument, or `all` or `default`, every section is printed. An
/// unknown section name yields an empty string, like Redis.
pub fn render(snap: &Snapshot, section: Option<&str>) -> String {
    let wanted = section.map(str::to_ascii_lowercase);
    let wanted = wanted.as_deref();
    let all = matches!(wanted, None | Some("all" | "default" | "everything"));
    let mut blocks = Vec::new();
    for name in SECTIONS {
        if all || wanted == Some(name) {
            blocks.push(block(name, snap));
        }
    }
    blocks.join("\r\n")
}

fn block(name: &str, s: &Snapshot) -> String {
    let mut out = format!("# {}\r\n", capitalize(name));
    let mut line = |k: &str, v: String| {
        out.push_str(k);
        out.push(':');
        out.push_str(&v);
        out.push_str("\r\n");
    };
    match name {
        "server" => {
            line("tiny_redis_version", env!("CARGO_PKG_VERSION").to_string());
            line("uptime_in_seconds", s.uptime_secs.to_string());
            line("uptime_in_days", (s.uptime_secs / 86_400).to_string());
        }
        "clients" => line("connected_clients", s.connected_clients.to_string()),
        "memory" => {
            line("used_memory", s.used_memory.to_string());
            line("used_memory_human", human_bytes(s.used_memory));
            line("used_memory_is_estimate", "1".to_string());
        }
        "persistence" => {
            line("aof_enabled", (s.aof_enabled as u8).to_string());
            line("aof_fsync", s.aof_fsync.to_string());
        }
        "stats" => {
            line(
                "total_connections_received",
                s.connections_received.to_string(),
            );
            line("total_commands_processed", s.commands_processed.to_string());
            line("expired_keys", s.expired_keys.to_string());
            line("pubsub_channels", s.pubsub_channels.to_string());
        }
        "keyspace" if s.keys > 0 => {
            line(
                "db0",
                format!("keys={},expires={}", s.keys, s.keys_with_ttl),
            );
        }
        _ => {}
    }
    out
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars
        .next()
        .map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap() -> Snapshot {
        Snapshot {
            uptime_secs: 90_000,
            connected_clients: 3,
            connections_received: 10,
            commands_processed: 42,
            keys: 5,
            keys_with_ttl: 2,
            expired_keys: 7,
            used_memory: 2048,
            pubsub_channels: 1,
            aof_enabled: true,
            aof_fsync: "everysec",
        }
    }

    #[test]
    fn stats_count_clients_and_commands() {
        let st = Stats::new();
        st.client_connected();
        st.client_connected();
        st.client_disconnected();
        st.command_processed();
        st.command_processed();
        st.command_processed();
        assert_eq!(st.connected_clients(), 1);
        assert_eq!(st.connections_received(), 2);
        assert_eq!(st.commands_processed(), 3);
        assert!(st.uptime() < Duration::from_secs(60));
        assert_eq!(Stats::default().commands_processed(), 0);
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human_bytes(0), "0B");
        assert_eq!(human_bytes(1023), "1023B");
        assert_eq!(human_bytes(1024), "1.00K");
        assert_eq!(human_bytes(1536), "1.50K");
        assert_eq!(human_bytes(5 * 1024 * 1024), "5.00M");
        assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.00G");
    }

    #[test]
    fn full_report_has_every_section_in_order() {
        let text = render(&snap(), None);
        let order: Vec<usize> = [
            "# Server",
            "# Clients",
            "# Memory",
            "# Persistence",
            "# Stats",
            "# Keyspace",
        ]
        .iter()
        .map(|h| text.find(h).unwrap_or_else(|| panic!("missing {h}")))
        .collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]));
        for expected in [
            "uptime_in_seconds:90000",
            "uptime_in_days:1",
            "connected_clients:3",
            "used_memory:2048",
            "used_memory_human:2.00K",
            "aof_enabled:1",
            "aof_fsync:everysec",
            "total_connections_received:10",
            "total_commands_processed:42",
            "expired_keys:7",
            "pubsub_channels:1",
            "db0:keys=5,expires=2",
        ] {
            assert!(text.contains(expected), "missing {expected} in {text}");
        }
        assert!(text.lines().all(|l| !l.contains('\n')));
        assert!(text.contains("\r\n"));
    }

    #[test]
    fn one_section_by_name_case_insensitively() {
        let text = render(&snap(), Some("CLIENTS"));
        assert!(text.starts_with("# Clients\r\n"));
        assert!(text.contains("connected_clients:3"));
        assert!(!text.contains("# Server"));
    }

    #[test]
    fn all_and_default_print_everything() {
        for name in ["all", "default", "everything"] {
            assert!(render(&snap(), Some(name)).contains("# Keyspace"));
        }
    }

    #[test]
    fn unknown_section_is_empty() {
        assert_eq!(render(&snap(), Some("nope")), "");
    }

    #[test]
    fn empty_keyspace_prints_no_db_line() {
        let mut s = snap();
        s.keys = 0;
        let text = render(&s, Some("keyspace"));
        assert_eq!(text, "# Keyspace\r\n");
    }
}
