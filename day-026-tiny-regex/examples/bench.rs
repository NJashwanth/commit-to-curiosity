//! Benchmarks for tiny-regex, with the `regex` crate alongside for scale.
//!
//!   cargo run --release --example bench -- [TEXT_FILE]
//!
//! 1. The pathological pattern a?^n a^n against "a" * n, per engine.
//! 2. Search throughput on a text file (or generated text) per engine.
//! 3. A pattern whose DFA needs 2^k states: cache wipes and the fallback.

use std::time::{Duration, Instant};
use tiny_regex::{Engine, RegexBuilder};

const ENGINES: [Engine; 3] = [Engine::Backtrack, Engine::PikeVm, Engine::Dfa];

fn fmt_time(d: Duration) -> String {
    let us = d.as_secs_f64() * 1e6;
    if us < 1000.0 {
        format!("{us:.1} us")
    } else if us < 1e6 {
        format!("{:.2} ms", us / 1000.0)
    } else {
        format!("{:.2} s", us / 1e6)
    }
}

/// Best of `reps` runs of `f`.
fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut best = Duration::MAX;
    let mut out = None;
    for _ in 0..reps {
        let t = Instant::now();
        let v = f();
        best = best.min(t.elapsed());
        out = Some(v);
    }
    (best, out.unwrap())
}

fn pathological() {
    println!("## 1. a?^n a^n against a^n (best of 3)\n");
    println!("| n | backtrack | backtrack steps | pikevm | dfa | regex crate |");
    println!("|---|---|---|---|---|---|");
    let budget = 2_000_000_000u64;
    for n in [5usize, 10, 15, 20, 22, 24, 26, 28, 50, 100] {
        let pattern = format!("{}{}", "a?".repeat(n), "a".repeat(n));
        let text = "a".repeat(n);
        let mut row = format!("| {n} ");
        for engine in ENGINES {
            let re = RegexBuilder::new(&pattern)
                .engine(engine)
                .backtrack_budget(budget)
                .build()
                .unwrap();
            if engine == Engine::Backtrack && n > 28 {
                row.push_str("| skipped | about 2^n ");
                continue;
            }
            let reps = if engine == Engine::Backtrack && n >= 24 { 1 } else { 3 };
            let (d, r) = time(reps, || re.try_find_at(&text, 0).map(|m| m.map(|m| m.end())));
            match r {
                Ok(Some(end)) => assert_eq!(end, n),
                Ok(None) => panic!("should match"),
                Err(_) => {
                    row.push_str(&format!("| gave up after {} | {budget} ", fmt_time(d)));
                    continue;
                }
            }
            row.push_str(&format!("| {} ", fmt_time(d)));
            if engine == Engine::Backtrack {
                row.push_str(&format!("| {} ", re.backtrack_steps() / reps as u64));
            }
        }
        let oracle = regex::Regex::new(&pattern).unwrap();
        let (d, _) = time(3, || oracle.find(&text).map(|m| m.end()));
        row.push_str(&format!("| {} |", fmt_time(d)));
        println!("{row}");
    }
    println!();
}

fn generated_text() -> String {
    // deterministic pseudo-English so the benchmark runs anywhere
    let words = [
        "the", "and", "Romeo", "loving", "of", "night", "Juliet", "sweetly", "king", "London", "thing",
        "said", "Holmes", "quietly", "sing", "to", "a", "Watson", "of Verona", "morning",
    ];
    let mut s = String::new();
    let mut x = 2463534242u32;
    for i in 0..400_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s.push_str(words[(x % words.len() as u32) as usize]);
        s.push(if i % 12 == 11 { '\n' } else { ' ' });
    }
    s
}

fn throughput(text: &str, source: &str) {
    let mb = text.len() as f64 / 1e6;
    println!("## 2. Throughput: count all matches in {source} ({mb:.2} MB, best of 3)\n");
    println!("| pattern | matches | backtrack | pikevm | dfa (auto) | regex crate |");
    println!("|---|---|---|---|---|---|");
    let patterns = [
        "Romeo",
        "[A-Z][a-z]+ of [A-Z][a-z]+",
        "(?i)love",
        "[a-z]+ly",
        "\\w+ing\\b",
        "(?m)^[A-Z]+:$",
        "zqx[0-9]+",
    ];
    for p in patterns {
        let oracle = regex::Regex::new(p).unwrap();
        let (od, want) = time(3, || oracle.find_iter(text).count());
        let mut row = format!("| `{}` | {want} ", p.replace('|', "\\|"));
        for engine in ENGINES {
            let re = RegexBuilder::new(p).engine(engine).build().unwrap();
            let reps = if engine == Engine::Dfa { 3 } else { 1 };
            let (d, got) = time(reps, || re.find_iter(text).count());
            assert_eq!(got, want, "{p} {engine:?}");
            let speed = mb / d.as_secs_f64();
            let note = if engine == Engine::Dfa && re.effective_engine() != Engine::Dfa {
                " (pikevm)"
            } else {
                ""
            };
            row.push_str(&format!("| {} ({speed:.0} MB/s){note} ", fmt_time(d)));
        }
        row.push_str(&format!("| {} ({:.0} MB/s) |", fmt_time(od), mb / od.as_secs_f64()));
        println!("{row}");
    }
    println!();
}

fn dfa_blowup() {
    println!("## 3. (a|b)*a(a|b){{k}}c on 200,000 random a/b characters\n");
    println!("| k | states needed (about 2^(k+1)) | dfa time | states built | cache wipes | engine at the end | pikevm time |");
    println!("|---|---|---|---|---|---|---|");
    let mut x = 88172645463325252u64;
    let text: String = (0..200_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if x & 1 == 0 { 'a' } else { 'b' }
        })
        .collect();
    for k in [4usize, 8, 12, 16] {
        let p = format!("(?:a|b)*a(?:a|b){{{k}}}c");
        let dfa = RegexBuilder::new(&p).engine(Engine::Dfa).build().unwrap();
        let (dd, found) = time(1, || dfa.find(&text).is_some());
        assert!(!found);
        let stats = dfa.dfa_stats().0;
        let pike = RegexBuilder::new(&p).engine(Engine::PikeVm).build().unwrap();
        let (pd, _) = time(1, || pike.find(&text).is_some());
        println!(
            "| {k} | {} | {} | {} | {} | {} | {} |",
            1u64 << (k + 1),
            fmt_time(dd),
            stats.states_built,
            stats.cache_clears,
            dfa.effective_engine().name(),
            fmt_time(pd)
        );
    }
    println!();
}

fn main() {
    let arg = std::env::args().nth(1);
    let (text, source) = match &arg {
        Some(path) => (
            std::fs::read_to_string(path).expect("read the text file"),
            path.rsplit('/').next().unwrap().to_string(),
        ),
        None => (generated_text(), "generated text".to_string()),
    };
    pathological();
    throughput(&text, &source);
    dfa_blowup();
}
