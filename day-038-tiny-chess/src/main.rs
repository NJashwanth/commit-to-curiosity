use std::io::{self, BufRead, Write};
use std::time::Instant;
use tiny_chess::moves::{divide, legal_moves, perft};
use tiny_chess::position::{Position, START_FEN};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let fen = |i: usize| -> Position {
        let f = if args.len() > i { args[i..].join(" ") } else { START_FEN.to_string() };
        Position::from_fen(&f).unwrap_or_else(|e| {
            eprintln!("bad FEN: {e}");
            std::process::exit(2)
        })
    };
    match args.first().map(String::as_str) {
        Some("perft") => {
            let d: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
            let p = fen(2);
            let t = Instant::now();
            let n = perft(&p, d);
            let s = t.elapsed().as_secs_f64();
            println!("perft({d}) = {n} in {s:.3} s ({:.1} M nodes/s)", n as f64 / s / 1e6);
        }
        Some("divide") => {
            let d: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
            let p = fen(2);
            let rows = divide(&p, d);
            for (m, n) in &rows {
                println!("{m}: {n}");
            }
            println!("total: {}", rows.iter().map(|r| r.1).sum::<u64>());
        }
        Some("legal") => {
            // One FEN per stdin line -> "<normalized FEN>|<sorted UCI moves>"
            let stdin = io::stdin();
            let mut out = io::BufWriter::new(io::stdout());
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                match Position::from_fen(&line) {
                    Ok(p) => {
                        let mut ms: Vec<String> = legal_moves(&p).iter().map(|m| m.uci()).collect();
                        ms.sort();
                        writeln!(out, "{}|{}", p.to_fen(), ms.join(" ")).unwrap();
                    }
                    Err(e) => writeln!(out, "error: {e}").unwrap(),
                }
            }
        }
        _ => eprintln!("usage: tchess perft|divide <depth> [fen] | legal < fens"),
    }
}
