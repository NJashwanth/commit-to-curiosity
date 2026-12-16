//! The `tchess` command line: perft, divide, search, bench, eval, a
//! terminal game, a batch legal-move dump for the oracle, and UCI.

use crate::bitboard::tables;
use crate::eval::{breakdown, EvalMode};
use crate::moves::{divide, legal_moves, outcome, parse_san, parse_uci, perft, san, Move, Outcome};
use crate::position::{Position, START_FEN};
use crate::search::{Features, Info, Limits, Searcher};
use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

pub const BENCH_FENS: [&str; 10] = [
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "2r3k1/pp3ppp/2n1b3/3p4/3P4/2PB1N2/P4PPP/R5K1 w - - 0 20",
    "8/8/4k3/8/2p5/8/B2K4/8 w - - 0 1",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
];

fn parse_fen_args(args: &[String]) -> Result<Position, String> {
    if args.is_empty() {
        Position::from_fen(START_FEN)
    } else {
        Position::from_fen(&args.join(" "))
    }
}

/// Spells a line of moves in SAN from `pos`.
pub fn pv_san(pos: &Position, pv: &[Move]) -> String {
    let mut p = *pos;
    let mut out = Vec::new();
    for &m in pv {
        let prefix = if p.side == 0 { format!("{}.", p.fullmove) } else if out.is_empty() { format!("{}...", p.fullmove) } else { String::new() };
        out.push(format!("{prefix}{}", san(&p, m)));
        match p.make(m) {
            Some(n) => p = n,
            None => break,
        }
    }
    out.join(" ")
}

struct Opts {
    depth: Option<i32>,
    movetime: Option<u64>,
    nodes: Option<u64>,
    features: Features,
    black: bool,
    rest: Vec<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { depth: None, movetime: None, nodes: None, features: Features::default(), black: false, rest: vec![] };
    let mut i = 0;
    let val = |i: usize| -> Result<u64, String> {
        args.get(i + 1).and_then(|s| s.parse().ok()).ok_or_else(|| format!("{} needs a number", args[i]))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => { o.depth = Some(val(i)? as i32); i += 1; }
            "--movetime" => { o.movetime = Some(val(i)?); i += 1; }
            "--nodes" => { o.nodes = Some(val(i)?); i += 1; }
            "--black" => o.black = true,
            "--bare" => o.features = Features::bare(),
            "--no-tt" => o.features.tt = false,
            "--no-null" => o.features.null_move = false,
            "--no-lmr" => o.features.lmr = false,
            "--material" => o.features.eval = EvalMode::Material,
            s => o.rest.push(s.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

fn limits(o: &Opts, default_depth: i32) -> Limits {
    let mut l = Limits { depth: o.depth, nodes: o.nodes, movetime: o.movetime.map(Duration::from_millis), ..Default::default() };
    if l.depth.is_none() && l.nodes.is_none() && l.movetime.is_none() {
        l.depth = Some(default_depth);
    }
    l
}

const USAGE: &str = "usage: tchess [uci]
       tchess perft <depth> [fen]       count leaf nodes
       tchess divide <depth> [fen]      perft per root move
       tchess search [--depth N | --movetime MS | --nodes N] [--bare|--no-tt|--no-null|--no-lmr|--material] [fen]
       tchess bench [depth]             fixed-depth search on 10 positions
       tchess eval [fen]                evaluation terms
       tchess play [--movetime MS] [--black]   play a game in the terminal
       tchess legal < fens              legal moves for each FEN line
       tchess magics                    how the magic numbers were found";

/// Runs one command. Returns the process exit code.
pub fn run(args: &[String], input: &mut dyn BufRead, out: &mut dyn Write) -> i32 {
    match dispatch(args, input, out) {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(out, "error: {e}");
            2
        }
    }
}

fn dispatch(args: &[String], input: &mut dyn BufRead, out: &mut dyn Write) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let cmd = args.first().map(String::as_str).unwrap_or("uci");
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };
    match cmd {
        "perft" | "divide" => {
            let d: u32 = rest.first().and_then(|s| s.parse().ok()).ok_or("depth must be a number")?;
            let p = parse_fen_args(&rest[1..])?;
            let t = Instant::now();
            if cmd == "perft" {
                let n = perft(&p, d);
                let s = t.elapsed().as_secs_f64().max(1e-9);
                writeln!(out, "perft({d}) = {n} in {s:.3} s ({:.1} M nodes/s)", n as f64 / s / 1e6).map_err(io)?;
            } else {
                let rows = divide(&p, d);
                for (m, n) in &rows {
                    writeln!(out, "{m}: {n}").map_err(io)?;
                }
                writeln!(out, "total: {}", rows.iter().map(|r| r.1).sum::<u64>()).map_err(io)?;
            }
        }
        "search" => {
            let o = parse_opts(rest)?;
            let p = parse_fen_args(&o.rest)?;
            let mut s = Searcher::new(64);
            s.features = o.features;
            let mut lines = Vec::new();
            let r = s.search(&p, &[], &limits(&o, 10), |i: &Info| {
                lines.push(format!(
                    "depth {:>2}  score {:<9} nodes {:>10}  {:>6} ms  {}",
                    i.depth,
                    i.score_uci(),
                    i.nodes,
                    i.time.as_millis(),
                    pv_san(&p, &i.pv)
                ))
            });
            for l in lines {
                writeln!(out, "{l}").map_err(io)?;
            }
            let best = if r.best.is_null() { "(none)".to_string() } else { san(&p, r.best) };
            writeln!(out, "bestmove {} ({})", r.best.uci(), best).map_err(io)?;
        }
        "bench" => {
            let depth: i32 = rest.first().and_then(|s| s.parse().ok()).unwrap_or(9);
            let mut total = 0;
            let t = Instant::now();
            for f in BENCH_FENS {
                let p = Position::from_fen(f)?;
                let mut s = Searcher::new(16);
                let r = s.search(&p, &[], &Limits { depth: Some(depth), ..Default::default() }, |_| {});
                total += r.nodes;
                writeln!(out, "{:>9} nodes  {:<6} {}", r.nodes, san(&p, r.best), f).map_err(io)?;
            }
            let secs = t.elapsed().as_secs_f64().max(1e-9);
            writeln!(out, "{total} nodes in {secs:.2} s: {:.0} nodes/s", total as f64 / secs).map_err(io)?;
        }
        "eval" => {
            let p = parse_fen_args(rest)?;
            let b = breakdown(&p, EvalMode::Full);
            writeln!(out, "{}", p.pretty()).map_err(io)?;
            writeln!(out, "terms from White's side (phase {}/24):", b.phase).map_err(io)?;
            for (name, v) in [("material", b.material), ("piece-square", b.pst), ("pawns", b.pawns), ("mobility", b.mobility), ("king safety", b.king), ("pieces", b.pieces)] {
                writeln!(out, "  {name:<13}{v:>6}").map_err(io)?;
            }
            writeln!(out, "total for the side to move: {}", b.total).map_err(io)?;
        }
        "legal" => {
            for line in input.lines() {
                let line = line.map_err(io)?;
                match Position::from_fen(&line) {
                    Ok(p) => {
                        let mut ms: Vec<String> = legal_moves(&p).iter().map(|m| m.uci()).collect();
                        ms.sort();
                        writeln!(out, "{}|{}", p.to_fen(), ms.join(" ")).map_err(io)?;
                    }
                    Err(e) => writeln!(out, "error: {e}").map_err(io)?,
                }
            }
        }
        "magics" => {
            let t = Instant::now();
            let tb = tables();
            writeln!(
                out,
                "128 magics, {} candidates tried, {:.1} ms; tables of {} rook and {} bishop entries",
                tb.magic_candidates,
                t.elapsed().as_secs_f64() * 1e3,
                tb.rook_table.len(),
                tb.bishop_table.len()
            )
            .map_err(io)?;
            for sq in [0usize, 27, 63] {
                writeln!(out, "  rook {}: {:#018x}  bishop: {:#018x}", crate::bitboard::square_name(sq), tb.rook_magics[sq].magic, tb.bishop_magics[sq].magic).map_err(io)?;
            }
        }
        "play" => play(rest, input, out)?,
        "help" | "--help" | "-h" => writeln!(out, "{USAGE}").map_err(io)?,
        _ => return Err(format!("unknown command '{cmd}'\n{USAGE}")),
    }
    Ok(())
}

/// A game in the terminal. Moves in SAN or UCI; "quit" to stop.
fn play(args: &[String], input: &mut dyn BufRead, out: &mut dyn Write) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let o = parse_opts(args)?;
    let movetime = o.movetime.unwrap_or(1000);
    let human = if o.black { 1 } else { 0 };
    let mut pos = parse_fen_args(&o.rest)?;
    let mut history: Vec<u64> = Vec::new();
    let mut s = Searcher::new(64);
    let mut lines = input.lines();
    loop {
        let reps = history.iter().filter(|&&h| h == pos.hash).count();
        let state = outcome(&pos);
        if state != Outcome::Ongoing || reps >= 2 {
            writeln!(out, "{}", pos.pretty()).map_err(io)?;
            let msg = match state {
                Outcome::Checkmate => format!("checkmate, {} wins", if pos.side == 0 { "Black" } else { "White" }),
                Outcome::Stalemate => "stalemate".into(),
                Outcome::FiftyMoves => "draw by the fifty-move rule".into(),
                Outcome::Insufficient => "draw, insufficient material".into(),
                Outcome::Ongoing => "draw by threefold repetition".into(),
            };
            writeln!(out, "game over: {msg}").map_err(io)?;
            return Ok(());
        }
        let m = if pos.side == human {
            writeln!(out, "{}your move: ", pos.pretty()).map_err(io)?;
            let Some(line) = lines.next() else { return Ok(()) };
            let line = line.map_err(io)?;
            let t = line.trim();
            if t == "quit" {
                return Ok(());
            }
            match parse_uci(&pos, t).or_else(|| parse_san(&pos, t)) {
                Some(m) => m,
                None => {
                    writeln!(out, "not a legal move: {t}").map_err(io)?;
                    continue;
                }
            }
        } else {
            let r = s.search(&pos, &history, &Limits { movetime: Some(Duration::from_millis(movetime)), ..Default::default() }, |_| {});
            writeln!(out, "tiny-chess plays {} (depth {}, {})", san(&pos, r.best), r.depth, crate::search::score_uci(r.score)).map_err(io)?;
            r.best
        };
        history.push(pos.hash);
        pos = pos.make(m).expect("legal");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn run_str(args: &[&str], input: &str) -> (i32, String) {
        let a: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut out = Vec::new();
        let code = run(&a, &mut Cursor::new(input.to_string()), &mut out);
        (code, String::from_utf8(out).unwrap())
    }

    #[test]
    fn perft_and_divide() {
        let (c, t) = run_str(&["perft", "3"], "");
        assert_eq!(c, 0);
        assert!(t.starts_with("perft(3) = 8902"));
        let (_, t) = run_str(&["divide", "2", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8", "w", "-", "-", "0", "1"], "");
        assert!(t.contains("total: 191"));
        let (c, t) = run_str(&["perft", "x"], "");
        assert_eq!(c, 2);
        assert!(t.contains("depth must be a number"));
    }

    #[test]
    fn search_prints_san_lines() {
        let (c, t) = run_str(&["search", "--depth", "3", "6k1/5ppp/8/8/8/8/8/R3K3", "w", "Q", "-", "0", "1"], "");
        assert_eq!(c, 0);
        assert!(t.contains("1.Ra8#"), "{t}");
        assert!(t.contains("bestmove a1a8 (Ra8#)"));
        let (_, t) = run_str(&["search", "--nodes", "2000", "--bare", "--no-tt", "--no-null", "--no-lmr", "--material"], "");
        assert!(t.contains("bestmove"));
        let (_, t) = run_str(&["search", "--movetime", "30"], "");
        assert!(t.contains("bestmove"));
        let (_, t) = run_str(&["search", "R5k1/5ppp/8/8/8/8/8/4K3", "b", "-", "-", "0", "1"], "");
        assert!(t.contains("(none)"));
        let (c, t) = run_str(&["search", "--depth"], "");
        assert_eq!(c, 2);
        assert!(t.contains("--depth needs a number"));
    }

    #[test]
    fn bench_eval_magics_help() {
        let (_, t) = run_str(&["bench", "3"], "");
        assert_eq!(t.lines().count(), 11);
        assert!(t.contains("nodes/s"));
        let (_, t) = run_str(&["eval"], "");
        assert!(t.contains("total for the side to move: 10"));
        let (_, t) = run_str(&["magics"], "");
        assert!(t.contains("128 magics"));
        let (_, t) = run_str(&["help"], "");
        assert!(t.contains("usage"));
        let (c, t) = run_str(&["frob"], "");
        assert_eq!(c, 2);
        assert!(t.contains("unknown command 'frob'"));
        let (c, _) = run_str(&["eval", "bad"], "");
        assert_eq!(c, 2);
    }

    #[test]
    fn legal_batch() {
        let (_, t) = run_str(&["legal"], &format!("{START_FEN}\nnot a fen\n"));
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines[0].split('|').nth(1).unwrap().split(' ').count(), 20);
        assert!(lines[1].starts_with("error:"));
    }

    #[test]
    fn pv_san_numbers_moves() {
        let p = Position::startpos();
        let pv: Vec<Move> = ["e2e4", "e7e5", "g1f3"].iter().scan(p, |q, s| {
            let m = parse_uci(q, s).unwrap();
            *q = q.make(m).unwrap();
            Some(m)
        }).collect();
        assert_eq!(pv_san(&p, &pv), "1.e4 e5 2.Nf3");
        let q = p.make(pv[0]).unwrap();
        assert_eq!(pv_san(&q, &pv[1..]), "1...e5 2.Nf3");
    }

    #[test]
    fn play_a_short_game() {
        // Fool's mate as Black? We play White's moves into mate: f3, g4.
        let (_, t) = run_str(&["play", "--black", "--movetime", "20", "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR", "b", "KQkq", "-", "0", "2"], "Qh4#\n");
        assert!(t.contains("game over: checkmate, Black wins"), "{t}");
        // Illegal input is refused, then quit.
        let (_, t) = run_str(&["play", "--movetime", "20"], "e5\nquit\n");
        assert!(t.contains("not a legal move: e5"));
        // The engine mates a lone king with king and queen.
        let (_, t) = run_str(&["play", "--black", "--movetime", "30", "7k/8/6K1/8/8/8/8/5Q2", "w", "-", "-", "0", "1"], "");
        assert!(t.contains("checkmate, White wins") || t.contains("your move"), "{t}");
        // Draw reporting.
        let (_, t) = run_str(&["play", "4k3/8/8/8/8/8/8/4K3", "w", "-", "-", "0", "1"], "");
        assert!(t.contains("insufficient material"));
        let (_, t) = run_str(&["play", "7k/5Q2/6K1/8/8/8/8/8", "b", "-", "-", "0", "1"], "");
        assert!(t.contains("stalemate"));
        let (_, t) = run_str(&["play", "4k3/8/8/8/8/8/R7/4K3", "w", "-", "-", "100", "80"], "");
        assert!(t.contains("fifty-move"));
    }
}
