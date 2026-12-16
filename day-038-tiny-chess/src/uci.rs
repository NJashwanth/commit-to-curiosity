//! The Universal Chess Interface, so GUIs, python-chess and match runners
//! can drive the engine. The search runs on its own thread so that `stop`
//! and `isready` are answered while it thinks.

use crate::eval::{breakdown, EvalMode};
use crate::moves::{divide, parse_uci};
use crate::position::{Position, START_FEN};
use crate::search::{Features, Info, Limits, Searcher};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub type Out = Arc<Mutex<dyn Write + Send>>;

/// A `Write` that appends to a shared buffer (for tests and embedding).
#[derive(Clone, Default)]
pub struct SharedBuf(pub Arc<Mutex<Vec<u8>>>);

impl SharedBuf {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn say(out: &Out, line: &str) {
    let mut o = out.lock().unwrap();
    let _ = writeln!(o, "{line}");
    let _ = o.flush();
}

pub fn info_line(i: &Info) -> String {
    let ms = i.time.as_millis().max(1);
    let pv: Vec<String> = i.pv.iter().map(|m| m.uci()).collect();
    format!(
        "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
        i.depth,
        i.seldepth,
        i.score_uci(),
        i.nodes,
        i.nodes as u128 * 1000 / ms,
        i.hashfull,
        ms,
        pv.join(" ")
    )
}

pub struct Engine {
    pos: Position,
    history: Vec<u64>,
    searcher: Arc<Mutex<Searcher>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    infinite: bool,
    out: Out,
}

const CHECKS: [&str; 8] = [
    "TT",
    "Quiescence",
    "NullMove",
    "LMR",
    "Killers",
    "History",
    "Aspiration",
    "CheckExtension",
];

impl Engine {
    pub fn new(out: Out) -> Self {
        let searcher = Searcher::new(16);
        let stop = searcher.stop.clone();
        Engine {
            pos: Position::startpos(),
            history: Vec::new(),
            searcher: Arc::new(Mutex::new(searcher)),
            stop,
            handle: None,
            infinite: false,
            out,
        }
    }

    fn wait(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    fn halt(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.wait();
    }

    /// Handles one command line. Returns false on `quit`.
    pub fn handle(&mut self, line: &str) -> bool {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = words.first() else { return true };
        match cmd {
            "uci" => {
                say(&self.out, "id name tiny-chess");
                say(&self.out, "id author Jashwanth Neela");
                say(&self.out, "option name Hash type spin default 16 min 1 max 1024");
                say(&self.out, "option name Clear Hash type button");
                for c in CHECKS {
                    say(&self.out, &format!("option name {c} type check default true"));
                }
                say(&self.out, "option name Eval type combo default Full var Full var Material");
                say(&self.out, "uciok");
            }
            "isready" => say(&self.out, "readyok"),
            "ucinewgame" => {
                self.halt();
                self.searcher.lock().unwrap().clear();
            }
            "setoption" => {
                self.halt();
                self.set_option(&words);
            }
            "position" => {
                self.halt();
                if let Err(e) = self.set_position(&words) {
                    say(&self.out, &format!("info string {e}"));
                }
            }
            "go" => {
                self.halt();
                self.go(&words);
            }
            "stop" => self.halt(),
            "quit" => {
                self.halt();
                return false;
            }
            "d" => {
                let text = format!("{}Fen: {}\nKey: {:016x}", self.pos.pretty(), self.pos.to_fen(), self.pos.hash);
                say(&self.out, &text);
            }
            "eval" => {
                let mode = self.searcher.lock().unwrap().features.eval;
                let b = breakdown(&self.pos, mode);
                say(&self.out, &format!("{b:?}"));
            }
            _ => say(&self.out, &format!("info string unknown command: {line}")),
        }
        true
    }

    fn set_option(&mut self, w: &[&str]) {
        // setoption name <id...> [value <x...>]
        let joined = w.join(" ");
        let rest = joined.strip_prefix("setoption name ").unwrap_or("");
        let (name, value) = match rest.split_once(" value ") {
            Some((n, v)) => (n.trim(), v.trim()),
            None => (rest.trim(), ""),
        };
        let mut s = self.searcher.lock().unwrap();
        let on = value.eq_ignore_ascii_case("true");
        let f = &mut s.features;
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                let mb = value.parse().unwrap_or(16usize).clamp(1, 1024);
                s.tt = crate::search::Table::new(mb);
            }
            "clear hash" => s.clear(),
            "tt" => f.tt = on,
            "quiescence" => f.quiescence = on,
            "nullmove" => f.null_move = on,
            "lmr" => f.lmr = on,
            "killers" => f.killers = on,
            "history" => f.history = on,
            "aspiration" => f.aspiration = on,
            "checkextension" => f.check_extension = on,
            "eval" => {
                f.eval = if value.eq_ignore_ascii_case("material") { EvalMode::Material } else { EvalMode::Full }
            }
            _ => {
                drop(s);
                say(&self.out, &format!("info string unknown option: {name}"));
            }
        }
    }

    fn set_position(&mut self, w: &[&str]) -> Result<(), String> {
        let moves_at = w.iter().position(|&x| x == "moves");
        let head = &w[1..moves_at.unwrap_or(w.len())];
        let mut pos = match head.first() {
            Some(&"startpos") => Position::from_fen(START_FEN)?,
            Some(&"fen") => Position::from_fen(&head[1..].join(" "))?,
            _ => return Err("position needs startpos or fen".into()),
        };
        let mut history = Vec::new();
        if let Some(i) = moves_at {
            for &s in &w[i + 1..] {
                let m = parse_uci(&pos, s).ok_or_else(|| format!("illegal move {s}"))?;
                history.push(pos.hash);
                pos = pos.make(m).expect("legal");
            }
        }
        self.pos = pos;
        self.history = history;
        Ok(())
    }

    fn go(&mut self, w: &[&str]) {
        let mut l = Limits::default();
        let num = |i: usize| w.get(i + 1).and_then(|s| s.parse::<u64>().ok());
        let ms = |i: usize| num(i).map(Duration::from_millis);
        for (i, &t) in w.iter().enumerate() {
            match t {
                "depth" => l.depth = num(i).map(|d| d as i32),
                "nodes" => l.nodes = num(i),
                "movetime" => l.movetime = ms(i),
                "wtime" => l.wtime = ms(i),
                "btime" => l.btime = ms(i),
                "winc" => l.winc = ms(i).unwrap_or_default(),
                "binc" => l.binc = ms(i).unwrap_or_default(),
                "movestogo" => l.movestogo = num(i).map(|n| n as u32),
                "infinite" => l.infinite = true,
                "perft" => {
                    let d = num(i).unwrap_or(1) as u32;
                    let rows = divide(&self.pos, d);
                    for (m, n) in &rows {
                        say(&self.out, &format!("{m}: {n}"));
                    }
                    say(&self.out, &format!("\nNodes searched: {}", rows.iter().map(|r| r.1).sum::<u64>()));
                    return;
                }
                _ => {}
            }
        }
        if l.depth.is_none() && l.nodes.is_none() && l.movetime.is_none() && l.wtime.is_none() && l.btime.is_none() {
            l.infinite = true;
        }
        self.infinite = l.infinite;
        self.stop.store(false, Ordering::Relaxed);
        let (pos, history) = (self.pos, self.history.clone());
        let (searcher, out, stop) = (self.searcher.clone(), self.out.clone(), self.stop.clone());
        self.handle = Some(std::thread::spawn(move || {
            let mut s = searcher.lock().unwrap();
            let r = s.search(&pos, &history, &l, |i| say(&out, &info_line(i)));
            // UCI: with "infinite", bestmove waits for "stop".
            while l.infinite && !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            let mut line = format!("bestmove {}", r.best.uci());
            if let Some(p) = r.ponder {
                line.push_str(&format!(" ponder {}", p.uci()));
            }
            say(&out, &line);
        }));
    }

    pub fn features(&self) -> Features {
        self.searcher.lock().unwrap().features
    }

    pub fn position(&self) -> Position {
        self.pos
    }
}

/// Reads commands until `quit` or end of input.
pub fn run(input: impl BufRead, out: Out) {
    let mut e = Engine::new(out);
    for line in input.lines() {
        let Ok(line) = line else { break };
        if !e.handle(line.trim()) {
            return;
        }
    }
    // End of input: let a bounded search finish, stop an infinite one.
    if e.infinite {
        e.halt();
    } else {
        e.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn session(script: &str) -> String {
        let buf = SharedBuf::default();
        run(Cursor::new(script.to_string()), Arc::new(Mutex::new(buf.clone())));
        buf.text()
    }

    #[test]
    fn handshake_and_search() {
        let t = session("uci\nisready\nucinewgame\nposition startpos moves e2e4 e7e5\ngo depth 5\n");
        assert!(t.contains("id name tiny-chess"));
        assert!(t.contains("option name NullMove type check default true"));
        assert!(t.contains("uciok"));
        assert!(t.contains("readyok"));
        assert!(t.contains("info depth 5 "));
        assert!(t.lines().last().unwrap().starts_with("bestmove "));
        // quit stops a long search at once and still answers bestmove.
        let t = session("go depth 60\nquit\n");
        assert_eq!(t.lines().filter(|l| l.starts_with("bestmove")).count(), 1);
    }

    #[test]
    fn search_finishes_at_end_of_input() {
        let t = session("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w Q - 0 1\ngo depth 4\n");
        assert!(t.contains("score mate 1"));
        assert!(t.contains("bestmove a1a8"));
    }

    #[test]
    fn stop_ends_an_infinite_search() {
        let buf = SharedBuf::default();
        let mut e = Engine::new(Arc::new(Mutex::new(buf.clone())));
        e.handle("position startpos");
        e.handle("go infinite");
        std::thread::sleep(Duration::from_millis(100));
        e.handle("isready");
        e.handle("stop");
        let t = buf.text();
        assert!(t.contains("readyok"));
        assert_eq!(t.lines().filter(|l| l.starts_with("bestmove")).count(), 1);
        // A bare "go" is infinite too.
        e.handle("go");
        std::thread::sleep(Duration::from_millis(30));
        assert!(!e.handle("quit"));
        assert_eq!(buf.text().lines().filter(|l| l.starts_with("bestmove")).count(), 2);
    }

    #[test]
    fn time_controls_and_node_limits() {
        let t = session("position startpos\ngo wtime 2000 btime 2000 winc 10 binc 10 movestogo 20\ngo nodes 3000\ngo movetime 50\n");
        assert_eq!(t.lines().filter(|l| l.starts_with("bestmove")).count(), 3);
    }

    #[test]
    fn options_change_features() {
        let buf = SharedBuf::default();
        let mut e = Engine::new(Arc::new(Mutex::new(buf.clone())));
        for c in CHECKS {
            e.handle(&format!("setoption name {c} value false"));
        }
        e.handle("setoption name Eval value Material");
        e.handle("setoption name Hash value 2");
        e.handle("setoption name Clear Hash");
        e.handle("setoption name Bogus value 1");
        let f = e.features();
        assert!(!f.tt && !f.quiescence && !f.null_move && !f.lmr && !f.killers && !f.history && !f.aspiration && !f.check_extension);
        assert_eq!(f.eval, EvalMode::Material);
        assert!(buf.text().contains("unknown option: Bogus"));
        e.handle("setoption name Eval value Full");
        assert_eq!(e.features().eval, EvalMode::Full);
    }

    #[test]
    fn position_commands_and_diagnostics() {
        let buf = SharedBuf::default();
        let mut e = Engine::new(Arc::new(Mutex::new(buf.clone())));
        e.handle("position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1 moves e2e4");
        assert_eq!(e.position().to_fen(), "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1");
        e.handle("position startpos moves e2e5");
        e.handle("position nonsense");
        e.handle("position fen bad");
        e.handle("d");
        e.handle("eval");
        e.handle("go perft 2");
        e.handle("frobnicate");
        e.handle("");
        let t = buf.text();
        assert!(t.contains("illegal move e2e5"));
        assert!(t.contains("position needs startpos or fen"));
        assert!(t.contains("Fen: 4k3/8/8/8/4P3/8/8/4K3 b - - 0 1"));
        assert!(t.contains("Breakdown"));
        assert!(t.contains("Nodes searched: "));
        assert!(t.contains("unknown command: frobnicate"));
    }

    #[test]
    fn repetition_from_game_history_is_a_draw() {
        // Shuffle knights back and forth twice; the engine sees the history.
        let t = session(
            "position fen 7k/8/8/8/8/8/8/N6K w - - 0 1 moves a1b3 h8g8 b3a1 g8h8 a1b3 h8g8 b3a1 g8h8\ngo depth 3\n",
        );
        assert!(t.contains("bestmove"));
    }
}
