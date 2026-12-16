//! Alpha-beta search.
//!
//! Iterative deepening drives a principal variation search (negamax with a
//! zero window for every move after the first). Around it sit the usual
//! tools, each one switchable for ablation runs: a transposition table,
//! quiescence search over captures, move ordering (hash move, MVV-LVA
//! captures, killer moves, a history table), null-move pruning, late move
//! reductions, check extensions and aspiration windows.

use crate::bitboard::*;
use crate::eval::{evaluate, EvalMode, SEE_VALUE};
use crate::moves::{generate, Move, MoveList};
use crate::position::Position;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const INF: i32 = 32_000;
pub const MATE: i32 = 30_000;
pub const MAX_PLY: usize = 128;
const MATE_BOUND: i32 = MATE - MAX_PLY as i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub tt: bool,
    pub quiescence: bool,
    pub null_move: bool,
    pub lmr: bool,
    pub killers: bool,
    pub history: bool,
    pub aspiration: bool,
    pub check_extension: bool,
    pub eval: EvalMode,
}

impl Default for Features {
    fn default() -> Self {
        Features {
            tt: true,
            quiescence: true,
            null_move: true,
            lmr: true,
            killers: true,
            history: true,
            aspiration: true,
            check_extension: true,
            eval: EvalMode::Full,
        }
    }
}

impl Features {
    /// Plain alpha-beta: no table, no pruning tricks, no move ordering
    /// beyond captures first.
    pub fn bare() -> Self {
        Features {
            tt: false,
            quiescence: true,
            null_move: false,
            lmr: false,
            killers: false,
            history: false,
            aspiration: false,
            check_extension: false,
            eval: EvalMode::Full,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub movetime: Option<Duration>,
    pub wtime: Option<Duration>,
    pub btime: Option<Duration>,
    pub winc: Duration,
    pub binc: Duration,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub depth: i32,
    pub seldepth: i32,
    pub score: i32,
    pub nodes: u64,
    pub time: Duration,
    pub pv: Vec<Move>,
    pub hashfull: u32,
}

impl Info {
    /// The score in UCI form: "cp 35" or "mate 3" (moves, not plies).
    pub fn score_uci(&self) -> String {
        score_uci(self.score)
    }
}

pub fn score_uci(s: i32) -> String {
    if s >= MATE_BOUND {
        format!("mate {}", (MATE - s + 1) / 2)
    } else if s <= -MATE_BOUND {
        format!("mate -{}", (MATE + s) / 2)
    } else {
        format!("cp {s}")
    }
}

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub best: Move,
    pub ponder: Option<Move>,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub time: Duration,
    pub pv: Vec<Move>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    mv: Move,
    score: i16,
    depth: i8,
    bound: Bound,
    age: u8,
}

const EMPTY: Entry = Entry {
    key: 0,
    mv: Move::NULL,
    score: 0,
    depth: -1,
    bound: Bound::Upper,
    age: 0,
};

/// A transposition table of single entries, replaced when the new search
/// is deeper, the slot is stale, or the new result is exact.
pub struct Table {
    entries: Vec<Entry>,
    age: u8,
}

impl Table {
    pub fn new(mb: usize) -> Self {
        let n = (mb.max(1) * 1024 * 1024 / std::mem::size_of::<Entry>()).next_power_of_two() / 2;
        Table {
            entries: vec![EMPTY; n.max(1024)],
            age: 0,
        }
    }
    pub fn clear(&mut self) {
        self.entries.fill(EMPTY);
        self.age = 0;
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    fn index(&self, key: u64) -> usize {
        (key as usize) & (self.entries.len() - 1)
    }
    #[inline]
    fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.entries[self.index(key)];
        if e.key == key && e.depth >= 0 { Some(e) } else { None }
    }
    #[inline]
    fn store(&mut self, key: u64, mv: Move, score: i32, depth: i32, bound: Bound) {
        let i = self.index(key);
        let e = &mut self.entries[i];
        if e.key != key || depth >= e.depth as i32 || e.age != self.age || bound == Bound::Exact {
            // Keep the old move when the new result has none.
            let mv = if mv.is_null() && e.key == key { e.mv } else { mv };
            *e = Entry {
                key,
                mv,
                score: score as i16,
                depth: depth.clamp(0, 127) as i8,
                bound,
                age: self.age,
            };
        }
    }
    /// Permille of the first thousand slots used in this search, as UCI wants.
    pub fn hashfull(&self) -> u32 {
        let n = self.entries.len().min(1000);
        let used = self.entries[..n]
            .iter()
            .filter(|e| e.depth >= 0 && e.age == self.age)
            .count();
        (used * 1000 / n) as u32
    }
}

/// Mate scores are stored relative to the node, not the root.
fn to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

pub struct Searcher {
    pub tt: Table,
    pub features: Features,
    pub stop: Arc<AtomicBool>,
    killers: [[Move; 2]; MAX_PLY],
    history: Box<[[[i32; 64]; 64]; 2]>,
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    /// Hashes of the game so far plus the current search path.
    path: Vec<u64>,
    nodes: u64,
    seldepth: usize,
    start: Instant,
    hard_deadline: Option<Instant>,
    node_limit: Option<u64>,
    stopped: bool,
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Self {
        Searcher {
            tt: Table::new(hash_mb),
            features: Features::default(),
            stop: Arc::new(AtomicBool::new(false)),
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: Box::new([[[0; 64]; 64]; 2]),
            pv: Box::new([[Move::NULL; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            path: Vec::with_capacity(1024),
            nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            hard_deadline: None,
            node_limit: None,
            stopped: false,
        }
    }

    /// Forgets everything learned (a new game).
    pub fn clear(&mut self) {
        self.tt.clear();
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                row.fill(0);
            }
        }
    }

    fn eval(&self, pos: &Position) -> i32 {
        evaluate(pos, self.features.eval)
    }

    /// Plans how long to think: a soft limit after which no new iteration
    /// starts, and a hard limit that aborts the search.
    fn budget(&self, side: usize, limits: &Limits) -> (Option<Duration>, Option<Duration>) {
        if limits.infinite {
            return (None, None);
        }
        if let Some(t) = limits.movetime {
            return (Some(t), Some(t));
        }
        let (time, inc) = if side == WHITE {
            (limits.wtime, limits.winc)
        } else {
            (limits.btime, limits.binc)
        };
        match time {
            None => (None, None),
            Some(t) => {
                let overhead = Duration::from_millis(30);
                let mtg = limits.movestogo.unwrap_or(30).clamp(1, 50);
                let ideal = t / mtg + inc * 3 / 4;
                let cap = t.saturating_sub(overhead).max(Duration::from_millis(1));
                let soft = (ideal / 2).min(cap);
                let hard = (ideal * 3).min(cap / 2 + inc / 2).min(cap).max(soft);
                (Some(soft), Some(hard))
            }
        }
    }

    /// Searches `pos`, whose game history (hashes of earlier positions, oldest
    /// first, not including `pos`) is `history`, calling `on_info` after each
    /// completed iteration.
    pub fn search(
        &mut self,
        pos: &Position,
        history: &[u64],
        limits: &Limits,
        mut on_info: impl FnMut(&Info),
    ) -> SearchResult {
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.tt.age = self.tt.age.wrapping_add(1);
        self.node_limit = limits.nodes;
        let (soft, hard) = self.budget(pos.side, limits);
        self.hard_deadline = hard.map(|h| self.start + h);
        self.path.clear();
        self.path.extend_from_slice(history);
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for h in row.iter_mut() {
                    *h /= 8;
                }
            }
        }

        let legal: Vec<Move> = crate::moves::legal_moves(pos);
        let mut result = SearchResult {
            best: legal.first().copied().unwrap_or(Move::NULL),
            ..Default::default()
        };
        if legal.is_empty() {
            result.score = if pos.in_check() { -MATE } else { 0 };
            return result;
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        let mut score: i32 = 0;
        for depth in 1..=max_depth {
            self.seldepth = 0;
            let s = if self.features.aspiration && depth >= 5 && score.abs() < MATE_BOUND {
                self.aspiration(pos, depth, score)
            } else {
                self.negamax(pos, depth, -INF, INF, 0, true)
            };
            // An aborted iteration still counts if some root move was fully
            // searched and beat the window: the PV table holds it.
            if self.stopped && depth > 1 {
                if self.pv_len[0] > 0 && !self.pv[0][0].is_null() {
                    result.best = self.pv[0][0];
                    result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                    result.ponder = result.pv.get(1).copied();
                }
                break;
            }
            score = s;
            result.score = s;
            result.depth = depth;
            result.pv = self.pv[0][..self.pv_len[0]].to_vec();
            if let Some(&m) = result.pv.first() {
                result.best = m;
            }
            result.ponder = result.pv.get(1).copied();
            let info = Info {
                depth,
                seldepth: self.seldepth as i32,
                score: s,
                nodes: self.nodes,
                time: self.start.elapsed(),
                pv: result.pv.clone(),
                hashfull: self.tt.hashfull(),
            };
            on_info(&info);
            if let Some(soft) = soft {
                if self.start.elapsed() >= soft {
                    break;
                }
            }
            if let Some(n) = self.node_limit {
                if self.nodes >= n {
                    break;
                }
            }
            // A found mate will not get shorter by searching deeper than it.
            if s.abs() >= MATE_BOUND && limits.depth.is_none() && (MATE - s.abs()) < depth {
                break;
            }
        }
        result.nodes = self.nodes;
        result.time = self.start.elapsed();
        result
    }

    fn aspiration(&mut self, pos: &Position, depth: i32, prev: i32) -> i32 {
        let mut delta = 25;
        let (mut alpha, mut beta) = (prev - delta, prev + delta);
        loop {
            let s = self.negamax(pos, depth, alpha, beta, 0, true);
            if self.stopped {
                return s;
            }
            if s <= alpha {
                alpha = (alpha - delta).max(-INF);
            } else if s >= beta {
                beta = (beta + delta).min(INF);
            } else {
                return s;
            }
            delta *= 2;
            if delta > 1000 {
                alpha = -INF;
                beta = INF;
            }
        }
    }

    #[inline]
    fn check_time(&mut self) {
        if self.nodes & 1023 == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.stopped = true;
            }
            if let Some(d) = self.hard_deadline {
                if Instant::now() >= d {
                    self.stopped = true;
                }
            }
        }
        if let Some(n) = self.node_limit {
            if self.nodes >= n {
                self.stopped = true;
            }
        }
    }

    fn is_repetition(&self, pos: &Position) -> bool {
        // Only positions since the last capture or pawn move can repeat,
        // and only those with the same side to move (every second one).
        let n = self.path.len();
        let back = (pos.halfmove as usize).min(n);
        let mut i = 2;
        while i <= back {
            if self.path[n - i] == pos.hash {
                return true;
            }
            i += 2;
        }
        false
    }

    /// Orders moves in place: hash move, then captures by most valuable
    /// victim / least valuable attacker, promotions, killers, then history.
    fn score_moves(&self, pos: &Position, list: &MoveList, tt_move: Move, ply: usize) -> [i32; 256] {
        let mut scores = [0i32; 256];
        for (i, m) in list.iter().enumerate() {
            scores[i] = if m == tt_move {
                3_000_000
            } else if m.is_capture() || m.promotion().is_some() {
                // En passant and quiet promotions have no piece on `to`.
                let victim = victim_kind(pos, m);
                let attacker = pos.board[m.from()] as usize % 6;
                let promo = m.promotion().map(|k| SEE_VALUE[k]).unwrap_or(0);
                2_000_000 + 10 * SEE_VALUE[victim] - SEE_VALUE[attacker] / 10 + promo
            } else if self.features.killers && (m == self.killers[ply][0]) {
                1_000_001
            } else if self.features.killers && (m == self.killers[ply][1]) {
                1_000_000
            } else if self.features.history {
                self.history[pos.side][m.from()][m.to()]
            } else {
                0
            };
        }
        scores
    }

    fn negamax(&mut self, pos: &Position, mut depth: i32, mut alpha: i32, beta: i32, ply: usize, allow_null: bool) -> i32 {
        self.pv_len[ply] = 0;
        let in_check = pos.in_check();
        if in_check && self.features.check_extension {
            depth += 1;
        }
        if depth <= 0 {
            return if self.features.quiescence {
                self.quiesce(pos, alpha, beta, ply)
            } else {
                self.nodes += 1;
                self.eval(pos)
            };
        }
        self.nodes += 1;
        self.check_time();
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        let root = ply == 0;
        if !root {
            if pos.halfmove >= 100 || pos.insufficient_material() || self.is_repetition(pos) {
                return 0;
            }
            if ply >= MAX_PLY - 1 {
                return self.eval(pos);
            }
            // Mate distance pruning: no line from here beats a mate already found.
            let alpha2 = alpha.max(-MATE + ply as i32);
            let beta2 = beta.min(MATE - ply as i32 - 1);
            if alpha2 >= beta2 {
                return alpha2;
            }
        }

        let pv_node = beta - alpha > 1;
        let mut tt_move = Move::NULL;
        if self.features.tt {
            if let Some(e) = self.tt.probe(pos.hash) {
                tt_move = e.mv;
                if !pv_node && e.depth as i32 >= depth {
                    let s = from_tt(e.score as i32, ply);
                    let cut = match e.bound {
                        Bound::Exact => true,
                        Bound::Lower => s >= beta,
                        Bound::Upper => s <= alpha,
                    };
                    if cut {
                        return s;
                    }
                }
            }
        }

        // Null move: if passing still beats beta, a real move will too.
        if self.features.null_move
            && allow_null
            && !pv_node
            && !in_check
            && depth >= 3
            && pos.non_pawn_material(pos.side)
            && self.eval(pos) >= beta
        {
            let r = 2 + depth / 4;
            let null = pos.make_null();
            self.path.push(pos.hash);
            let s = -self.negamax(&null, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
            self.path.pop();
            if self.stopped {
                return 0;
            }
            if s >= beta {
                return if s >= MATE_BOUND { beta } else { s };
            }
        }

        let mut list = MoveList::new();
        generate(pos, &mut list, false);
        let mut scores = self.score_moves(pos, &list, tt_move, ply);
        let original_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut searched = 0;
        self.path.push(pos.hash);

        for i in 0..list.len {
            // Selection sort: bring the best remaining move to slot i.
            let mut bi = i;
            for j in i + 1..list.len {
                if scores[j] > scores[bi] {
                    bi = j;
                }
            }
            list.moves.swap(i, bi);
            scores.swap(i, bi);
            let m = list.moves[i];
            let Some(next) = pos.make(m) else { continue };
            searched += 1;
            let quiet = !m.is_capture() && m.promotion().is_none();
            let gives_check = next.in_check();

            let mut s;
            if searched == 1 {
                s = -self.negamax(&next, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                // Late move reductions for quiet moves ordered late.
                let mut r = 0;
                if self.features.lmr && depth >= 3 && searched > 3 && quiet && !in_check && !gives_check {
                    r = lmr_reduction(depth, searched);
                    if pv_node {
                        r -= 1;
                    }
                    r = r.clamp(0, depth - 2);
                }
                s = -self.negamax(&next, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && r > 0 {
                    s = -self.negamax(&next, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&next, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            if self.stopped {
                self.path.pop();
                // At the root, a move that already raised alpha is kept.
                return if root && best_move.is_null() { 0 } else { best_score.max(-INF + 1) };
            }
            if s > best_score {
                best_score = s;
                best_move = m;
                if s > alpha {
                    alpha = s;
                    self.pv[ply][0] = m;
                    let child_len = self.pv_len[ply + 1];
                    for k in 0..child_len {
                        self.pv[ply][k + 1] = self.pv[ply + 1][k];
                    }
                    self.pv_len[ply] = child_len + 1;
                    if s >= beta {
                        if quiet {
                            if self.features.killers && self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            if self.features.history {
                                let h = &mut self.history[pos.side][m.from()][m.to()];
                                *h = (*h + depth * depth).min(900_000);
                            }
                        }
                        break;
                    }
                }
            }
        }
        self.path.pop();

        if searched == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if self.features.tt {
            let bound = if best_score >= beta {
                Bound::Lower
            } else if best_score > original_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.tt.store(pos.hash, best_move, to_tt(best_score, ply), depth, bound);
        }
        best_score
    }

    /// Searches captures until the position is quiet, so that the static
    /// evaluation is never taken in the middle of an exchange.
    fn quiesce(&mut self, pos: &Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.check_time();
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        self.pv_len[ply] = 0;
        let stand = self.eval(pos);
        if ply >= MAX_PLY - 1 {
            return stand;
        }
        if stand >= beta {
            return stand;
        }
        if stand > alpha {
            alpha = stand;
        }
        let mut list = MoveList::new();
        generate(pos, &mut list, true);
        let mut scores = self.score_moves(pos, &list, Move::NULL, ply);
        let mut best = stand;
        for i in 0..list.len {
            let mut bi = i;
            for j in i + 1..list.len {
                if scores[j] > scores[bi] {
                    bi = j;
                }
            }
            list.moves.swap(i, bi);
            scores.swap(i, bi);
            let m = list.moves[i];
            // Delta pruning: even winning this piece cannot reach alpha.
            if m.promotion().is_none() {
                if stand + SEE_VALUE[victim_kind(pos, m)] + 200 < alpha {
                    continue;
                }
            }
            let Some(next) = pos.make(m) else { continue };
            let s = -self.quiesce(&next, -beta, -alpha, ply + 1);
            if self.stopped {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    alpha = s;
                    if s >= beta {
                        break;
                    }
                }
            }
        }
        best
    }
}

#[inline]
fn victim_kind(pos: &Position, m: Move) -> usize {
    let p = pos.board[m.to()];
    if p == crate::position::NO_PIECE { PAWN } else { p as usize % 6 }
}

fn lmr_reduction(depth: i32, searched: usize) -> i32 {
    let d = (depth as f64).ln();
    let m = (searched as f64).ln();
    (0.75 + d * m / 2.25) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn best(fen: &str, depth: i32, f: Features) -> SearchResult {
        let p = Position::from_fen(fen).unwrap();
        let mut s = Searcher::new(16);
        s.features = f;
        s.search(&p, &[], &Limits { depth: Some(depth), ..Default::default() }, |_| {})
    }

    #[test]
    fn finds_back_rank_mate_in_one() {
        let r = best("6k1/5ppp/8/8/8/8/8/R3K3 w Q - 0 1", 3, Features::default());
        assert_eq!(r.best.uci(), "a1a8");
        assert_eq!(score_uci(r.score), "mate 1");
    }

    #[test]
    fn finds_mate_in_two_with_every_feature_set() {
        let mate2 = "6k1/pp4p1/2p5/2bp4/8/P5Pb/1P3rrP/2BRRN1K b - - 0 1";
        for f in [Features::default(), Features::bare()] {
            let r = best(mate2, 5, f);
            assert_eq!(score_uci(r.score), "mate 2", "{:?}", r.pv);
            assert_eq!(r.best.uci(), "g2g1");
        }
    }

    #[test]
    fn wins_material_with_a_fork() {
        // Nc7+ forks king and rook.
        let r = best("r3k3/7p/8/1N6/8/8/P7/4K3 w - - 0 1", 4, Features::default());
        assert_eq!(r.best.uci(), "b5c7");
        assert!(r.score > 200, "{}", r.score);
    }

    #[test]
    fn avoids_stalemate_and_sees_draws() {
        // Black to move has only stalemate-ish moves; result must be legal.
        let p = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut s = Searcher::new(1);
        let r = s.search(&p, &[], &Limits { depth: Some(3), ..Default::default() }, |_| {});
        assert!(r.best.is_null());
        assert_eq!(r.score, 0);
        // Checkmated side reports a mate score with no move.
        let p = Position::from_fen("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        let r = s.search(&p, &[], &Limits { depth: Some(3), ..Default::default() }, |_| {});
        assert_eq!(r.score, -MATE);
    }

    #[test]
    fn repetition_in_history_scores_zero() {
        // Same position three times in the game history: any repeat is a draw.
        let p = Position::from_fen("4k3/8/8/8/8/8/8/4K2R w K - 4 10").unwrap();
        let mut s = Searcher::new(1);
        s.path = vec![0, p.hash, 0, p.hash, 0];
        assert!(s.is_repetition(&p));
        s.path = vec![p.hash];
        assert!(!s.is_repetition(&p));
    }

    #[test]
    fn node_limit_and_stop_flag_end_the_search() {
        let p = Position::startpos();
        let mut s = Searcher::new(4);
        let r = s.search(&p, &[], &Limits { nodes: Some(5_000), ..Default::default() }, |_| {});
        assert!(r.nodes < 7_000, "{}", r.nodes);
        assert!(!r.best.is_null());
        s.stop.store(true, Ordering::Relaxed);
        let r = s.search(&p, &[], &Limits { infinite: true, ..Default::default() }, |_| {});
        assert!(!r.best.is_null());
        s.stop.store(false, Ordering::Relaxed);
        let t = Instant::now();
        let r = s.search(&p, &[], &Limits { movetime: Some(Duration::from_millis(60)), ..Default::default() }, |_| {});
        assert!(t.elapsed() < Duration::from_millis(400));
        assert!(r.depth >= 2);
    }

    #[test]
    fn time_budget_shapes() {
        let s = Searcher::new(1);
        let l = Limits {
            wtime: Some(Duration::from_secs(60)),
            btime: Some(Duration::from_secs(1)),
            winc: Duration::from_secs(1),
            ..Default::default()
        };
        let (soft, hard) = s.budget(WHITE, &l);
        assert!(soft.unwrap() > Duration::from_millis(800));
        assert!(hard.unwrap() >= soft.unwrap());
        let (soft, hard) = s.budget(BLACK, &l);
        assert!(hard.unwrap() < Duration::from_millis(600));
        assert!(soft.unwrap() <= hard.unwrap());
        assert_eq!(s.budget(WHITE, &Limits::default()), (None, None));
        let inf = Limits { infinite: true, wtime: Some(Duration::from_secs(1)), ..Default::default() };
        assert_eq!(s.budget(WHITE, &inf), (None, None));
    }

    #[test]
    fn every_feature_combination_agrees_on_a_tactic() {
        // Win the queen: Bb5+ skewer? Use a simple hanging queen capture.
        let fen = "rnb1kbnr/pppp1ppp/8/4p1q1/4P3/3P4/PPP2PPP/RNBQKBNR w KQkq - 1 3";
        let mut f = Features::default();
        for i in 0..8 {
            f.tt = i & 1 == 0;
            f.null_move = i & 2 == 0;
            f.lmr = i & 4 == 0;
            let r = best(fen, 4, f);
            assert_eq!(r.best.uci(), "c1g5", "{f:?}");
        }
        let mut f = Features::bare();
        f.quiescence = false;
        f.eval = EvalMode::Material;
        assert_eq!(best(fen, 3, f).best.uci(), "c1g5");
    }

    #[test]
    fn info_reports_pv_and_scores() {
        let p = Position::startpos();
        let mut s = Searcher::new(4);
        let mut infos = Vec::new();
        let r = s.search(&p, &[], &Limits { depth: Some(5), ..Default::default() }, |i| infos.push(i.clone()));
        assert_eq!(infos.len(), 5);
        assert_eq!(r.depth, 5);
        assert!(r.pv.len() >= 2);
        assert_eq!(r.ponder, Some(r.pv[1]));
        assert!(infos.last().unwrap().score_uci().starts_with("cp "));
        assert!(s.tt.hashfull() > 0);
        assert!(!s.tt.is_empty() && s.tt.len() >= 1024);
        s.clear();
        assert_eq!(s.tt.hashfull(), 0);
    }

    #[test]
    fn mate_score_conversions() {
        assert_eq!(score_uci(MATE - 1), "mate 1");
        assert_eq!(score_uci(MATE - 3), "mate 2");
        assert_eq!(score_uci(-MATE + 2), "mate -1");
        assert_eq!(score_uci(-MATE + 4), "mate -2");
        assert_eq!(score_uci(17), "cp 17");
        for s in [MATE - 5, -MATE + 7, 100] {
            assert_eq!(from_tt(to_tt(s, 9), 9), s);
        }
    }

    #[test]
    fn lmr_grows_with_depth_and_move_number() {
        assert_eq!(lmr_reduction(3, 1), 0);
        assert!(lmr_reduction(10, 30) > lmr_reduction(4, 5));
    }
}
