//! Moves packed into 16 bits, a fixed-size move list, and the generator.
//!
//! The generator is pseudo-legal: it produces every move that obeys how the
//! pieces move, then `Position::make` rejects the ones that leave the king
//! attacked. Castling checks that the king does not start in, or pass
//! through, an attacked square; the destination is covered by `make`.

use crate::bitboard::*;
use crate::position::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    Quiet,
    DoublePush,
    CastleKing,
    CastleQueen,
    Capture,
    EnPassant,
    Promotion,
    PromotionCapture,
}

/// from (6 bits) | to (6 bits) << 6 | flags (4 bits) << 12.
/// Flags: 0 quiet, 1 double push, 2 O-O, 3 O-O-O, 4 capture, 5 en passant,
/// 8..11 promotion to N, B, R, Q, 12..15 the same with a capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub const fn new(from: usize, to: usize, flags: u16) -> Move {
        Move((from as u16) | ((to as u16) << 6) | (flags << 12))
    }
    #[inline]
    pub const fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }
    #[inline]
    pub fn kind(self) -> MoveKind {
        match self.flags() {
            0 => MoveKind::Quiet,
            1 => MoveKind::DoublePush,
            2 => MoveKind::CastleKing,
            3 => MoveKind::CastleQueen,
            4 => MoveKind::Capture,
            5 => MoveKind::EnPassant,
            8..=11 => MoveKind::Promotion,
            _ => MoveKind::PromotionCapture,
        }
    }
    #[inline]
    pub const fn is_capture(self) -> bool {
        let f = self.flags();
        f == 4 || f == 5 || f >= 12
    }
    #[inline]
    pub fn promotion(self) -> Option<usize> {
        let f = self.flags();
        if f >= 8 { Some(KNIGHT + (f as usize & 3)) } else { None }
    }
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
    pub fn uci(self) -> String {
        if self.is_null() {
            return "0000".into();
        }
        let mut s = format!("{}{}", square_name(self.from()), square_name(self.to()));
        if let Some(k) = self.promotion() {
            s.push(b"pnbrqk"[k] as char);
        }
        s
    }
}

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    pub moves: [Move; MAX_MOVES],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    pub fn new() -> Self {
        MoveList {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }
    #[inline]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    pub fn iter(&self) -> impl Iterator<Item = Move> + '_ {
        self.as_slice().iter().copied()
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[inline]
fn push_targets(list: &mut MoveList, from: usize, mut targets: Bitboard, enemy: Bitboard) {
    while targets != 0 {
        let to = pop_lsb(&mut targets);
        list.push(Move::new(from, to, if enemy & bit(to) != 0 { 4 } else { 0 }));
    }
}

#[inline]
fn push_promotions(list: &mut MoveList, from: usize, to: usize, capture: bool, queen_only: bool) {
    let base = if capture { 12 } else { 8 };
    if queen_only {
        list.push(Move::new(from, to, base + 3));
    } else {
        for k in (0..4).rev() {
            list.push(Move::new(from, to, base + k));
        }
    }
}

/// Generates pseudo-legal moves. With `noisy_only`, only captures and queen
/// promotions (for quiescence search).
pub fn generate(pos: &Position, list: &mut MoveList, noisy_only: bool) {
    let us = pos.side;
    let them = 1 - us;
    let own = pos.occ[us];
    let enemy = pos.occ[them];
    let all = own | enemy;
    let empty = !all;
    let mine = &pos.pieces[us];
    let target_mask = if noisy_only { enemy } else { !own };

    // Pawns
    let pawns = mine[PAWN];
    let up: i32 = if us == WHITE { 8 } else { -8 };
    let shift = |b: Bitboard, d: i32| if d > 0 { b << d } else { b >> -d };
    let promo_from = if us == WHITE { RANK_7 } else { RANK_2 };
    let third = if us == WHITE { RANK_1 << 16 } else { RANK_1 << 40 };

    let normal = pawns & !promo_from;
    let promoting = pawns & promo_from;

    if !noisy_only {
        let single = shift(normal, up) & empty;
        let double = shift(single & third, up) & empty;
        let mut b = single;
        while b != 0 {
            let to = pop_lsb(&mut b);
            list.push(Move::new((to as i32 - up) as usize, to, 0));
        }
        let mut b = double;
        while b != 0 {
            let to = pop_lsb(&mut b);
            list.push(Move::new((to as i32 - 2 * up) as usize, to, 1));
        }
    }
    let mut b = normal;
    while b != 0 {
        let from = pop_lsb(&mut b);
        let mut caps = pawn_attacks(us, from) & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, 4));
        }
        if pos.ep != NO_SQ && pawn_attacks(us, from) & bit(pos.ep as usize) != 0 {
            list.push(Move::new(from, pos.ep as usize, 5));
        }
    }
    let mut b = promoting;
    while b != 0 {
        let from = pop_lsb(&mut b);
        let to = (from as i32 + up) as usize;
        if empty & bit(to) != 0 {
            push_promotions(list, from, to, false, noisy_only);
        }
        let mut caps = pawn_attacks(us, from) & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            push_promotions(list, from, to, true, false);
        }
    }

    // Pieces
    let mut b = mine[KNIGHT];
    while b != 0 {
        let from = pop_lsb(&mut b);
        push_targets(list, from, knight_attacks(from) & target_mask, enemy);
    }
    let mut b = mine[BISHOP] | mine[QUEEN];
    while b != 0 {
        let from = pop_lsb(&mut b);
        push_targets(list, from, bishop_attacks(from, all) & target_mask, enemy);
    }
    let mut b = mine[ROOK] | mine[QUEEN];
    while b != 0 {
        let from = pop_lsb(&mut b);
        push_targets(list, from, rook_attacks(from, all) & target_mask, enemy);
    }
    let ksq = pos.king_sq(us);
    push_targets(list, ksq, king_attacks(ksq) & target_mask, enemy);

    // Castling
    if !noisy_only && pos.castling != 0 {
        let (k_right, q_right, base) = if us == WHITE { (WK, WQ, 0) } else { (BK, BQ, 56) };
        if pos.castling & k_right != 0
            && all & (bit(base + 5) | bit(base + 6)) == 0
            && !pos.attacked_by(base + 4, them, all)
            && !pos.attacked_by(base + 5, them, all)
        {
            list.push(Move::new(base + 4, base + 6, 2));
        }
        if pos.castling & q_right != 0
            && all & (bit(base + 1) | bit(base + 2) | bit(base + 3)) == 0
            && !pos.attacked_by(base + 4, them, all)
            && !pos.attacked_by(base + 3, them, all)
        {
            list.push(Move::new(base + 4, base + 2, 3));
        }
    }
}

/// All legal moves.
pub fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate(pos, &mut list, false);
    list.iter().filter(|&m| pos.make(m).is_some()).collect()
}

/// Finds the legal move whose UCI spelling is `s`.
pub fn parse_uci(pos: &Position, s: &str) -> Option<Move> {
    legal_moves(pos).into_iter().find(|m| m.uci() == s)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ongoing,
    Checkmate,
    Stalemate,
    FiftyMoves,
    Insufficient,
}

/// Game state from the rules alone (repetition needs the game history).
pub fn outcome(pos: &Position) -> Outcome {
    if legal_moves(pos).is_empty() {
        if pos.in_check() { Outcome::Checkmate } else { Outcome::Stalemate }
    } else if pos.halfmove >= 100 {
        Outcome::FiftyMoves
    } else if pos.insufficient_material() {
        Outcome::Insufficient
    } else {
        Outcome::Ongoing
    }
}

/// Standard algebraic notation, with check and mate marks.
pub fn san(pos: &Position, m: Move) -> String {
    let (from, to) = (m.from(), m.to());
    let kind = pos.board[from] as usize % 6;
    let mut s = String::new();
    match m.kind() {
        MoveKind::CastleKing => s.push_str("O-O"),
        MoveKind::CastleQueen => s.push_str("O-O-O"),
        _ => {
            if kind == PAWN {
                if m.is_capture() {
                    s.push((b'a' + file_of(from) as u8) as char);
                }
            } else {
                s.push(b"PNBRQK"[kind] as char);
                // Disambiguate against other pieces of the same kind.
                let others: Vec<Move> = legal_moves(pos)
                    .into_iter()
                    .filter(|o| {
                        o.to() == to && o.from() != from && pos.board[o.from()] == pos.board[from]
                    })
                    .collect();
                if !others.is_empty() {
                    let same_file = others.iter().any(|o| file_of(o.from()) == file_of(from));
                    let same_rank = others.iter().any(|o| rank_of(o.from()) == rank_of(from));
                    if !same_file {
                        s.push((b'a' + file_of(from) as u8) as char);
                    } else if !same_rank {
                        s.push((b'1' + rank_of(from) as u8) as char);
                    } else {
                        s.push_str(&square_name(from));
                    }
                }
            }
            if m.is_capture() {
                s.push('x');
            }
            s.push_str(&square_name(to));
            if let Some(k) = m.promotion() {
                s.push('=');
                s.push(b"PNBRQK"[k] as char);
            }
        }
    }
    if let Some(next) = pos.make(m) {
        if next.in_check() {
            s.push(if legal_moves(&next).is_empty() { '#' } else { '+' });
        }
    }
    s
}

/// Parses a SAN move ("Nf3", "exd5", "O-O", "e8=Q+") by matching it against
/// the SAN of every legal move, ignoring check marks.
pub fn parse_san(pos: &Position, s: &str) -> Option<Move> {
    let clean = |x: &str| x.trim_end_matches(['+', '#', '!', '?']).replace('0', "O");
    let want = clean(s.trim());
    legal_moves(pos).into_iter().find(|&m| clean(&san(pos, m)) == want)
}

/// Counts leaf nodes of the legal move tree to `depth` (bulk counting at
/// depth 1).
pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate(pos, &mut list, false);
    let mut n = 0;
    for m in list.iter() {
        if let Some(next) = pos.make(m) {
            n += if depth == 1 { 1 } else { perft(&next, depth - 1) };
        }
    }
    n
}

/// Perft split by root move, the usual way to find a move generator bug.
pub fn divide(pos: &Position, depth: u32) -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = legal_moves(pos)
        .into_iter()
        .map(|m| {
            let next = pos.make(m).expect("legal");
            (m.uci(), if depth <= 1 { 1 } else { perft(&next, depth - 1) })
        })
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const POS3: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    const POS4: &str = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    const POS5: &str = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    const POS6: &str = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";

    fn check(fen: &str, counts: &[u64]) {
        let p = Position::from_fen(fen).unwrap();
        for (d, &want) in counts.iter().enumerate() {
            assert_eq!(perft(&p, d as u32 + 1), want, "{fen} depth {}", d + 1);
        }
    }

    // The six standard positions from the Chess Programming Wiki.
    #[test]
    fn perft_start() {
        check(START_FEN, &[20, 400, 8_902, 197_281, 4_865_609]);
    }
    #[test]
    fn perft_kiwipete() {
        check(KIWIPETE, &[48, 2_039, 97_862, 4_085_603]);
    }
    #[test]
    fn perft_position3() {
        check(POS3, &[14, 191, 2_812, 43_238, 674_624, 11_030_083]);
    }
    #[test]
    fn perft_position4() {
        check(POS4, &[6, 264, 9_467, 422_333, 15_833_292]);
        // Mirrored with colors swapped gives the same counts.
        check(
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            &[6, 264, 9_467, 422_333],
        );
    }
    #[test]
    fn perft_position5() {
        check(POS5, &[44, 1_486, 62_379, 2_103_487]);
    }
    #[test]
    fn perft_position6() {
        check(POS6, &[46, 2_079, 89_890, 3_894_594]);
    }

    #[test]
    fn hash_stays_incremental_through_perft_tree() {
        fn walk(p: &Position, d: u32) {
            assert_eq!(p.hash, p.compute_hash(), "{}", p.to_fen());
            if d == 0 {
                return;
            }
            for m in legal_moves(p) {
                walk(&p.make(m).unwrap(), d - 1);
            }
        }
        for f in [KIWIPETE, POS3, POS4, POS5] {
            walk(&Position::from_fen(f).unwrap(), 3);
        }
    }

    #[test]
    fn fen_round_trips_through_the_tree() {
        let p = Position::from_fen(KIWIPETE).unwrap();
        for m in legal_moves(&p) {
            let q = p.make(m).unwrap();
            let back = Position::from_fen(&q.to_fen()).unwrap();
            assert_eq!(back, q);
        }
    }

    #[test]
    fn move_encoding() {
        let m = Move::new(12, 28, 1);
        assert_eq!((m.from(), m.to(), m.kind()), (12, 28, MoveKind::DoublePush));
        assert_eq!(m.uci(), "e2e4");
        assert!(!m.is_capture());
        let m = Move::new(52, 61, 15);
        assert_eq!(m.uci(), "e7f8q");
        assert_eq!(m.kind(), MoveKind::PromotionCapture);
        assert_eq!(m.promotion(), Some(QUEEN));
        assert!(m.is_capture());
        assert_eq!(Move::new(52, 60, 8).promotion(), Some(KNIGHT));
        assert_eq!(Move::NULL.uci(), "0000");
        assert!(Move::NULL.is_null());
        assert_eq!(Move::new(4, 6, 2).kind(), MoveKind::CastleKing);
        assert_eq!(Move::new(4, 2, 3).kind(), MoveKind::CastleQueen);
        assert_eq!(Move::new(36, 43, 5).kind(), MoveKind::EnPassant);
        assert_eq!(Move::new(1, 18, 4).kind(), MoveKind::Capture);
        assert_eq!(Move::new(1, 18, 0).kind(), MoveKind::Quiet);
        assert_eq!(Move::new(52, 60, 9).kind(), MoveKind::Promotion);
        let l = MoveList::default();
        assert!(l.is_empty());
    }

    #[test]
    fn san_spellings() {
        let p = Position::startpos();
        let m = parse_uci(&p, "g1f3").unwrap();
        assert_eq!(san(&p, m), "Nf3");
        assert_eq!(parse_san(&p, "e4"), parse_uci(&p, "e2e4"));
        assert_eq!(parse_san(&p, "Ke2"), None);

        // Two knights can reach d2: file disambiguation.
        let p = Position::from_fen("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1").unwrap();
        let m = parse_uci(&p, "b1d2").unwrap();
        assert_eq!(san(&p, m), "Nbd2");
        // Same file: rank disambiguation.
        let p = Position::from_fen("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(san(&p, parse_uci(&p, "a1a3").unwrap()), "R1a3");
        // Three queens: full square.
        let p = Position::from_fen("7k/8/8/8/Q1Q5/8/Q7/4K3 w - - 0 1").unwrap();
        assert_eq!(san(&p, parse_uci(&p, "a4b3").unwrap()), "Qa4b3");

        // Castling, promotion with capture and check, mate.
        let p = Position::from_fen(KIWIPETE).unwrap();
        assert_eq!(san(&p, parse_uci(&p, "e1g1").unwrap()), "O-O");
        assert_eq!(san(&p, parse_uci(&p, "e1c1").unwrap()), "O-O-O");
        assert_eq!(parse_san(&p, "0-0"), parse_uci(&p, "e1g1"));
        let p = Position::from_fen("3rk3/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(san(&p, parse_uci(&p, "e7d8q").unwrap()), "exd8=Q+");
        let p = Position::from_fen("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(san(&p, parse_uci(&p, "a1a8").unwrap()), "Ra8#");
        let p = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        assert_eq!(san(&p, parse_uci(&p, "e5d6").unwrap()), "exd6");
    }

    #[test]
    fn outcomes() {
        let mate = Position::from_fen("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(outcome(&mate), Outcome::Checkmate);
        let stale = Position::from_fen("7k/5Q2/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(outcome(&stale), Outcome::Stalemate);
        let fifty = Position::from_fen("4k3/8/8/8/8/8/R7/4K3 w - - 100 80").unwrap();
        assert_eq!(outcome(&fifty), Outcome::FiftyMoves);
        let bare = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(outcome(&bare), Outcome::Insufficient);
        assert_eq!(outcome(&Position::startpos()), Outcome::Ongoing);
    }

    #[test]
    fn divide_sums_to_perft() {
        let p = Position::from_fen(KIWIPETE).unwrap();
        let d = divide(&p, 2);
        assert_eq!(d.len(), 48);
        assert_eq!(d.iter().map(|x| x.1).sum::<u64>(), 2_039);
        assert_eq!(divide(&p, 1).iter().map(|x| x.1).sum::<u64>(), 48);
        assert_eq!(perft(&p, 0), 1);
    }

    #[test]
    fn noisy_generation_is_captures_and_queen_promotions() {
        let p = Position::from_fen("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mut l = MoveList::new();
        generate(&p, &mut l, true);
        let mut u: Vec<String> = l.iter().map(|m| m.uci()).collect();
        u.sort();
        assert_eq!(u, ["b7a8b", "b7a8n", "b7a8q", "b7a8r", "b7b8q"]);
        let p = Position::from_fen(KIWIPETE).unwrap();
        let mut l = MoveList::new();
        generate(&p, &mut l, true);
        assert!(l.iter().all(|m| m.is_capture()));
        assert_eq!(l.iter().filter(|&m| p.make(m).is_some()).count(), 8);
    }
}
