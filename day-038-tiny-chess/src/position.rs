//! The board: piece bitboards plus a mailbox, FEN in and out, Zobrist
//! hashing and copy-make move application.
//!
//! A `Position` is a plain `Copy` value of about 160 bytes. Making a move
//! returns a new position, so unmaking is just dropping it; the search keeps
//! one position per ply on the Rust stack.

use crate::bitboard::*;
use crate::moves::{Move, MoveKind};
use std::sync::OnceLock;

pub const NO_SQ: u8 = 64;
pub const NO_PIECE: u8 = 12;

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const PIECE_CHARS: &[u8; 12] = b"PNBRQKpnbrqk";

/// Piece code = color * 6 + kind.
#[inline]
pub const fn piece_code(color: usize, kind: usize) -> u8 {
    (color * 6 + kind) as u8
}

pub struct Zobrist {
    pub piece: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub side: u64,
}

pub fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Zobrist> = OnceLock::new();
    Z.get_or_init(|| {
        // splitmix64 from a fixed seed
        let mut s: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut z = Zobrist {
            piece: [[0; 64]; 12],
            castling: [0; 16],
            ep_file: [0; 8],
            side: 0,
        };
        for p in z.piece.iter_mut() {
            for k in p.iter_mut() {
                *k = next();
            }
        }
        for k in z.castling.iter_mut() {
            *k = next();
        }
        for k in z.ep_file.iter_mut() {
            *k = next();
        }
        z.side = next();
        z
    })
}

/// Castling rights that survive a move touching each square.
const fn castle_masks() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ; // a1
    m[7] = 15 & !WK; // h1
    m[4] = 15 & !(WK | WQ); // e1
    m[56] = 15 & !BQ; // a8
    m[63] = 15 & !BK; // h8
    m[60] = 15 & !(BK | BQ); // e8
    m
}
const CASTLE_MASK: [u8; 64] = castle_masks();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub pieces: [[Bitboard; 6]; 2],
    pub occ: [Bitboard; 2],
    pub board: [u8; 64],
    pub side: usize,
    pub castling: u8,
    /// En passant target square, kept only when a pawn of the side to move
    /// could pseudo-legally capture there (the X-FEN convention), so that
    /// equal positions hash equally.
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
}

impl Default for Position {
    fn default() -> Self {
        Position::startpos()
    }
}

impl Position {
    fn empty() -> Self {
        Position {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            board: [NO_PIECE; 64],
            side: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        }
    }

    pub fn startpos() -> Self {
        Position::from_fen(START_FEN).expect("start FEN parses")
    }

    #[inline]
    pub fn all(&self) -> Bitboard {
        self.occ[0] | self.occ[1]
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> usize {
        lsb(self.pieces[color][KING])
    }

    #[inline]
    pub fn piece_on(&self, sq: usize) -> Option<(usize, usize)> {
        let p = self.board[sq];
        if p == NO_PIECE {
            None
        } else {
            Some((p as usize / 6, p as usize % 6))
        }
    }

    #[inline]
    fn put(&mut self, color: usize, kind: usize, sq: usize) {
        self.pieces[color][kind] |= bit(sq);
        self.occ[color] |= bit(sq);
        self.board[sq] = piece_code(color, kind);
        self.hash ^= zobrist().piece[color * 6 + kind][sq];
    }

    #[inline]
    fn remove(&mut self, color: usize, kind: usize, sq: usize) {
        self.pieces[color][kind] &= !bit(sq);
        self.occ[color] &= !bit(sq);
        self.board[sq] = NO_PIECE;
        self.hash ^= zobrist().piece[color * 6 + kind][sq];
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut p = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN needs at least 4 fields, got {}", parts.len()));
        }
        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return Err("FEN board needs 8 ranks".into());
        }
        for (i, row) in rows.iter().enumerate() {
            let rank = 7 - i;
            let mut file = 0usize;
            for c in row.bytes() {
                if c.is_ascii_digit() {
                    file += (c - b'0') as usize;
                } else {
                    let idx = PIECE_CHARS
                        .iter()
                        .position(|&x| x == c)
                        .ok_or_else(|| format!("bad piece '{}'", c as char))?;
                    if file >= 8 {
                        return Err(format!("rank {} is too long", rank + 1));
                    }
                    p.put(idx / 6, idx % 6, rank * 8 + file);
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank {} has {} files", rank + 1, file));
            }
        }
        for c in 0..2 {
            if p.pieces[c][KING].count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
        }
        if (p.pieces[0][PAWN] | p.pieces[1][PAWN]) & (RANK_1 | RANK_8) != 0 {
            return Err("pawns on the first or last rank".into());
        }
        p.side = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("bad side to move '{s}'")),
        };
        if parts[2] != "-" {
            for c in parts[2].bytes() {
                p.castling |= match c {
                    b'K' => WK,
                    b'Q' => WQ,
                    b'k' => BK,
                    b'q' => BQ,
                    _ => return Err(format!("bad castling '{}'", c as char)),
                };
            }
        }
        // Drop rights whose king or rook is not on its home square.
        let ok = |color: usize, kind: usize, sq: usize| p.board[sq] == piece_code(color, kind);
        let mut rights = p.castling;
        if !ok(WHITE, KING, 4) {
            rights &= !(WK | WQ);
        }
        if !ok(WHITE, ROOK, 7) {
            rights &= !WK;
        }
        if !ok(WHITE, ROOK, 0) {
            rights &= !WQ;
        }
        if !ok(BLACK, KING, 60) {
            rights &= !(BK | BQ);
        }
        if !ok(BLACK, ROOK, 63) {
            rights &= !BK;
        }
        if !ok(BLACK, ROOK, 56) {
            rights &= !BQ;
        }
        p.castling = rights;
        if parts[3] != "-" {
            let sq = parse_square(parts[3]).ok_or_else(|| format!("bad en passant '{}'", parts[3]))?;
            p.set_ep_if_capturable(sq);
        }
        if parts.len() > 4 {
            p.halfmove = parts[4].parse().map_err(|_| "bad halfmove clock")?;
        }
        if parts.len() > 5 {
            p.fullmove = parts[5].parse().map_err(|_| "bad fullmove number")?;
        }
        p.hash = p.compute_hash();
        if p.in_check_of(1 - p.side) {
            return Err("the side not to move is in check".into());
        }
        Ok(p)
    }

    /// Keeps the en passant square only if a pawn of the side to move
    /// attacks it.
    fn set_ep_if_capturable(&mut self, sq: usize) {
        if pawn_attacks(1 - self.side, sq) & self.pieces[self.side][PAWN] != 0 {
            self.ep = sq as u8;
        }
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.board[r * 8 + f];
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(PIECE_CHARS[p as usize] as char);
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        } else {
            for (flag, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
                if self.castling & flag != 0 {
                    s.push(c);
                }
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push_str(&square_name(self.ep as usize));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    pub fn compute_hash(&self) -> u64 {
        let z = zobrist();
        let mut h = 0;
        for sq in 0..64 {
            let p = self.board[sq];
            if p != NO_PIECE {
                h ^= z.piece[p as usize][sq];
            }
        }
        h ^= z.castling[self.castling as usize];
        if self.ep != NO_SQ {
            h ^= z.ep_file[file_of(self.ep as usize)];
        }
        if self.side == BLACK {
            h ^= z.side;
        }
        h
    }

    /// Is `sq` attacked by any piece of `by`, given occupancy `occ`?
    #[inline]
    pub fn attacked_by(&self, sq: usize, by: usize, occ: Bitboard) -> bool {
        let p = &self.pieces[by];
        pawn_attacks(1 - by, sq) & p[PAWN] != 0
            || knight_attacks(sq) & p[KNIGHT] != 0
            || king_attacks(sq) & p[KING] != 0
            || bishop_attacks(sq, occ) & (p[BISHOP] | p[QUEEN]) != 0
            || rook_attacks(sq, occ) & (p[ROOK] | p[QUEEN]) != 0
    }

    /// All pieces of both colors attacking `sq` under occupancy `occ`.
    pub fn attackers_to(&self, sq: usize, occ: Bitboard) -> Bitboard {
        let w = &self.pieces[WHITE];
        let b = &self.pieces[BLACK];
        (pawn_attacks(BLACK, sq) & w[PAWN])
            | (pawn_attacks(WHITE, sq) & b[PAWN])
            | (knight_attacks(sq) & (w[KNIGHT] | b[KNIGHT]))
            | (king_attacks(sq) & (w[KING] | b[KING]))
            | (bishop_attacks(sq, occ) & (w[BISHOP] | w[QUEEN] | b[BISHOP] | b[QUEEN]))
            | (rook_attacks(sq, occ) & (w[ROOK] | w[QUEEN] | b[ROOK] | b[QUEEN]))
    }

    #[inline]
    pub fn in_check_of(&self, color: usize) -> bool {
        self.attacked_by(self.king_sq(color), 1 - color, self.all())
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.in_check_of(self.side)
    }

    /// Applies a pseudo-legal move. The result may leave the mover's king in
    /// check; `make` filters that.
    pub fn make_unchecked(&self, m: Move) -> Position {
        let z = zobrist();
        let mut p = *self;
        let us = self.side;
        let them = 1 - us;
        let (from, to) = (m.from(), m.to());
        let kind = (self.board[from] as usize) % 6;
        let kind_of_move = m.kind();

        p.hash ^= z.castling[p.castling as usize];
        if p.ep != NO_SQ {
            p.hash ^= z.ep_file[file_of(p.ep as usize)];
            p.ep = NO_SQ;
        }
        p.halfmove += 1;

        if kind_of_move == MoveKind::EnPassant {
            let cap = if us == WHITE { to - 8 } else { to + 8 };
            p.remove(them, PAWN, cap);
            p.halfmove = 0;
        } else if self.board[to] != NO_PIECE {
            p.remove(them, self.board[to] as usize % 6, to);
            p.halfmove = 0;
        }

        p.remove(us, kind, from);
        let placed = m.promotion().unwrap_or(kind);
        p.put(us, placed, to);

        match kind_of_move {
            MoveKind::CastleKing => {
                let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
                p.remove(us, ROOK, rf);
                p.put(us, ROOK, rt);
            }
            MoveKind::CastleQueen => {
                let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
                p.remove(us, ROOK, rf);
                p.put(us, ROOK, rt);
            }
            _ => {}
        }

        if kind == PAWN {
            p.halfmove = 0;
            if kind_of_move == MoveKind::DoublePush {
                p.side = them; // set_ep_if_capturable looks at the side to move
                p.set_ep_if_capturable((from + to) / 2);
                p.side = us;
            }
        }

        p.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        p.hash ^= z.castling[p.castling as usize];
        if p.ep != NO_SQ {
            p.hash ^= z.ep_file[file_of(p.ep as usize)];
        }
        if us == BLACK {
            p.fullmove += 1;
        }
        p.side = them;
        p.hash ^= z.side;
        p
    }

    /// Applies a pseudo-legal move, or returns `None` if it leaves the
    /// mover's own king attacked.
    #[inline]
    pub fn make(&self, m: Move) -> Option<Position> {
        let p = self.make_unchecked(m);
        if p.in_check_of(self.side) {
            None
        } else {
            Some(p)
        }
    }

    /// Passes the turn (for null-move pruning).
    pub fn make_null(&self) -> Position {
        let z = zobrist();
        let mut p = *self;
        if p.ep != NO_SQ {
            p.hash ^= z.ep_file[file_of(p.ep as usize)];
            p.ep = NO_SQ;
        }
        p.side = 1 - p.side;
        p.hash ^= z.side;
        p.halfmove += 1;
        p
    }

    /// Material without kings, used to keep null-move out of pawn endings.
    pub fn non_pawn_material(&self, color: usize) -> bool {
        let p = &self.pieces[color];
        p[KNIGHT] | p[BISHOP] | p[ROOK] | p[QUEEN] != 0
    }

    /// True for positions no sequence of legal moves can mate in:
    /// K v K, K+minor v K, and K+B v K+B with same-colored bishops.
    pub fn insufficient_material(&self) -> bool {
        let w = &self.pieces[WHITE];
        let b = &self.pieces[BLACK];
        if w[PAWN] | b[PAWN] | w[ROOK] | b[ROOK] | w[QUEEN] | b[QUEEN] != 0 {
            return false;
        }
        let minors = (w[KNIGHT] | w[BISHOP] | b[KNIGHT] | b[BISHOP]).count_ones();
        if minors <= 1 {
            return true;
        }
        const DARK: Bitboard = 0xAA55_AA55_AA55_AA55;
        let bishops = w[BISHOP] | b[BISHOP];
        if w[KNIGHT] | b[KNIGHT] == 0 && (bishops & DARK == 0 || bishops & !DARK == 0) {
            return true;
        }
        false
    }

    /// A board diagram for the terminal, rank 8 at the top.
    pub fn pretty(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            s.push_str(&format!("{} ", r + 1));
            for f in 0..8 {
                let p = self.board[r * 8 + f];
                s.push(if p == NO_PIECE { '.' } else { PIECE_CHARS[p as usize] as char });
                s.push(' ');
            }
            s.push('\n');
        }
        s.push_str("  a b c d e f g h\n");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_fen_round_trips() {
        let p = Position::startpos();
        assert_eq!(p.to_fen(), START_FEN);
        assert_eq!(p.all().count_ones(), 32);
        assert_eq!(p.hash, p.compute_hash());
        assert_eq!(p.king_sq(WHITE), 4);
        assert_eq!(p.piece_on(60), Some((BLACK, KING)));
        assert_eq!(p.piece_on(30), None);
        assert!(!p.in_check());
        assert_eq!(Position::default(), p);
    }

    #[test]
    fn fen_errors_are_reported() {
        let bad = [
            "",
            "8/8/8/8/8/8/8 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNX w KQkq - 0 1",
            "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkx - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq z9 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 y",
            "rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnP/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k2R/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        for f in bad {
            assert!(Position::from_fen(f).is_err(), "{f}");
        }
    }

    #[test]
    fn castling_rights_without_pieces_are_dropped() {
        let p = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1").unwrap();
        assert_eq!(p.castling, 0);
        assert!(p.to_fen().contains(" w - - "));
    }

    #[test]
    fn en_passant_square_kept_only_when_capturable() {
        let p = Position::from_fen(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        )
        .unwrap();
        assert_eq!(p.ep, NO_SQ);
        let p = Position::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1").unwrap();
        assert_eq!(p.ep, 20);
        assert!(p.to_fen().contains(" e3 "));
    }

    #[test]
    fn insufficient_material_cases() {
        let cases = [
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", true),
            ("4k3/8/8/8/8/8/8/4KN2 w - - 0 1", true),
            ("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", true), // both dark-squared
            ("4k1b1/8/8/8/8/8/8/2B1K3 w - - 0 1", false),
            ("4kn2/8/8/8/8/8/8/2B1K3 w - - 0 1", false),
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false),
        ];
        for (f, want) in cases {
            assert_eq!(Position::from_fen(f).unwrap().insufficient_material(), want, "{f}");
        }
    }

    #[test]
    fn null_move_flips_side_and_hash() {
        let p = Position::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1").unwrap();
        let n = p.make_null();
        assert_eq!(n.side, WHITE);
        assert_eq!(n.ep, NO_SQ);
        assert_eq!(n.hash, n.compute_hash());
        assert!(p.non_pawn_material(WHITE) == false);
        assert!(Position::startpos().non_pawn_material(BLACK));
    }

    #[test]
    fn pretty_draws_the_board() {
        let s = Position::startpos().pretty();
        assert!(s.starts_with("8 r n b q k b n r"));
        assert!(s.ends_with("  a b c d e f g h\n"));
    }

    #[test]
    fn attackers_to_finds_both_colors() {
        let p = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let a = p.attackers_to(35, p.all()); // d5 attacked by e4 pawn
        assert_eq!(a, bit(28));
        let a = p.attackers_to(28, p.all()); // e4 attacked by d5 pawn
        assert_eq!(a, bit(35));
    }
}
