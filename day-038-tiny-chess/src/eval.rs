//! A hand-written evaluation, tapered between middlegame and endgame.
//!
//! Every term has a middlegame and an endgame value. The game phase runs
//! from 24 (all minor and major pieces on the board) to 0 (bare kings and
//! pawns) and blends the two. The piece-square tables are not copied from
//! any engine: they are built from a few simple formulas (centralize
//! knights, push pawns, tuck the king away until the endgame, then bring
//! it to the middle).

use crate::bitboard::*;
use crate::position::Position;
use std::sync::OnceLock;

pub const MATERIAL_MG: [i32; 6] = [82, 337, 365, 477, 1025, 0];
pub const MATERIAL_EG: [i32; 6] = [94, 281, 297, 512, 936, 0];
/// Plain values for move ordering and exchange checks.
pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalMode {
    /// Material, piece-square tables, pawn structure, mobility, king safety.
    Full,
    /// Material only: the ablation baseline.
    Material,
}

struct Pst {
    mg: [[i32; 64]; 6],
    eg: [[i32; 64]; 6],
}

/// Distance from the center: 1 on d4/e4/d5/e5, up to 7 in the corners.
fn center_dist(sq: usize) -> i32 {
    let f = file_of(sq) as i32;
    let r = rank_of(sq) as i32;
    ((2 * f - 7).abs() + (2 * r - 7).abs()) / 2
}

fn pst() -> &'static Pst {
    static T: OnceLock<Pst> = OnceLock::new();
    T.get_or_init(|| {
        let mut mg = [[0; 64]; 6];
        let mut eg = [[0; 64]; 6];
        for sq in 0..64 {
            let f = file_of(sq);
            let r = rank_of(sq);
            let d = center_dist(sq);
            // Pawns: push them, especially the central ones early on.
            const PAWN_MG: [i32; 8] = [0, 0, 3, 8, 18, 32, 55, 0];
            const PAWN_EG: [i32; 8] = [0, 0, 4, 12, 26, 48, 80, 0];
            let central = if (2..=5).contains(&f) && (2..=4).contains(&r) {
                if f == 3 || f == 4 { 12 } else { 4 }
            } else {
                0
            };
            mg[PAWN][sq] = PAWN_MG[r] + central;
            eg[PAWN][sq] = PAWN_EG[r];
            // Knights hate the rim; bishops a little less.
            mg[KNIGHT][sq] = 18 - 6 * d;
            eg[KNIGHT][sq] = 12 - 5 * d;
            mg[BISHOP][sq] = 8 - 3 * d;
            eg[BISHOP][sq] = 6 - 3 * d;
            // Rooks like the seventh rank and the central files.
            mg[ROOK][sq] = if r == 6 { 18 } else { 0 } + if (2..=5).contains(&f) { 4 } else { 0 };
            eg[ROOK][sq] = if r == 6 { 10 } else { 0 };
            mg[QUEEN][sq] = 4 - 2 * d + if r == 0 { -4 } else { 0 };
            eg[QUEEN][sq] = 10 - 3 * d;
            // King: stay home behind the pawns, then centralize.
            const KING_FILE: [i32; 8] = [18, 28, 8, -6, -6, 8, 28, 18];
            let rank_pen = match r {
                0 => 0,
                1 => -18,
                _ => -40 - 10 * r as i32,
            };
            mg[KING][sq] = KING_FILE[f] + rank_pen;
            let cheb = (2 * f as i32 - 7).abs().max((2 * r as i32 - 7).abs()) / 2;
            eg[KING][sq] = 24 - 8 * cheb - 2 * d;
        }
        Pst { mg, eg }
    })
}

/// Squares in front of a pawn on its file and both neighbors, up to the
/// promotion square: no enemy pawn there means the pawn is passed.
fn passed_mask(color: usize, sq: usize) -> Bitboard {
    let f = file_of(sq);
    let mut files = FILE_A << f;
    if f > 0 {
        files |= FILE_A << (f - 1);
    }
    if f < 7 {
        files |= FILE_A << (f + 1);
    }
    let r = rank_of(sq);
    let ahead = if color == WHITE {
        if r >= 7 { 0 } else { !0u64 << ((r + 1) * 8) }
    } else if r == 0 {
        0
    } else {
        !0u64 >> ((8 - r) * 8)
    };
    files & ahead
}

fn adjacent_files(f: usize) -> Bitboard {
    let mut m = 0;
    if f > 0 {
        m |= FILE_A << (f - 1);
    }
    if f < 7 {
        m |= FILE_A << (f + 1);
    }
    m
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakdown {
    pub material: i32,
    pub pst: i32,
    pub pawns: i32,
    pub mobility: i32,
    pub king: i32,
    pub pieces: i32,
    pub phase: i32,
    pub total: i32,
}

const PASSED_MG: [i32; 8] = [0, 5, 8, 14, 24, 40, 62, 0];
const PASSED_EG: [i32; 8] = [0, 10, 14, 24, 42, 70, 110, 0];
const MOB_MG: [i32; 6] = [0, 4, 5, 2, 1, 0];
const MOB_EG: [i32; 6] = [0, 4, 5, 4, 2, 0];
const MOB_CENTER: [i32; 6] = [0, 4, 6, 7, 13, 0];
const KING_ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 5, 0];

/// Static evaluation in centipawns from the side to move's point of view.
pub fn evaluate(pos: &Position, mode: EvalMode) -> i32 {
    breakdown(pos, mode).total
}

/// Evaluation split into terms, each from White's point of view, with the
/// tapered total from the side to move's.
pub fn breakdown(pos: &Position, mode: EvalMode) -> Breakdown {
    let t = pst();
    let mut mg = [[0i32; 6]; 2]; // [color][term]
    let mut eg = [[0i32; 6]; 2];
    let mut phase = 0;
    let all = pos.all();
    let pawn_att = [
        pawn_span_attacks(WHITE, pos.pieces[WHITE][PAWN]),
        pawn_span_attacks(BLACK, pos.pieces[BLACK][PAWN]),
    ];

    for c in 0..2 {
        let them = 1 - c;
        let own_pawns = pos.pieces[c][PAWN];
        let their_pawns = pos.pieces[them][PAWN];
        let mob_area = !pos.occ[c] & !pawn_att[them];
        let enemy_king = pos.king_sq(them);
        let king_zone = king_attacks(enemy_king) | bit(enemy_king);
        let mut attack_units = 0;
        let mut attackers = 0;
        for kind in 0..6 {
            let mut b = pos.pieces[c][kind];
            phase += PHASE_WEIGHT[kind] * b.count_ones() as i32;
            while b != 0 {
                let sq = pop_lsb(&mut b);
                let rel = if c == WHITE { sq } else { sq ^ 56 };
                mg[c][0] += MATERIAL_MG[kind];
                eg[c][0] += MATERIAL_EG[kind];
                if mode == EvalMode::Material {
                    continue;
                }
                mg[c][1] += t.mg[kind][rel];
                eg[c][1] += t.eg[kind][rel];
                let att = match kind {
                    KNIGHT => knight_attacks(sq),
                    BISHOP => bishop_attacks(sq, all),
                    ROOK => rook_attacks(sq, all),
                    QUEEN => queen_attacks(sq, all),
                    _ => 0,
                };
                if att != 0 {
                    let n = (att & mob_area).count_ones() as i32 - MOB_CENTER[kind];
                    mg[c][3] += MOB_MG[kind] * n;
                    eg[c][3] += MOB_EG[kind] * n;
                    let hits = (att & king_zone).count_ones() as i32;
                    if hits > 0 {
                        attackers += 1;
                        attack_units += KING_ATTACK_WEIGHT[kind] * hits;
                    }
                }
                let f = file_of(sq);
                match kind {
                    PAWN => {
                        let file = FILE_A << f;
                        if (own_pawns & file).count_ones() > 1 {
                            mg[c][2] -= 6; // counted for each doubled pawn
                            eg[c][2] -= 10;
                        }
                        if own_pawns & adjacent_files(f) == 0 {
                            mg[c][2] -= 10;
                            eg[c][2] -= 14;
                        }
                        if passed_mask(c, sq) & their_pawns == 0 {
                            let rr = rank_of(rel);
                            mg[c][2] += PASSED_MG[rr];
                            eg[c][2] += PASSED_EG[rr];
                            // A passer whose path is blocked is worth less.
                            let front = if c == WHITE { sq + 8 } else { sq - 8 };
                            if all & bit(front) != 0 {
                                eg[c][2] -= PASSED_EG[rr] / 3;
                            }
                        }
                    }
                    ROOK => {
                        let file = FILE_A << f;
                        if (own_pawns | their_pawns) & file == 0 {
                            mg[c][5] += 22;
                            eg[c][5] += 10;
                        } else if own_pawns & file == 0 {
                            mg[c][5] += 10;
                            eg[c][5] += 5;
                        }
                    }
                    KING => {
                        // Pawn shield: own pawns on the three files in front.
                        let r = rank_of(rel);
                        if r <= 1 {
                            let files = (FILE_A << f) | adjacent_files(f);
                            let front = if c == WHITE {
                                (RANK_1 << ((rank_of(sq) + 1) * 8)) | (RANK_1 << ((rank_of(sq) + 2) * 8))
                            } else {
                                (RANK_1 << ((rank_of(sq) - 1) * 8)) | (RANK_1 << ((rank_of(sq) - 2) * 8))
                            };
                            let shield = (own_pawns & files & front).count_ones() as i32;
                            mg[c][4] += 9 * shield.min(3) - 12;
                        }
                    }
                    _ => {}
                }
            }
        }
        if mode == EvalMode::Full {
            if pos.pieces[c][BISHOP].count_ones() >= 2 {
                mg[c][5] += 28;
                eg[c][5] += 48;
            }
            // Pressure on the enemy king grows faster than linearly.
            if attackers >= 2 {
                mg[c][4] += attack_units * attack_units / 2;
            }
        }
    }

    let phase = phase.min(24);
    let taper = |m: i32, e: i32| (m * phase + e * (24 - phase)) / 24;
    let term = |i: usize| taper(mg[0][i] - mg[1][i], eg[0][i] - eg[1][i]);
    let mut b = Breakdown {
        material: term(0),
        pst: term(1),
        pawns: term(2),
        mobility: term(3),
        king: term(4),
        pieces: term(5),
        phase,
        total: 0,
    };
    let white = b.material + b.pst + b.pawns + b.mobility + b.king + b.pieces;
    let tempo = if mode == EvalMode::Full { 10 } else { 0 };
    b.total = if pos.side == WHITE { white } else { -white } + tempo;
    b
}

fn pawn_span_attacks(color: usize, pawns: Bitboard) -> Bitboard {
    if color == WHITE {
        ((pawns << 7) & !FILE_H) | ((pawns << 9) & !FILE_A)
    } else {
        ((pawns >> 9) & !FILE_H) | ((pawns >> 7) & !FILE_A)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::START_FEN;

    fn eval(fen: &str) -> i32 {
        evaluate(&Position::from_fen(fen).unwrap(), EvalMode::Full)
    }

    /// Mirrors a FEN vertically and swaps colors.
    fn flip(fen: &str) -> String {
        let parts: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let side = if parts[1] == "w" { "b" } else { "w" };
        let castle: String = if parts[2] == "-" {
            "-".into()
        } else {
            let mut v: Vec<char> = parts[2].chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect();
            v.sort_by_key(|c| (c.is_ascii_lowercase(), *c != 'K' && *c != 'k'));
            v.into_iter().collect()
        };
        format!("{} {} {} - 0 1", board.join("/"), side, castle)
    }

    #[test]
    fn start_position_is_level_apart_from_tempo() {
        assert_eq!(eval(START_FEN), 10);
        let p = Position::startpos();
        let b = breakdown(&p, EvalMode::Full);
        assert_eq!(b.phase, 24);
        assert_eq!(b.material, 0);
        assert_eq!(evaluate(&p, EvalMode::Material), 0);
    }

    #[test]
    fn evaluation_is_color_symmetric() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "6k1/5ppp/8/3P4/8/8/5PPP/6K1 w - - 0 1",
        ];
        for f in fens {
            assert_eq!(eval(f), eval(&flip(f)), "{f}");
        }
    }

    #[test]
    fn sensible_preferences() {
        // An extra queen is winning.
        assert!(eval("4k3/8/8/8/8/8/8/3QK3 w - - 0 1") > 800);
        // Being a rook down is losing.
        assert!(eval("r3k3/8/8/8/8/8/8/4K3 w - - 0 1") < -400);
        // A knight in the middle beats one in the corner.
        assert!(eval("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1") > eval("4k3/8/8/8/8/8/8/N3K3 w - - 0 1"));
        // An advanced passed pawn is worth more than one at home.
        assert!(eval("4k3/8/1P6/8/8/8/8/4K3 w - - 0 1") > eval("4k3/8/8/8/8/8/1P6/4K3 w - - 0 1"));
        // Doubled isolated pawns are worse than healthy ones.
        assert!(eval("4k3/8/8/8/8/2P5/2P5/4K3 w - - 0 1") < eval("4k3/8/8/8/8/8/2PP4/4K3 w - - 0 1"));
        // A rook on an open file.
        assert!(eval("4k3/pp6/8/8/8/8/PP6/3RK3 w - - 0 1") > eval("4k3/pp6/8/8/8/8/PP6/R3K3 w - - 0 1"));
        // The king belongs in the center in a pawn ending.
        assert!(eval("8/8/8/4k3/8/8/8/K7 b - - 0 1") > eval("k7/8/8/8/8/8/8/K7 b - - 0 1") - 5);
    }

    #[test]
    fn breakdown_terms_add_up() {
        let p = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1").unwrap();
        let b = breakdown(&p, EvalMode::Full);
        let white = b.material + b.pst + b.pawns + b.mobility + b.king + b.pieces;
        assert_eq!(b.total, -white + 10);
        assert_ne!(b.mobility, 0);
    }

    #[test]
    fn king_attack_scores_when_two_pieces_join() {
        // Queen and knight around the black king: big mg bonus for White.
        let attacked = eval("6k1/5ppp/8/4N2Q/8/8/5PPP/6K1 w - - 0 1");
        let quiet = eval("6k1/5ppp/8/8/8/2N5/Q4PPP/6K1 w - - 0 1");
        assert!(attacked > quiet, "{attacked} vs {quiet}");
    }

    #[test]
    fn passed_masks() {
        // White pawn on e4: files d-f, ranks 5-8.
        assert_eq!(passed_mask(WHITE, 28).count_ones(), 12);
        assert_eq!(passed_mask(BLACK, 28).count_ones(), 9);
        assert_eq!(passed_mask(WHITE, 56), 0);
        assert_eq!(passed_mask(BLACK, 3), 0);
        assert_eq!(passed_mask(WHITE, 8).count_ones(), 12);
    }
}
