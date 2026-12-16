//! Bitboards, squares and the attack tables every other module leans on.
//!
//! Squares run a1 = 0, b1 = 1, ... h8 = 63, so a square's file is `sq & 7`
//! and its rank is `sq >> 3`. A bitboard is a `u64` with bit `sq` set for each
//! square in the set.
//!
//! Sliding pieces use "fancy" magic bitboards: for each square, the blockers
//! that matter (the relevant mask) are multiplied by a magic number and the
//! top bits of the product index a table of precomputed attack sets. The
//! magics are not copied from anywhere: they are found at start-up by trial,
//! from a seeded xorshift generator, in about a quarter of a second.

use std::sync::OnceLock;

pub type Bitboard = u64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = FILE_A << 7;
pub const RANK_1: Bitboard = 0xff;
pub const RANK_2: Bitboard = RANK_1 << 8;
pub const RANK_4: Bitboard = RANK_1 << 24;
pub const RANK_5: Bitboard = RANK_1 << 32;
pub const RANK_7: Bitboard = RANK_1 << 48;
pub const RANK_8: Bitboard = RANK_1 << 56;

#[inline]
pub const fn bit(sq: usize) -> Bitboard {
    1u64 << sq
}

#[inline]
pub const fn file_of(sq: usize) -> usize {
    sq & 7
}

#[inline]
pub const fn rank_of(sq: usize) -> usize {
    sq >> 3
}

/// Index of the lowest set bit. The caller guarantees `b != 0`.
#[inline]
pub fn lsb(b: Bitboard) -> usize {
    b.trailing_zeros() as usize
}

/// Removes and returns the lowest set bit.
#[inline]
pub fn pop_lsb(b: &mut Bitboard) -> usize {
    let s = lsb(*b);
    *b &= *b - 1;
    s
}

pub fn square_name(sq: usize) -> String {
    let f = (b'a' + file_of(sq) as u8) as char;
    let r = (b'1' + rank_of(sq) as u8) as char;
    format!("{f}{r}")
}

pub fn parse_square(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return None;
    }
    Some((b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize)
}

/// Pretty-prints a bitboard as an 8x8 grid, rank 8 first (handy in tests).
pub fn render(b: Bitboard) -> String {
    let mut s = String::new();
    for r in (0..8).rev() {
        for f in 0..8 {
            s.push(if b & bit(r * 8 + f) != 0 { 'x' } else { '.' });
        }
        s.push('\n');
    }
    s
}

/// A small seeded xorshift64* generator; deterministic and dependency free.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// A number with few bits set, which makes a good magic candidate.
    pub fn sparse(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Slow reference: walk each ray until the board edge or the first blocker.
pub fn slider_attacks_slow(sq: usize, occ: Bitboard, dirs: &[(i32, i32)]) -> Bitboard {
    let mut out = 0;
    let (f0, r0) = (file_of(sq) as i32, rank_of(sq) as i32);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let s = (r * 8 + f) as usize;
            out |= bit(s);
            if occ & bit(s) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    out
}

pub fn rook_attacks_slow(sq: usize, occ: Bitboard) -> Bitboard {
    slider_attacks_slow(sq, occ, &ROOK_DIRS)
}

pub fn bishop_attacks_slow(sq: usize, occ: Bitboard) -> Bitboard {
    slider_attacks_slow(sq, occ, &BISHOP_DIRS)
}

/// The squares whose occupancy changes a slider's attacks: each ray minus
/// its last square, because a blocker on the edge changes nothing.
fn relevant_mask(sq: usize, dirs: &[(i32, i32)]) -> Bitboard {
    let mut out = 0;
    let (f0, r0) = (file_of(sq) as i32, rank_of(sq) as i32);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            out |= bit((r * 8 + f) as usize);
            f += df;
            r += dr;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Magic {
    pub mask: Bitboard,
    pub magic: u64,
    pub shift: u32,
    pub offset: usize,
}

impl Magic {
    #[inline]
    fn index(&self, occ: Bitboard) -> usize {
        self.offset + (((occ & self.mask).wrapping_mul(self.magic)) >> self.shift) as usize
    }
}

/// Every subset of `mask`, enumerated with the Carry-Rippler trick.
fn subsets(mask: Bitboard) -> Vec<Bitboard> {
    let mut out = Vec::with_capacity(1 << mask.count_ones());
    let mut sub: Bitboard = 0;
    loop {
        out.push(sub);
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    out
}

/// Searches for one magic per square and fills a shared attack table.
/// Returns the magics, the table and the number of candidates tried.
pub fn find_magics(dirs: &[(i32, i32)], seed: u64) -> ([Magic; 64], Vec<Bitboard>, u64) {
    let mut rng = Rng::new(seed);
    let mut magics = [Magic::default(); 64];
    let mut table = Vec::new();
    let mut tried = 0u64;
    for sq in 0..64 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let occs = subsets(mask);
        let atts: Vec<Bitboard> = occs
            .iter()
            .map(|&o| slider_attacks_slow(sq, o, dirs))
            .collect();
        let size = 1usize << bits;
        let mut used = vec![0u64; size];
        // epoch[i] == attempt means slot i was written during this attempt.
        let mut epoch = vec![0u32; size];
        let mut attempt = 0u32;
        loop {
            let magic = rng.sparse();
            tried += 1;
            // Cheap filter: the top byte of mask*magic should be well mixed.
            if (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
                continue;
            }
            attempt += 1;
            let shift = 64 - bits;
            let mut ok = true;
            for (o, a) in occs.iter().zip(&atts) {
                let idx = ((o.wrapping_mul(magic)) >> shift) as usize;
                if epoch[idx] != attempt {
                    epoch[idx] = attempt;
                    used[idx] = *a;
                } else if used[idx] != *a {
                    ok = false;
                    break;
                }
            }
            if ok {
                magics[sq] = Magic {
                    mask,
                    magic,
                    shift,
                    offset: table.len(),
                };
                // Slots never hit stay 0; no occupancy maps there.
                for i in 0..size {
                    table.push(if epoch[i] == attempt { used[i] } else { 0 });
                }
                break;
            }
        }
    }
    (magics, table, tried)
}

pub struct Tables {
    pub knight: [Bitboard; 64],
    pub king: [Bitboard; 64],
    pub pawn: [[Bitboard; 64]; 2],
    pub rook_magics: [Magic; 64],
    pub bishop_magics: [Magic; 64],
    pub rook_table: Vec<Bitboard>,
    pub bishop_table: Vec<Bitboard>,
    /// Squares strictly between two squares on a shared line, else 0.
    pub between: Vec<[Bitboard; 64]>,
    pub magic_candidates: u64,
}

fn step_table(deltas: &[(i32, i32)]) -> [Bitboard; 64] {
    let mut t = [0; 64];
    for (sq, slot) in t.iter_mut().enumerate() {
        let (f, r) = (file_of(sq) as i32, rank_of(sq) as i32);
        for &(df, dr) in deltas {
            let (nf, nr) = (f + df, r + dr);
            if (0..8).contains(&nf) && (0..8).contains(&nr) {
                *slot |= bit((nr * 8 + nf) as usize);
            }
        }
    }
    t
}

fn build() -> Tables {
    let knight = step_table(&[
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ]);
    let king = step_table(&[
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ]);
    let pawn = [step_table(&[(-1, 1), (1, 1)]), step_table(&[(-1, -1), (1, -1)])];
    let (rook_magics, rook_table, t1) = find_magics(&ROOK_DIRS, 0x9E37_79B9_7F4A_7C15);
    let (bishop_magics, bishop_table, t2) = find_magics(&BISHOP_DIRS, 0xD1B5_4A32_D192_ED03);
    let mut between = vec![[0u64; 64]; 64];
    for a in 0..64 {
        for b in 0..64 {
            if a == b {
                continue;
            }
            for dirs in [&ROOK_DIRS[..], &BISHOP_DIRS[..]] {
                let from_a = slider_attacks_slow(a, bit(b), dirs);
                if from_a & bit(b) != 0 {
                    between[a][b] = from_a & slider_attacks_slow(b, bit(a), dirs);
                }
            }
        }
    }
    Tables {
        knight,
        king,
        pawn,
        rook_magics,
        bishop_magics,
        rook_table,
        bishop_table,
        between,
        magic_candidates: t1 + t2,
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

#[inline]
pub fn rook_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let t = tables();
    t.rook_table[t.rook_magics[sq].index(occ)]
}

#[inline]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let t = tables();
    t.bishop_table[t.bishop_magics[sq].index(occ)]
}

#[inline]
pub fn queen_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline]
pub fn knight_attacks(sq: usize) -> Bitboard {
    tables().knight[sq]
}

#[inline]
pub fn king_attacks(sq: usize) -> Bitboard {
    tables().king[sq]
}

/// Squares a pawn of `color` on `sq` attacks.
#[inline]
pub fn pawn_attacks(color: usize, sq: usize) -> Bitboard {
    tables().pawn[color][sq]
}

#[inline]
pub fn between(a: usize, b: usize) -> Bitboard {
    tables().between[a][b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_round_trip() {
        for sq in 0..64 {
            assert_eq!(parse_square(&square_name(sq)), Some(sq));
        }
        assert_eq!(square_name(0), "a1");
        assert_eq!(square_name(63), "h8");
        assert_eq!(parse_square("i1"), None);
        assert_eq!(parse_square("a9"), None);
        assert_eq!(parse_square("a"), None);
    }

    #[test]
    fn pop_lsb_walks_bits() {
        let mut b = bit(3) | bit(17) | bit(63);
        assert_eq!(pop_lsb(&mut b), 3);
        assert_eq!(pop_lsb(&mut b), 17);
        assert_eq!(pop_lsb(&mut b), 63);
        assert_eq!(b, 0);
    }

    #[test]
    fn magic_attacks_match_ray_walk_on_random_boards() {
        let mut rng = Rng::new(7);
        for _ in 0..20_000 {
            let occ = rng.next_u64() & rng.next_u64();
            let sq = rng.below(64);
            assert_eq!(rook_attacks(sq, occ), rook_attacks_slow(sq, occ));
            assert_eq!(bishop_attacks(sq, occ), bishop_attacks_slow(sq, occ));
        }
    }

    #[test]
    fn magic_attacks_match_on_every_relevant_subset_of_one_square() {
        for sq in [0, 27, 63] {
            for o in subsets(relevant_mask(sq, &ROOK_DIRS)) {
                assert_eq!(rook_attacks(sq, o), rook_attacks_slow(sq, o));
            }
            for o in subsets(relevant_mask(sq, &BISHOP_DIRS)) {
                assert_eq!(bishop_attacks(sq, o), bishop_attacks_slow(sq, o));
            }
        }
    }

    #[test]
    fn relevant_bits_have_the_known_counts() {
        // a1 rook: 12 relevant squares; e4 bishop: 9; a1 bishop: 6.
        assert_eq!(relevant_mask(0, &ROOK_DIRS).count_ones(), 12);
        assert_eq!(relevant_mask(28, &BISHOP_DIRS).count_ones(), 9);
        assert_eq!(relevant_mask(0, &BISHOP_DIRS).count_ones(), 6);
        let total: u32 = (0..64).map(|s| relevant_mask(s, &ROOK_DIRS).count_ones()).sum();
        assert_eq!(total, 4 * 12 + 24 * 11 + 36 * 10);
        assert!(tables().magic_candidates > 128);
        assert_eq!(tables().rook_table.len(), 102_400);
        assert_eq!(tables().bishop_table.len(), 5_248);
    }

    #[test]
    fn leaper_tables() {
        assert_eq!(knight_attacks(0), bit(10) | bit(17));
        assert_eq!(knight_attacks(28).count_ones(), 8);
        assert_eq!(king_attacks(0), bit(1) | bit(8) | bit(9));
        assert_eq!(pawn_attacks(WHITE, 12), bit(19) | bit(21));
        assert_eq!(pawn_attacks(BLACK, 52), bit(43) | bit(45));
        assert_eq!(pawn_attacks(WHITE, 8), bit(17));
    }

    #[test]
    fn between_squares() {
        // a1..h8 diagonal
        assert_eq!(between(0, 63).count_ones(), 6);
        assert_eq!(between(0, 7), 0x7e);
        assert_eq!(between(0, 10), 0); // knight hop, no line
        assert_eq!(between(0, 1), 0);
    }

    #[test]
    fn render_shows_set_squares() {
        let s = render(bit(0) | bit(63));
        assert!(s.starts_with(".......x\n"));
        assert!(s.ends_with("x.......\n"));
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..10 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_eq!(Rng::new(0).next_u64(), Rng::new(1).next_u64());
    }
}
