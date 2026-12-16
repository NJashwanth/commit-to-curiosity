//! tiny-chess: a chess engine from scratch.
//!
//! `bitboard` builds the attack tables (magic bitboards found at start-up),
//! `position` holds the board, FEN and Zobrist hashing, `moves` generates
//! moves and counts perft, `eval` scores positions, `search` runs alpha-beta,
//! `uci` speaks the Universal Chess Interface and `cli` is the `tchess` tool.
pub mod bitboard;
pub mod cli;
pub mod eval;
pub mod moves;
pub mod position;
pub mod search;
pub mod uci;
