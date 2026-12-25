//! tiny-zstd: Zstandard (RFC 8878) from scratch, standard library only.
//!
//! The pieces, bottom up: xxHash64 for the content checksum, the little-endian
//! forward and backward bit streams, finite state entropy (tANS) tables,
//! Huffman literals, the sequence codes, frames and blocks, dictionaries, and
//! an encoder with three match finders (a hash table, hash chains with lazy
//! matching, and a price-driven optimal parser).

pub mod bits;
pub mod decode;
pub mod dict;
pub mod encode;
pub mod error;
pub mod frame;
pub mod fse;
pub mod huffman;
pub mod matcher;
pub mod tables;
pub mod xxhash;

pub use error::{Error, Result};

pub use decode::decompress;
pub use dict::Dictionary;
pub use encode::{compress, compress_with, Options};
