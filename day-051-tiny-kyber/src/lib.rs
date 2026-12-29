//! tiny-kyber: ML-KEM (FIPS 203) from scratch.
//!
//! Only Keccak (SHA3-256, SHA3-512, SHAKE128, SHAKE256) comes from a crate.

pub mod acvp;
pub mod cli;
pub mod encode;
pub mod field;
pub mod kpke;
pub mod mlkem;
pub mod ntt;
pub mod params;
pub mod poly;
pub mod sampling;
