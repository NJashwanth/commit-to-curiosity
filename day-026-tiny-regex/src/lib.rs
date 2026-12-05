//! tiny-regex: a regular expression engine written from scratch.
//!
//! The pipeline is pattern text -> AST (`ast`) -> Thompson NFA program
//! (`compile`) -> one of three matching engines.

pub mod ast;
pub mod classes;
pub mod compile;
