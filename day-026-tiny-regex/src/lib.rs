//! tiny-regex: a regular expression engine written from scratch.
//!
//! The pipeline is pattern text -> AST (`ast`) -> Thompson NFA program
//! (`compile`) -> one of three matching engines.

pub mod ast;
pub mod backtrack;
pub mod classes;
pub mod cli;
pub mod compile;
pub mod dfa;
pub mod input;
pub mod pikevm;
pub mod regex;

pub use crate::regex::{Captures, Engine, Error, Match, Regex, RegexBuilder};
