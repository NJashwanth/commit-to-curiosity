//! tiny-diff: line diffs from scratch.
//!
//! The pipeline follows git's xdiff library: split both files into lines,
//! give every distinct line a class number, run one of three algorithms
//! (Myers, patience or histogram) to mark changed lines, slide each block
//! of changes to its most readable position, and print unified hunks.

pub mod lines;
pub mod lcs;
pub mod myers;
pub mod patience;
pub mod histogram;
pub mod compact;
pub mod diff;
pub mod unified;
pub mod patch;
pub mod merge;
