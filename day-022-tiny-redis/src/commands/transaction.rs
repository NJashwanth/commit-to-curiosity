//! Command table entries for MULTI, EXEC and DISCARD. The queueing itself lives
//! in [`Session`](crate::session::Session), which owns the per-client state.

use super::{special, SessionCmd, Spec};

pub const COMMANDS: &[Spec] = &[
    special("multi", 1, SessionCmd::Multi),
    special("exec", 1, SessionCmd::Exec),
    special("discard", 1, SessionCmd::Discard),
];
