//! A classic backtracking matcher: depth-first over the NFA, one path at a
//! time. Fast on friendly patterns, exponential on patterns like `(a?){n}a{n}`,
//! so it counts steps and gives up past a budget.
//!
//! Empty loops: a path that comes back to an instruction it already visited
//! without consuming a character is cut, the same rule the Pike VM applies,
//! so `(a*)*` terminates and both engines agree on captures.

use crate::compile::{Inst, Program};
use crate::input::{char_at, look_matches};
use crate::classes::contains_in;

/// The search ran out of steps before finishing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetExceeded {
    pub steps: u64,
}

impl std::fmt::Display for BudgetExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "backtracking gave up after {} steps", self.steps)
    }
}

impl std::error::Error for BudgetExceeded {}

/// What a search found, and how much work it took.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub slots: Option<Vec<Option<usize>>>,
    pub steps: u64,
}

enum Job {
    /// Resume at (pc, pos) inside empty-transition segment `seg`.
    Pc(usize, usize, u64),
    Restore(usize, Option<usize>),
    Unsee(usize, u64),
}

/// Search `text` from byte `start`. `anchored` only tries a match at `start`.
pub fn search(
    prog: &Program,
    text: &str,
    start: usize,
    anchored: bool,
    budget: u64,
) -> Result<Outcome, BudgetExceeded> {
    let mut steps = 0u64;
    let mut slots = vec![None; prog.slots];
    // seen[pc] == seg means this path visited pc since it last consumed a char
    let mut seen = vec![0u64; prog.insts.len()];
    let mut next_seg = 1u64;
    let mut stack: Vec<Job> = Vec::new();
    let mut at = start;
    loop {
        slots.iter_mut().for_each(|s| *s = None);
        stack.clear();
        stack.push(Job::Pc(prog.start, at, next_seg));
        next_seg += 1;
        while let Some(job) = stack.pop() {
            let (mut pc, mut pos, mut seg) = match job {
                Job::Restore(s, old) => {
                    slots[s] = old;
                    continue;
                }
                Job::Unsee(pc, old) => {
                    seen[pc] = old;
                    continue;
                }
                Job::Pc(pc, pos, seg) => (pc, pos, seg),
            };
            loop {
                steps += 1;
                if steps > budget {
                    return Err(BudgetExceeded { steps: budget });
                }
                if seen[pc] == seg {
                    break; // an empty loop back to where this path has been
                }
                stack.push(Job::Unsee(pc, seen[pc]));
                seen[pc] = seg;
                match &prog.insts[pc] {
                    Inst::Char(want) => match char_at(text, pos) {
                        Some(c) if c == *want => {
                            pc += 1;
                            pos += c.len_utf8();
                            seg = next_seg;
                            next_seg += 1;
                        }
                        _ => break,
                    },
                    Inst::Class(ranges) => match char_at(text, pos) {
                        Some(c) if contains_in(ranges, c) => {
                            pc += 1;
                            pos += c.len_utf8();
                            seg = next_seg;
                            next_seg += 1;
                        }
                        _ => break,
                    },
                    Inst::Split(a, b) => {
                        stack.push(Job::Pc(*b, pos, seg));
                        pc = *a;
                    }
                    Inst::Jmp(t) => pc = *t,
                    Inst::Save(s) => {
                        stack.push(Job::Restore(*s, slots[*s]));
                        slots[*s] = Some(pos);
                        pc += 1;
                    }
                    Inst::Look(l) => {
                        if look_matches(*l, text, pos) {
                            pc += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::Match => {
                        return Ok(Outcome {
                            slots: Some(slots),
                            steps,
                        })
                    }
                }
            }
        }
        if anchored {
            break;
        }
        match char_at(text, at) {
            Some(c) => at += c.len_utf8(),
            None => break,
        }
    }
    Ok(Outcome { slots: None, steps })
}
