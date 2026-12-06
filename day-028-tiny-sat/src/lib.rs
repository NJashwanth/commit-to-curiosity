//! tiny-sat: a CDCL SAT solver from scratch.

pub mod brute;
pub mod cli;
pub mod cnf;
pub mod dpll;
pub mod drat;
pub mod encode;
pub mod heap;
pub mod lit;
pub mod proof;
pub mod rng;
pub mod solver;

pub use cnf::Cnf;
pub use lit::{Lit, Var};

/// The answer to a satisfiability question.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SolveResult {
    /// Satisfiable, with a model indexed by variable.
    Sat(Vec<bool>),
    /// Unsatisfiable.
    Unsat,
    /// Gave up (budget exhausted).
    Unknown,
}

impl SolveResult {
    pub fn is_sat(&self) -> bool {
        matches!(self, SolveResult::Sat(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_sat() {
        assert!(SolveResult::Sat(vec![]).is_sat());
        assert!(!SolveResult::Unsat.is_sat());
        assert!(!SolveResult::Unknown.is_sat());
    }
}
