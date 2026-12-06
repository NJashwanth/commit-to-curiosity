//! Brute force: try all 2^n assignments. The oracle for small formulas.

use crate::cnf::Cnf;
use crate::SolveResult;

/// Largest formula brute force will accept.
pub const MAX_VARS: usize = 24;

/// Returns the first model in counting order, or `Unsat`.
pub fn solve(cnf: &Cnf) -> SolveResult {
    assert!(cnf.num_vars <= MAX_VARS, "brute force is limited to {MAX_VARS} variables");
    let n = cnf.num_vars;
    let mut model = vec![false; n];
    for bits in 0u64..(1u64 << n) {
        for (v, m) in model.iter_mut().enumerate() {
            *m = bits >> v & 1 == 1;
        }
        if cnf.is_satisfied_by(&model) {
            return SolveResult::Sat(model);
        }
    }
    SolveResult::Unsat
}

/// Counts every model (over all `num_vars` variables).
pub fn count_models(cnf: &Cnf) -> u64 {
    assert!(cnf.num_vars <= MAX_VARS, "brute force is limited to {MAX_VARS} variables");
    let n = cnf.num_vars;
    let mut model = vec![false; n];
    let mut count = 0;
    for bits in 0u64..(1u64 << n) {
        for (v, m) in model.iter_mut().enumerate() {
            *m = bits >> v & 1 == 1;
        }
        if cnf.is_satisfied_by(&model) {
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_cases() {
        let mut cnf = Cnf::new(2);
        cnf.add_dimacs(&[1, 2]);
        cnf.add_dimacs(&[-1]);
        assert_eq!(solve(&cnf), SolveResult::Sat(vec![false, true]));
        assert_eq!(count_models(&cnf), 1);
        cnf.add_dimacs(&[-2]);
        assert_eq!(solve(&cnf), SolveResult::Unsat);
        assert_eq!(count_models(&Cnf::new(3)), 8);
    }

    #[test]
    #[should_panic]
    fn too_big() {
        solve(&Cnf::new(MAX_VARS + 1));
    }

    #[test]
    #[should_panic]
    fn too_big_to_count() {
        count_models(&Cnf::new(MAX_VARS + 1));
    }
}
