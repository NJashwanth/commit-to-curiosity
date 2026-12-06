//! Property tests: the solver against brute force, with every UNSAT answer
//! backed by a proof that the checker accepts.

use proptest::prelude::*;
use tiny_sat::proof::{ProofWriter, SharedBuf};
use tiny_sat::solver::{Config, Solver};
use tiny_sat::{brute, drat, Cnf, Lit, SolveResult};

fn cnf_strategy() -> impl Strategy<Value = Cnf> {
    (1usize..=12).prop_flat_map(|n| {
        let lit = (0..n as u32, any::<bool>()).prop_map(|(v, neg)| Lit::new(v, neg));
        prop::collection::vec(prop::collection::vec(lit, 1..=4), 0..=60).prop_map(move |clauses| Cnf {
            num_vars: n,
            clauses,
        })
    })
}

fn config_strategy() -> impl Strategy<Value = Config> {
    (any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>(), 1u64..20, 1u64..20).prop_map(
        |(restarts, phase_saving, minimize, reduce_db, restart_unit, first_reduce)| Config {
            restarts,
            phase_saving,
            minimize,
            reduce_db,
            restart_unit,
            first_reduce,
            reduce_inc: 1,
            ..Config::default()
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(3000))]

    #[test]
    fn cdcl_matches_brute_force_and_proves_unsat(cnf in cnf_strategy(), cfg in config_strategy()) {
        let buf = SharedBuf::new();
        let mut s = Solver::new(cfg);
        s.set_proof(ProofWriter::new(Box::new(buf.clone())));
        s.reserve_vars(cnf.num_vars);
        for c in &cnf.clauses {
            if !s.add_clause(c) {
                break;
            }
        }
        let r = s.solve();
        s.take_proof().unwrap().finish().unwrap();
        match (&r, brute::solve(&cnf)) {
            (SolveResult::Sat(m), SolveResult::Sat(_)) => prop_assert!(cnf.is_satisfied_by(m)),
            (SolveResult::Unsat, SolveResult::Unsat) => {
                let checked = drat::check(&cnf, &buf.contents());
                prop_assert!(checked.is_ok(), "{:?}", checked);
            }
            (a, b) => prop_assert!(false, "cdcl {:?} vs brute {:?}", a, b),
        }
    }

    #[test]
    fn dpll_matches_brute_force(cnf in cnf_strategy()) {
        let (r, _) = tiny_sat::dpll::solve(&cnf, None);
        prop_assert_eq!(r.is_sat(), brute::solve(&cnf).is_sat());
    }

    #[test]
    fn dimacs_round_trips(cnf in cnf_strategy()) {
        prop_assert_eq!(Cnf::parse_dimacs(&cnf.to_dimacs()).unwrap(), cnf);
    }
}
