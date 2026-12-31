//! R1CS to QAP (quadratic arithmetic program).
//!
//! Put constraint k on the domain point omega^k. Wire j gets three
//! polynomials u_j, v_j, w_j with u_j(omega^k) = A[k][j] (and likewise for B
//! and C). Then z satisfies the R1CS exactly when
//!
//!   (sum z_j u_j(X)) (sum z_j v_j(X)) - sum z_j w_j(X) = h(X) Z(X)
//!
//! for some h, where Z(X) = X^n - 1 vanishes on the domain.
//!
//! As in libsnark, arkworks and snarkjs, one extra row z_j * 0 = 0 is added
//! for the constant and each public input. It is always satisfied, but it
//! makes the u_j of the public wires linearly independent, which the
//! Groth16 soundness proof needs.

use crate::field::{Field, Fr};
use crate::poly::Domain;
use crate::r1cs::{eval_lc, R1cs};

/// Total rows: the constraints plus the public-input rows.
pub fn num_rows(r1cs: &R1cs) -> usize {
    r1cs.constraints.len() + r1cs.num_public + 1
}

pub fn domain_for(r1cs: &R1cs) -> Option<Domain> {
    Domain::new(num_rows(r1cs))
}

pub struct QapAtTau {
    pub u: Vec<Fr>,
    pub v: Vec<Fr>,
    pub w: Vec<Fr>,
    pub z_tau: Fr,
}

/// u_j(tau), v_j(tau), w_j(tau) for every wire, plus Z(tau).
pub fn evaluate_at(r1cs: &R1cs, domain: &Domain, tau: Fr) -> QapAtTau {
    let l = domain.lagrange_at(tau);
    let nv = r1cs.num_vars();
    let mut u = vec![Fr::ZERO; nv];
    let mut v = vec![Fr::ZERO; nv];
    let mut w = vec![Fr::ZERO; nv];
    for (k, c) in r1cs.constraints.iter().enumerate() {
        for (j, coef) in &c.a {
            u[*j] += *coef * l[k];
        }
        for (j, coef) in &c.b {
            v[*j] += *coef * l[k];
        }
        for (j, coef) in &c.c {
            w[*j] += *coef * l[k];
        }
    }
    let m = r1cs.constraints.len();
    for j in 0..=r1cs.num_public {
        u[j] += l[m + j];
    }
    QapAtTau { u, v, w, z_tau: domain.vanishing_at(tau) }
}

/// The evaluations of <A_k, z>, <B_k, z>, <C_k, z> over the domain.
pub fn row_evaluations(r1cs: &R1cs, domain: &Domain, z: &[Fr]) -> (Vec<Fr>, Vec<Fr>, Vec<Fr>) {
    let n = domain.size;
    let mut a = vec![Fr::ZERO; n];
    let mut b = vec![Fr::ZERO; n];
    let mut c = vec![Fr::ZERO; n];
    for (k, row) in r1cs.constraints.iter().enumerate() {
        a[k] = eval_lc(&row.a, z);
        b[k] = eval_lc(&row.b, z);
        c[k] = eval_lc(&row.c, z);
    }
    let m = r1cs.constraints.len();
    for j in 0..=r1cs.num_public {
        a[m + j] = z[j];
    }
    (a, b, c)
}

/// h(X) = (A(X) B(X) - C(X)) / Z(X), computed on the coset g * <omega>
/// where Z is the non-zero constant g^n - 1. Returns n - 1 coefficients
/// (deg h <= n - 2) and whether the division was exact, which it is iff z
/// satisfies the R1CS.
pub fn compute_h(r1cs: &R1cs, domain: &Domain, z: &[Fr]) -> (Vec<Fr>, bool) {
    let (mut a, mut b, mut c) = row_evaluations(r1cs, domain, z);
    for p in [&mut a, &mut b, &mut c] {
        domain.intt(p);
        domain.coset_ntt(p);
    }
    let z_coset_inv = domain.vanishing_at(domain.coset).inverse().unwrap();
    let mut h: Vec<Fr> = (0..domain.size).map(|i| (a[i] * b[i] - c[i]) * z_coset_inv).collect();
    domain.coset_intt(&mut h);
    let exact = h[domain.size - 1].is_zero();
    h.truncate(domain.size - 1);
    (h, exact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::evaluate;
    use crate::r1cs::bench_circuit;
    use rand::{rngs::StdRng, SeedableRng};

    fn dot(a: &[Fr], b: &[Fr]) -> Fr {
        a.iter().zip(b).fold(Fr::ZERO, |acc, (x, y)| acc + *x * *y)
    }

    #[test]
    fn divisibility_holds_exactly_for_satisfying_witnesses() {
        let mut rng = StdRng::seed_from_u64(30);
        let (r1cs, z) = bench_circuit(20, Fr::from_u64(2));
        let d = domain_for(&r1cs).unwrap();
        assert_eq!(num_rows(&r1cs), 22);
        assert_eq!(d.size, 32);
        let (h, exact) = compute_h(&r1cs, &d, &z);
        assert!(exact);
        assert_eq!(h.len(), 31);
        for _ in 0..3 {
            let tau = Fr::random(&mut rng);
            let q = evaluate_at(&r1cs, &d, tau);
            let lhs = dot(&z, &q.u) * dot(&z, &q.v) - dot(&z, &q.w);
            assert_eq!(lhs, evaluate(&h, tau) * q.z_tau);
        }
        // a wrong witness leaves a remainder
        let mut bad = z.clone();
        bad[5] += Fr::ONE;
        assert!(r1cs.is_satisfied(&bad).is_err());
        let (_, exact) = compute_h(&r1cs, &d, &bad);
        assert!(!exact);
    }

    #[test]
    fn public_rows_make_input_polynomials_independent() {
        // u_0 and u_1 are non-zero even when the constant and the public
        // wire never appear in an A row.
        let (r1cs, _) = bench_circuit(4, Fr::from_u64(2));
        let d = domain_for(&r1cs).unwrap();
        let q = evaluate_at(&r1cs, &d, Fr::from_u64(12345));
        assert!(!q.u[0].is_zero() && !q.u[1].is_zero());
        assert_ne!(q.u[0], q.u[1]);
    }
}
