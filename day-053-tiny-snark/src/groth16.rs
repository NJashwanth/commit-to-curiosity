//! Groth16 ("On the Size of Pairing-based Non-interactive Arguments",
//! EUROCRYPT 2016) over BN254.
//!
//! Setup samples the toxic waste tau, alpha, beta, gamma, delta and
//! publishes group encodings of the QAP polynomials at tau. A proof is three
//! group elements (A in G1, B in G2, C in G1), and verification is one
//! product of four pairings:
//!
//!   e(-A, B) e(alpha, beta) e(vk_x, gamma) e(C, delta) = 1,
//!   vk_x = sum_{j <= l} x_j [(beta u_j + alpha v_j + w_j) / gamma]_1.

use crate::curve::{batch_normalize, msm, FixedBase, G1Affine, G2Affine, G1, G2};
use crate::field::{Field, Fr};
use crate::pairing::pairing_check;
use crate::qap::{compute_h, domain_for, evaluate_at};
use crate::r1cs::R1cs;
use rand::Rng;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyingKey {
    pub alpha_g1: G1Affine,
    pub beta_g2: G2Affine,
    pub gamma_g2: G2Affine,
    pub delta_g2: G2Affine,
    /// [(beta u_j + alpha v_j + w_j) / gamma]_1 for the constant and the publics.
    pub ic: Vec<G1Affine>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvingKey {
    pub vk: VerifyingKey,
    pub beta_g1: G1Affine,
    pub delta_g1: G1Affine,
    /// [u_j(tau)]_1 for all wires
    pub a_query: Vec<G1Affine>,
    /// [v_j(tau)]_1 and [v_j(tau)]_2 for all wires
    pub b_g1_query: Vec<G1Affine>,
    pub b_g2_query: Vec<G2Affine>,
    /// [tau^i Z(tau) / delta]_1 for i < n - 1
    pub h_query: Vec<G1Affine>,
    /// [(beta u_j + alpha v_j + w_j) / delta]_1 for the private wires
    pub l_query: Vec<G1Affine>,
    /// The circuit, needed by the prover to compute h.
    pub r1cs: R1cs,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub a: G1Affine,
    pub b: G2Affine,
    pub c: G1Affine,
}

/// The secrets of a setup. Anyone who knows them can forge proofs, so
/// `setup` samples and drops them; tests pass fixed ones.
#[derive(Copy, Clone, Debug)]
pub struct Trapdoor {
    pub tau: Fr,
    pub alpha: Fr,
    pub beta: Fr,
    pub gamma: Fr,
    pub delta: Fr,
}

impl Trapdoor {
    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let nz = |rng: &mut R| loop {
            let x = Fr::random(rng);
            if !x.is_zero() {
                return x;
            }
        };
        Trapdoor { tau: nz(rng), alpha: nz(rng), beta: nz(rng), gamma: nz(rng), delta: nz(rng) }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The witness does not satisfy constraint k (usize::MAX: wrong length).
    Unsatisfied(usize),
    /// tau happened to land on the domain; resample.
    BadTrapdoor,
    CircuitTooLarge,
}

pub fn setup<R: Rng + ?Sized>(r1cs: &R1cs, rng: &mut R) -> Result<ProvingKey, Error> {
    setup_with(r1cs, &Trapdoor::random(rng))
}

pub fn setup_with(r1cs: &R1cs, t: &Trapdoor) -> Result<ProvingKey, Error> {
    let domain = domain_for(r1cs).ok_or(Error::CircuitTooLarge)?;
    let q = evaluate_at(r1cs, &domain, t.tau);
    if q.z_tau.is_zero() {
        return Err(Error::BadTrapdoor);
    }
    let g1 = FixedBase::new(&G1::generator(), 8);
    let g2 = FixedBase::new(&G2::generator(), 8);
    let gamma_inv = t.gamma.inverse().unwrap();
    let delta_inv = t.delta.inverse().unwrap();

    let npub = r1cs.num_public;
    let k: Vec<Fr> = (0..r1cs.num_vars()).map(|j| t.beta * q.u[j] + t.alpha * q.v[j] + q.w[j]).collect();
    let ic_s: Vec<Fr> = k[..=npub].iter().map(|x| *x * gamma_inv).collect();
    let l_s: Vec<Fr> = k[npub + 1..].iter().map(|x| *x * delta_inv).collect();
    let mut h_s = Vec::with_capacity(domain.size - 1);
    let mut acc = q.z_tau * delta_inv;
    for _ in 0..domain.size - 1 {
        h_s.push(acc);
        acc *= t.tau;
    }

    let vk = VerifyingKey {
        alpha_g1: g1.mul(&t.alpha).to_affine(),
        beta_g2: g2.mul(&t.beta).to_affine(),
        gamma_g2: g2.mul(&t.gamma).to_affine(),
        delta_g2: g2.mul(&t.delta).to_affine(),
        ic: g1.mul_many(&ic_s),
    };
    Ok(ProvingKey {
        beta_g1: g1.mul(&t.beta).to_affine(),
        delta_g1: g1.mul(&t.delta).to_affine(),
        a_query: g1.mul_many(&q.u),
        b_g1_query: g1.mul_many(&q.v),
        b_g2_query: g2.mul_many(&q.v),
        h_query: g1.mul_many(&h_s),
        l_query: g1.mul_many(&l_s),
        vk,
        r1cs: r1cs.clone(),
    })
}

pub fn prove<R: Rng + ?Sized>(pk: &ProvingKey, z: &[Fr], rng: &mut R) -> Result<Proof, Error> {
    pk.r1cs.is_satisfied(z).map_err(Error::Unsatisfied)?;
    Ok(prove_unchecked(pk, z, Fr::random(rng), Fr::random(rng)))
}

/// The prover's computation without the satisfiability check, with explicit
/// blinding r and s. Used by the soundness tests to show that a proof built
/// from a bad witness does not verify.
pub fn prove_unchecked(pk: &ProvingKey, z: &[Fr], r: Fr, s: Fr) -> Proof {
    let domain = domain_for(&pk.r1cs).unwrap();
    let (h, _) = compute_h(&pk.r1cs, &domain, z);
    let npub = pk.r1cs.num_public;

    let a = msm(&pk.a_query, z)
        .add_affine(&pk.vk.alpha_g1)
        .add(&pk.delta_g1.to_projective().mul(&r));
    let b2 = msm(&pk.b_g2_query, z)
        .add_affine(&pk.vk.beta_g2)
        .add(&pk.vk.delta_g2.to_projective().mul(&s));
    let b1 = msm(&pk.b_g1_query, z)
        .add_affine(&pk.beta_g1)
        .add(&pk.delta_g1.to_projective().mul(&s));
    let c = msm(&pk.l_query, &z[npub + 1..])
        .add(&msm(&pk.h_query, &h))
        .add(&a.mul(&s))
        .add(&b1.mul(&r))
        .sub(&pk.delta_g1.to_projective().mul(&(r * s)));
    let pts = batch_normalize(&[a, c]);
    Proof { a: pts[0], b: b2.to_affine(), c: pts[1] }
}

/// vk_x = IC_0 + sum x_i IC_i
pub fn public_input_point(vk: &VerifyingKey, public: &[Fr]) -> Option<G1Affine> {
    if public.len() + 1 != vk.ic.len() {
        return None;
    }
    Some(msm(&vk.ic[1..], public).add_affine(&vk.ic[0]).to_affine())
}

pub fn verify(vk: &VerifyingKey, public: &[Fr], proof: &Proof) -> bool {
    let ok_points = proof.a.is_on_curve()
        && proof.c.is_on_curve()
        && proof.b.is_on_curve()
        && proof.b.is_in_subgroup();
    if !ok_points {
        return false;
    }
    let Some(vk_x) = public_input_point(vk, public) else {
        return false;
    };
    pairing_check(&[
        (proof.a.neg(), proof.b),
        (vk.alpha_g1, vk.beta_g2),
        (vk_x, vk.gamma_g2),
        (proof.c, vk.delta_g2),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::r1cs::{bench_circuit, mul, Builder, LinearCombination, Variable};
    use rand::{rngs::StdRng, SeedableRng};

    /// Public out = x^3 + x + 5 with private x (the classic Vitalik example).
    fn cubic(x: u64) -> (R1cs, Vec<Fr>) {
        let mut cs = Builder::new();
        let xv = Fr::from_u64(x);
        let out = cs.alloc_public(xv * xv * xv + xv + Fr::from_u64(5));
        let x = cs.alloc_private(xv);
        let x2 = mul(&mut cs, &x.into(), &x.into());
        let x3 = mul(&mut cs, &x2.into(), &x.into());
        let lhs = LinearCombination::from(x3) + x.into() + LinearCombination::constant(Fr::from_u64(5));
        cs.enforce(lhs, Variable::One.into(), out.into());
        cs.finish()
    }

    #[test]
    fn completeness() {
        let mut rng = StdRng::seed_from_u64(40);
        let (r1cs, z) = cubic(3);
        assert_eq!(z[1], Fr::from_u64(35));
        let pk = setup(&r1cs, &mut rng).unwrap();
        assert_eq!(pk.vk.ic.len(), 2);
        assert_eq!(pk.l_query.len(), r1cs.num_private);
        for _ in 0..3 {
            let proof = prove(&pk, &z, &mut rng).unwrap();
            assert!(verify(&pk.vk, &z[1..2], &proof));
        }
        let (r1cs, z) = bench_circuit(50, Fr::from_u64(7));
        let pk = setup(&r1cs, &mut rng).unwrap();
        let proof = prove(&pk, &z, &mut rng).unwrap();
        assert!(verify(&pk.vk, &z[1..2], &proof));
    }

    #[test]
    fn soundness_checks() {
        let mut rng = StdRng::seed_from_u64(41);
        let (r1cs, z) = cubic(3);
        let pk = setup(&r1cs, &mut rng).unwrap();
        let proof = prove(&pk, &z, &mut rng).unwrap();
        let public = [z[1]];

        // wrong public input
        assert!(!verify(&pk.vk, &[Fr::from_u64(36)], &proof));
        // wrong number of public inputs
        assert!(!verify(&pk.vk, &[], &proof));
        assert!(public_input_point(&pk.vk, &[]).is_none());

        // tampered proof elements
        let g1 = G1::generator();
        let mut t = proof;
        t.a = t.a.to_projective().add(&g1).to_affine();
        assert!(!verify(&pk.vk, &public, &t));
        let mut t = proof;
        t.c = t.c.to_projective().add(&g1).to_affine();
        assert!(!verify(&pk.vk, &public, &t));
        let mut t = proof;
        t.b = t.b.to_projective().double().to_affine();
        assert!(!verify(&pk.vk, &public, &t));
        // swapping A and C
        let t = Proof { a: proof.c, b: proof.b, c: proof.a };
        assert!(!verify(&pk.vk, &public, &t));
        // points off the curve are rejected before any pairing
        let mut t = proof;
        t.a = G1Affine::new_unchecked(t.a.x, t.a.y + crate::field::Fp::ONE);
        assert!(!verify(&pk.vk, &public, &t));

        // wrong witness: the honest prover refuses ...
        let mut bad = z.clone();
        bad[2] = Fr::from_u64(4); // claims x = 4 for out = 35
        assert!(matches!(prove(&pk, &bad, &mut rng), Err(Error::Unsatisfied(_))));
        // ... and running the prover anyway gives a proof that does not verify
        let forged = prove_unchecked(&pk, &bad, Fr::from_u64(1), Fr::from_u64(2));
        assert!(!verify(&pk.vk, &public, &forged));
        // nor does a self-consistent witness for a different statement verify
        // against this public input
        let (_, z4) = cubic(4);
        let other = prove(&pk, &z4, &mut rng).unwrap();
        assert!(verify(&pk.vk, &[z4[1]], &other));
        assert!(!verify(&pk.vk, &public, &other));
    }

    #[test]
    fn fixed_trapdoor_and_errors() {
        let (r1cs, z) = cubic(2);
        let d = crate::qap::domain_for(&r1cs).unwrap();
        let mut t = Trapdoor {
            tau: d.elements()[1],
            alpha: Fr::from_u64(2),
            beta: Fr::from_u64(3),
            gamma: Fr::from_u64(5),
            delta: Fr::from_u64(7),
        };
        assert_eq!(setup_with(&r1cs, &t), Err(Error::BadTrapdoor));
        t.tau = Fr::from_u64(11);
        let pk = setup_with(&r1cs, &t).unwrap();
        // with a known trapdoor the keys are deterministic
        assert_eq!(pk.vk.alpha_g1.to_projective(), G1::generator().mul(&Fr::from_u64(2)));
        let p1 = prove_unchecked(&pk, &z, Fr::from_u64(1), Fr::from_u64(1));
        let p2 = prove_unchecked(&pk, &z, Fr::from_u64(1), Fr::from_u64(1));
        assert_eq!(p1, p2);
        assert!(verify(&pk.vk, &z[1..2], &p1));
        // blinding changes the proof but not its validity
        let p3 = prove_unchecked(&pk, &z, Fr::from_u64(9), Fr::from_u64(10));
        assert_ne!(p1, p3);
        assert!(verify(&pk.vk, &z[1..2], &p3));
        assert_eq!(prove(&pk, &z[..2], &mut rand::thread_rng()), Err(Error::Unsatisfied(usize::MAX)));
    }
}
