//! The optimal Ate pairing on BN254, e: G1 x G2 -> GT (a subgroup of Fp12*).
//!
//! Miller loop over 6x + 2 with x = 4965661367192848881, then two extra
//! lines through pi(Q) and -pi^2(Q). Lines are evaluated with G2 kept in
//! affine coordinates on the twist: for the untwisted point (x' w^2, y' w^3)
//! the line through T with twist slope l, evaluated at P = (xp, yp), is
//!
//!   yp - l xp w + (l xT - yT) w^3,
//!
//! which is sparse in Fp12. Vertical lines (and the other factors that lie
//! in a proper subfield) are skipped because the final exponentiation sends
//! them to 1.
//!
//! The final exponentiation is f^((p^12 - 1)/r) split into the easy part
//! (p^6 - 1)(p^2 + 1) and the hard part (p^4 - p^2 + 1)/r. The hard part
//! uses the Fuentes-Castaneda et al. addition chain, which raises to a
//! fixed multiple 2x(6x^2 + 3x + 1) of the exponent; that multiple is prime
//! to r, so the result is still a bilinear, non-degenerate pairing.

use crate::curve::{g2_frobenius, G1Affine, G2Affine};
use crate::field::{Field, Fp};
use crate::tower::{Fp12, Fp2, Fp6};

/// The BN parameter x (positive for BN254).
pub const BN_X: u64 = 4965661367192848881;
/// 6x + 2, the optimal Ate loop count (65 bits).
pub const ATE_LOOP_COUNT: u128 = 29793968203157093288;

fn line(xp: Fp, yp: Fp, slope: Fp2, xt: Fp2, yt: Fp2) -> Fp12 {
    let c = Fp6::new(Fp2::new(yp, Fp::ZERO), Fp2::zero(), Fp2::zero());
    let d = Fp6::new(slope.mul_by_fp(-xp), slope * xt - yt, Fp2::zero());
    Fp12::new(c, d)
}

/// Tangent at T, evaluated at P. Returns (line, 2T).
fn double_step(t: &G2Affine, p: &G1Affine) -> (Fp12, G2Affine) {
    let x2 = t.x.square();
    let slope = (x2.double() + x2) * t.y.double().inverse().expect("y != 0 on odd-order points");
    let x3 = slope.square() - t.x.double();
    let y3 = slope * (t.x - x3) - t.y;
    (line(p.x, p.y, slope, t.x, t.y), G2Affine::new_unchecked(x3, y3))
}

/// Line through T and Q, evaluated at P. Returns (line, T + Q).
fn add_step(t: &G2Affine, q: &G2Affine, p: &G1Affine) -> (Fp12, G2Affine) {
    if t.infinity {
        return (Fp12::one(), *q);
    }
    if t.x == q.x {
        if t.y == q.y {
            return double_step(t, p);
        }
        // vertical line: lies in Fp6, killed by the final exponentiation
        return (Fp12::one(), G2Affine::identity());
    }
    let slope = (q.y - t.y) * (q.x - t.x).inverse().unwrap();
    let x3 = slope.square() - t.x - q.x;
    let y3 = slope * (t.x - x3) - t.y;
    (line(p.x, p.y, slope, t.x, t.y), G2Affine::new_unchecked(x3, y3))
}

/// The product of Miller loops f_{6x+2,Q}(P) * lines, sharing the squarings.
pub fn multi_miller_loop(pairs: &[(G1Affine, G2Affine)]) -> Fp12 {
    let pairs: Vec<_> = pairs.iter().filter(|(p, q)| !p.infinity && !q.infinity).collect();
    let mut ts: Vec<G2Affine> = pairs.iter().map(|(_, q)| *q).collect();
    let mut f = Fp12::one();
    let top = 127 - ATE_LOOP_COUNT.leading_zeros();
    for i in (0..top).rev() {
        f = f.square();
        for (k, (p, _)) in pairs.iter().enumerate() {
            let (l, t2) = double_step(&ts[k], p);
            f *= l;
            ts[k] = t2;
        }
        if (ATE_LOOP_COUNT >> i) & 1 == 1 {
            for (k, (p, q)) in pairs.iter().enumerate() {
                let (l, t2) = add_step(&ts[k], q, p);
                f *= l;
                ts[k] = t2;
            }
        }
    }
    for (k, (p, q)) in pairs.iter().enumerate() {
        let q1 = g2_frobenius(q);
        let q2 = g2_frobenius(&q1).neg();
        let (l1, t1) = add_step(&ts[k], &q1, p);
        let (l2, _) = add_step(&t1, &q2, p);
        f = f * l1 * l2;
    }
    f
}

/// f^-x for f in the cyclotomic subgroup (inverse = conjugate).
fn exp_by_neg_x(f: &Fp12) -> Fp12 {
    f.pow_u64(BN_X).conjugate()
}

pub fn final_exponentiation(f: &Fp12) -> Fp12 {
    // easy part: f^((p^6 - 1)(p^2 + 1))
    let f1 = f.conjugate() * f.inverse().expect("Miller loop output is non-zero");
    let r = f1.frobenius_n(2) * f1;

    // hard part
    let y0 = exp_by_neg_x(&r);
    let y1 = y0.square();
    let y2 = y1.square();
    let y3 = y2 * y1;
    let y4 = exp_by_neg_x(&y3);
    let y5 = y4.square();
    let y6 = exp_by_neg_x(&y5);
    let y3 = y3.conjugate();
    let y6 = y6.conjugate();
    let y7 = y6 * y4;
    let y8 = y7 * y3;
    let y9 = y8 * y1;
    let y10 = y8 * y4;
    let y11 = y10 * r;
    let y13 = y9.frobenius() * y11;
    let y14 = y8.frobenius_n(2) * y13;
    let y15 = (r.conjugate() * y9).frobenius_n(3);
    y15 * y14
}

pub fn pairing(p: &G1Affine, q: &G2Affine) -> Fp12 {
    final_exponentiation(&multi_miller_loop(&[(*p, *q)]))
}

/// prod e(P_i, Q_i) == 1, with one final exponentiation.
pub fn pairing_check(pairs: &[(G1Affine, G2Affine)]) -> bool {
    final_exponentiation(&multi_miller_loop(pairs)) == Fp12::one()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint;
    use crate::curve::{G1, G2};
    use crate::field::Fr;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn bilinear_and_non_degenerate() {
        let mut rng = StdRng::seed_from_u64(11);
        let g1 = G1::generator();
        let g2 = G2::generator();
        let e = pairing(&g1.to_affine(), &g2.to_affine());
        assert_ne!(e, Fp12::one());
        assert_eq!(e.pow(&Fr::MODULUS), Fp12::one()); // lands in GT
        for _ in 0..3 {
            let a = Fr::random(&mut rng);
            let b = Fr::random(&mut rng);
            let lhs = pairing(&g1.mul(&a).to_affine(), &g2.mul(&b).to_affine());
            assert_eq!(lhs, e.pow(&(a * b).to_canonical()));
            // and e(aP, Q) = e(P, aQ)
            let x = pairing(&g1.mul(&a).to_affine(), &g2.to_affine());
            let y = pairing(&g1.to_affine(), &g2.mul(&a).to_affine());
            assert_eq!(x, y);
        }
        // linear in each argument
        let p1 = G1::random(&mut rng);
        let p2 = G1::random(&mut rng);
        let q = G2::random(&mut rng).to_affine();
        assert_eq!(
            pairing(&p1.add(&p2).to_affine(), &q),
            pairing(&p1.to_affine(), &q) * pairing(&p2.to_affine(), &q)
        );
        // infinity pairs to 1
        assert_eq!(pairing(&G1Affine::identity(), &q), Fp12::one());
        assert_eq!(pairing(&p1.to_affine(), &G2Affine::identity()), Fp12::one());
    }

    #[test]
    fn final_exponentiation_matches_the_direct_power() {
        // f^((p^12 - 1)/r * 2x(6x^2 + 3x + 1)) computed by plain square and multiply
        let p = Fp::MODULUS.to_vec();
        let mut p12 = vec![1u64];
        for _ in 0..12 {
            p12 = bigint::mul_vec(&p12, &p);
        }
        let (q, rem) = bigint::div_vec(&bigint::sub_small_vec(&p12, 1), &Fr::MODULUS);
        assert_eq!(rem, vec![0]);
        let m = [0x2e5d4e223ddedaf4u64, 0x1ea96b02d9d9e38d, 0x3bec47df15e307c8];
        let e = bigint::mul_vec(&q, &m);
        let mut rng = StdRng::seed_from_u64(12);
        let f = Fp12::random(&mut rng);
        assert_eq!(final_exponentiation(&f), f.pow(&e));
    }

    #[test]
    fn pairing_check_product() {
        let mut rng = StdRng::seed_from_u64(13);
        let a = Fr::random(&mut rng);
        let b = Fr::random(&mut rng);
        let p = G1::generator().mul(&a).to_affine();
        let q = G2::generator().mul(&b).to_affine();
        let p2 = G1::generator().mul(&(a * b)).neg().to_affine();
        // e(aG1, bG2) * e(-abG1, G2) = 1
        assert!(pairing_check(&[(p, q), (p2, G2::generator().to_affine())]));
        assert!(!pairing_check(&[(p, q)]));
        assert!(pairing_check(&[]));
        // pairing T == Q in the add step (doubling branch) is exercised by Q = T
        let t = G2::generator().to_affine();
        let (l, t2) = add_step(&t, &t, &p);
        let (l2, t3) = double_step(&t, &p);
        assert_eq!((l, t2), (l2, t3));
        let (l, o) = add_step(&t, &t.neg(), &p);
        assert!(o.infinity && l == Fp12::one());
        let (l, t4) = add_step(&G2Affine::identity(), &t, &p);
        assert!(l == Fp12::one() && t4 == t);
    }
}
