//! Polynomials in R_q and vectors of them, the module elements of ML-KEM.

use crate::field::{add, sub};
use crate::ntt::{intt, multiply_ntts, ntt};
use crate::params::N;

/// A polynomial with 256 coefficients in [0, q). Whether it is in normal or
/// NTT form is tracked by the caller, as in FIPS 203 (hats on the names).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Poly(pub [u16; N]);

impl Default for Poly {
    fn default() -> Self {
        Poly([0; N])
    }
}

impl Poly {
    /// The zero polynomial.
    pub fn zero() -> Self {
        Self::default()
    }

    /// Coefficient-wise sum.
    pub fn add(&self, o: &Poly) -> Poly {
        let mut r = [0u16; N];
        for i in 0..N {
            r[i] = add(self.0[i], o.0[i]);
        }
        Poly(r)
    }

    /// Coefficient-wise difference.
    pub fn sub(&self, o: &Poly) -> Poly {
        let mut r = [0u16; N];
        for i in 0..N {
            r[i] = sub(self.0[i], o.0[i]);
        }
        Poly(r)
    }

    /// Forward NTT, returning the transformed copy.
    pub fn ntt(&self) -> Poly {
        let mut f = self.0;
        ntt(&mut f);
        Poly(f)
    }

    /// Inverse NTT, returning the transformed copy.
    pub fn intt(&self) -> Poly {
        let mut f = self.0;
        intt(&mut f);
        Poly(f)
    }

    /// Product of two polynomials that are both in NTT form.
    pub fn mul_ntt(&self, o: &Poly) -> Poly {
        Poly(multiply_ntts(&self.0, &o.0))
    }
}

/// A vector of k polynomials.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PolyVec(pub Vec<Poly>);

impl PolyVec {
    /// k zero polynomials.
    pub fn zero(k: usize) -> Self {
        PolyVec(vec![Poly::zero(); k])
    }

    /// Module rank.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// True for the empty vector.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Element-wise sum.
    pub fn add(&self, o: &PolyVec) -> PolyVec {
        PolyVec(self.0.iter().zip(&o.0).map(|(a, b)| a.add(b)).collect())
    }

    /// NTT of every element.
    pub fn ntt(&self) -> PolyVec {
        PolyVec(self.0.iter().map(Poly::ntt).collect())
    }

    /// Inverse NTT of every element.
    pub fn intt(&self) -> PolyVec {
        PolyVec(self.0.iter().map(Poly::intt).collect())
    }

    /// Inner product sum_i a_i * b_i, all in NTT form.
    pub fn dot_ntt(&self, o: &PolyVec) -> Poly {
        let mut acc = Poly::zero();
        for (a, b) in self.0.iter().zip(&o.0) {
            acc = acc.add(&a.mul_ntt(b));
        }
        acc
    }
}

/// A k x k matrix of polynomials in NTT form, stored row major.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PolyMat(pub Vec<PolyVec>);

impl PolyMat {
    /// A_hat * v_hat.
    pub fn mul_vec(&self, v: &PolyVec) -> PolyVec {
        PolyVec(self.0.iter().map(|row| row.dot_ntt(v)).collect())
    }

    /// A_hat^T * v_hat.
    pub fn mul_vec_transposed(&self, v: &PolyVec) -> PolyVec {
        let k = self.0.len();
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let mut acc = Poly::zero();
            for j in 0..k {
                acc = acc.add(&self.0[j].0[i].mul_ntt(&v.0[j]));
            }
            out.push(acc);
        }
        PolyVec(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::schoolbook;

    fn poly(seed: u64) -> Poly {
        let mut s = seed | 1;
        let mut p = [0u16; N];
        for c in p.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *c = ((s >> 33) % 3329) as u16;
        }
        Poly(p)
    }

    #[test]
    fn add_then_sub_round_trips() {
        let a = poly(1);
        let b = poly(2);
        assert_eq!(a.add(&b).sub(&b), a);
        assert_eq!(a.sub(&a), Poly::zero());
    }

    #[test]
    fn vector_inner_product_matches_schoolbook() {
        let a = PolyVec(vec![poly(3), poly(4), poly(5)]);
        let b = PolyVec(vec![poly(6), poly(7), poly(8)]);
        assert_eq!(a.len(), 3);
        assert!(!a.is_empty());
        let got = a.ntt().dot_ntt(&b.ntt()).intt();
        let mut want = Poly::zero();
        for i in 0..3 {
            want = want.add(&Poly(schoolbook(&a.0[i].0, &b.0[i].0)));
        }
        assert_eq!(got, want);
        assert_eq!(a.ntt().intt(), a);
        assert_eq!(a.add(&PolyVec::zero(3)), a);
    }

    #[test]
    fn matrix_and_transpose() {
        let m = PolyMat(vec![
            PolyVec(vec![poly(10).ntt(), poly(11).ntt()]),
            PolyVec(vec![poly(12).ntt(), poly(13).ntt()]),
        ]);
        let mt = PolyMat(vec![
            PolyVec(vec![m.0[0].0[0], m.0[1].0[0]]),
            PolyVec(vec![m.0[0].0[1], m.0[1].0[1]]),
        ]);
        let v = PolyVec(vec![poly(14).ntt(), poly(15).ntt()]);
        assert_eq!(m.mul_vec_transposed(&v), mt.mul_vec(&v));
        assert_ne!(m.mul_vec(&v), mt.mul_vec(&v));
    }
}
