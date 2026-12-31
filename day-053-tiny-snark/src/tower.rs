//! The extension tower used by the BN254 pairing:
//!
//! - Fp2  = Fp[u] / (u^2 + 1)
//! - Fp6  = Fp2[v] / (v^3 - xi), xi = 9 + u
//! - Fp12 = Fp6[w] / (w^2 - v)
//!
//! So w^6 = xi, and an Fp12 element is sum c_k w^k with c_k in Fp2. That
//! view makes the Frobenius map easy: (c w^k)^p = conj(c) * xi^(k(p-1)/6) w^k.

use crate::bigint;
use crate::field::{Field, Fp};
use rand::Rng;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::OnceLock;

macro_rules! impl_ops {
    ($t:ident) => {
        impl AddAssign for $t {
            fn add_assign(&mut self, o: Self) {
                *self = *self + o;
            }
        }
        impl SubAssign for $t {
            fn sub_assign(&mut self, o: Self) {
                *self = *self - o;
            }
        }
        impl MulAssign for $t {
            fn mul_assign(&mut self, o: Self) {
                *self = *self * o;
            }
        }
    };
}

// ---------------------------------------------------------------- Fp2

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Fp2 {
    pub c0: Fp,
    pub c1: Fp,
}

impl Fp2 {
    pub const fn new(c0: Fp, c1: Fp) -> Self {
        Fp2 { c0, c1 }
    }

    pub fn conjugate(&self) -> Self {
        Fp2::new(self.c0, -self.c1)
    }

    pub fn mul_by_fp(&self, s: Fp) -> Self {
        Fp2::new(self.c0 * s, self.c1 * s)
    }

    /// xi = 9 + u, the non-residue that builds Fp6 and the sextic twist.
    pub fn xi() -> Self {
        Fp2::new(Fp::from_u64(9), Fp::ONE)
    }

    /// Multiply by xi: (a + bu)(9 + u) = (9a - b) + (a + 9b)u.
    pub fn mul_by_xi(&self) -> Self {
        let nine_a = self.c0.double().double().double() + self.c0;
        let nine_b = self.c1.double().double().double() + self.c1;
        Fp2::new(nine_a - self.c1, self.c0 + nine_b)
    }

    pub fn frobenius(&self) -> Self {
        self.conjugate()
    }

    /// Square root for p = 3 mod 4 (algorithm 9 of Adj and
    /// Rodriguez-Henriquez, "Square root computation over even extension
    /// fields", 2012). None if the element is not a square.
    pub fn sqrt(&self) -> Option<Fp2> {
        let p = Fp::MODULUS;
        let (e, _) = bigint::div_small(&bigint::sub(&p, &[3, 0, 0, 0]).0, 4);
        let a1 = self.pow(&e);
        let alpha = a1.square() * *self;
        let x0 = a1 * *self;
        if alpha == -Fp2::one() {
            return Some(Fp2::new(-x0.c1, x0.c0));
        }
        let (e2, _) = bigint::div_small(&bigint::sub(&p, &[1, 0, 0, 0]).0, 2);
        let x = (alpha + Fp2::one()).pow(&e2) * x0;
        if x.square() == *self {
            Some(x)
        } else {
            None
        }
    }
}

impl Field for Fp2 {
    fn zero() -> Self {
        Fp2::new(Fp::ZERO, Fp::ZERO)
    }
    fn one() -> Self {
        Fp2::new(Fp::ONE, Fp::ZERO)
    }
    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }
    fn square(&self) -> Self {
        // (a + bu)^2 = (a+b)(a-b) + 2ab u
        let ab = self.c0 * self.c1;
        Fp2::new((self.c0 + self.c1) * (self.c0 - self.c1), ab.double())
    }
    fn double(&self) -> Self {
        Fp2::new(self.c0.double(), self.c1.double())
    }
    fn inverse(&self) -> Option<Self> {
        // 1/(a + bu) = (a - bu) / (a^2 + b^2)
        let n = (self.c0.square() + self.c1.square()).inverse()?;
        Some(Fp2::new(self.c0 * n, -(self.c1 * n)))
    }
    fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Fp2::new(Fp::random(rng), Fp::random(rng))
    }
}

impl Add for Fp2 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Fp2::new(self.c0 + o.c0, self.c1 + o.c1)
    }
}
impl Sub for Fp2 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Fp2::new(self.c0 - o.c0, self.c1 - o.c1)
    }
}
impl Mul for Fp2 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        // Karatsuba, u^2 = -1
        let v0 = self.c0 * o.c0;
        let v1 = self.c1 * o.c1;
        Fp2::new(v0 - v1, (self.c0 + self.c1) * (o.c0 + o.c1) - v0 - v1)
    }
}
impl Neg for Fp2 {
    type Output = Self;
    fn neg(self) -> Self {
        Fp2::new(-self.c0, -self.c1)
    }
}
impl_ops!(Fp2);

// ---------------------------------------------------------------- Fp6

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Fp6 {
    pub c0: Fp2,
    pub c1: Fp2,
    pub c2: Fp2,
}

impl Fp6 {
    pub const fn new(c0: Fp2, c1: Fp2, c2: Fp2) -> Self {
        Fp6 { c0, c1, c2 }
    }

    /// Multiply by v: (c0 + c1 v + c2 v^2) v = xi c2 + c0 v + c1 v^2.
    pub fn mul_by_v(&self) -> Self {
        Fp6::new(self.c2.mul_by_xi(), self.c0, self.c1)
    }

    pub fn mul_by_fp2(&self, s: Fp2) -> Self {
        Fp6::new(self.c0 * s, self.c1 * s, self.c2 * s)
    }

    /// v^i = w^(2i), so coefficient i picks up gamma_(2i).
    pub fn frobenius(&self) -> Self {
        let g = gammas();
        Fp6::new(
            self.c0.conjugate(),
            self.c1.conjugate() * g[2],
            self.c2.conjugate() * g[4],
        )
    }
}

impl Field for Fp6 {
    fn zero() -> Self {
        Fp6::new(Fp2::zero(), Fp2::zero(), Fp2::zero())
    }
    fn one() -> Self {
        Fp6::new(Fp2::one(), Fp2::zero(), Fp2::zero())
    }
    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero() && self.c2.is_zero()
    }
    fn square(&self) -> Self {
        *self * *self
    }
    fn double(&self) -> Self {
        Fp6::new(self.c0.double(), self.c1.double(), self.c2.double())
    }
    fn inverse(&self) -> Option<Self> {
        let (a0, a1, a2) = (self.c0, self.c1, self.c2);
        let t0 = a0.square() - (a1 * a2).mul_by_xi();
        let t1 = a2.square().mul_by_xi() - a0 * a1;
        let t2 = a1.square() - a0 * a2;
        let d = a0 * t0 + (a2 * t1 + a1 * t2).mul_by_xi();
        let di = d.inverse()?;
        Some(Fp6::new(t0 * di, t1 * di, t2 * di))
    }
    fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Fp6::new(Fp2::random(rng), Fp2::random(rng), Fp2::random(rng))
    }
}

impl Add for Fp6 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Fp6::new(self.c0 + o.c0, self.c1 + o.c1, self.c2 + o.c2)
    }
}
impl Sub for Fp6 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Fp6::new(self.c0 - o.c0, self.c1 - o.c1, self.c2 - o.c2)
    }
}
impl Mul for Fp6 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        // Karatsuba over the three coefficients, v^3 = xi
        let (a0, a1, a2) = (self.c0, self.c1, self.c2);
        let (b0, b1, b2) = (o.c0, o.c1, o.c2);
        let v0 = a0 * b0;
        let v1 = a1 * b1;
        let v2 = a2 * b2;
        let c0 = ((a1 + a2) * (b1 + b2) - v1 - v2).mul_by_xi() + v0;
        let c1 = (a0 + a1) * (b0 + b1) - v0 - v1 + v2.mul_by_xi();
        let c2 = (a0 + a2) * (b0 + b2) - v0 - v2 + v1;
        Fp6::new(c0, c1, c2)
    }
}
impl Neg for Fp6 {
    type Output = Self;
    fn neg(self) -> Self {
        Fp6::new(-self.c0, -self.c1, -self.c2)
    }
}
impl_ops!(Fp6);

// ---------------------------------------------------------------- Fp12

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Fp12 {
    pub c0: Fp6,
    pub c1: Fp6,
}

impl Fp12 {
    pub const fn new(c0: Fp6, c1: Fp6) -> Self {
        Fp12 { c0, c1 }
    }

    /// Conjugation is the p^6 Frobenius; on the cyclotomic subgroup it is
    /// the inverse.
    pub fn conjugate(&self) -> Self {
        Fp12::new(self.c0, -self.c1)
    }

    /// The p-power Frobenius map.
    pub fn frobenius(&self) -> Self {
        let g = gammas();
        let a = &self.c0; // w^0, w^2, w^4
        let b = &self.c1; // w^1, w^3, w^5
        Fp12::new(
            Fp6::new(a.c0.conjugate(), a.c1.conjugate() * g[2], a.c2.conjugate() * g[4]),
            Fp6::new(b.c0.conjugate() * g[1], b.c1.conjugate() * g[3], b.c2.conjugate() * g[5]),
        )
    }

    pub fn frobenius_n(&self, n: usize) -> Self {
        let mut r = *self;
        for _ in 0..n {
            r = r.frobenius();
        }
        r
    }

    /// Raise to a u64 power (used with the BN parameter x).
    pub fn pow_u64(&self, e: u64) -> Self {
        self.pow(&[e])
    }
}

impl Field for Fp12 {
    fn zero() -> Self {
        Fp12::new(Fp6::zero(), Fp6::zero())
    }
    fn one() -> Self {
        Fp12::new(Fp6::one(), Fp6::zero())
    }
    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }
    fn square(&self) -> Self {
        // (a + bw)^2 = a^2 + v b^2 + 2ab w, done with two Fp6 mults
        let ab = self.c0 * self.c1;
        let c0 = (self.c0 + self.c1) * (self.c0 + self.c1.mul_by_v()) - ab - ab.mul_by_v();
        Fp12::new(c0, ab.double())
    }
    fn double(&self) -> Self {
        Fp12::new(self.c0.double(), self.c1.double())
    }
    fn inverse(&self) -> Option<Self> {
        // 1/(a + bw) = (a - bw) / (a^2 - v b^2)
        let d = (self.c0.square() - self.c1.square().mul_by_v()).inverse()?;
        Some(Fp12::new(self.c0 * d, -(self.c1 * d)))
    }
    fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Fp12::new(Fp6::random(rng), Fp6::random(rng))
    }
}

impl Add for Fp12 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Fp12::new(self.c0 + o.c0, self.c1 + o.c1)
    }
}
impl Sub for Fp12 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Fp12::new(self.c0 - o.c0, self.c1 - o.c1)
    }
}
impl Mul for Fp12 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let v0 = self.c0 * o.c0;
        let v1 = self.c1 * o.c1;
        let c1 = (self.c0 + self.c1) * (o.c0 + o.c1) - v0 - v1;
        Fp12::new(v0 + v1.mul_by_v(), c1)
    }
}
impl Neg for Fp12 {
    type Output = Self;
    fn neg(self) -> Self {
        Fp12::new(-self.c0, -self.c1)
    }
}
impl_ops!(Fp12);

/// gamma_k = xi^(k (p-1)/6) for k = 0..5, computed once.
pub fn gammas() -> &'static [Fp2; 6] {
    static G: OnceLock<[Fp2; 6]> = OnceLock::new();
    G.get_or_init(|| {
        let pm1 = bigint::sub(&Fp::MODULUS, &[1, 0, 0, 0]).0;
        let (e, rem) = bigint::div_small(&pm1, 6);
        assert_eq!(rem, 0, "p = 1 mod 6");
        let g1 = Fp2::xi().pow(&e);
        let mut g = [Fp2::one(); 6];
        for k in 1..6 {
            g[k] = g[k - 1] * g1;
        }
        g
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn axioms<F: Field>(rng: &mut StdRng, n: usize) {
        for _ in 0..n {
            let a = F::random(rng);
            let b = F::random(rng);
            let c = F::random(rng);
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a.square(), a * a);
            assert_eq!(a.double(), a + a);
            assert_eq!(a - b + b, a);
            assert_eq!(a + (-a), F::zero());
            assert_eq!(a * a.inverse().unwrap(), F::one());
            let mut d = a;
            d += b;
            d -= b;
            d *= F::one();
            assert_eq!(d, a);
        }
        assert!(F::zero().inverse().is_none());
        assert!(F::zero().is_zero() && !F::one().is_zero());
    }

    #[test]
    fn tower_field_axioms() {
        let mut rng = StdRng::seed_from_u64(3);
        axioms::<Fp2>(&mut rng, 100);
        axioms::<Fp6>(&mut rng, 50);
        axioms::<Fp12>(&mut rng, 30);
    }

    #[test]
    fn defining_relations() {
        // u^2 = -1
        let u = Fp2::new(Fp::ZERO, Fp::ONE);
        assert_eq!(u.square(), -Fp2::one());
        // v^3 = xi
        let v = Fp6::new(Fp2::zero(), Fp2::one(), Fp2::zero());
        assert_eq!(v * v * v, Fp6::new(Fp2::xi(), Fp2::zero(), Fp2::zero()));
        // w^2 = v, w^6 = xi
        let w = Fp12::new(Fp6::zero(), Fp6::one());
        assert_eq!(w.square(), Fp12::new(v, Fp6::zero()));
        let xi12 = Fp12::new(Fp6::new(Fp2::xi(), Fp2::zero(), Fp2::zero()), Fp6::zero());
        assert_eq!(w.pow(&[6]), xi12);
        let mut rng = StdRng::seed_from_u64(4);
        let a = Fp2::random(&mut rng);
        assert_eq!(a.mul_by_xi(), a * Fp2::xi());
        assert_eq!(a.mul_by_fp(Fp::from_u64(3)), a + a + a);
        let b = Fp6::random(&mut rng);
        assert_eq!(b.mul_by_v(), b * v);
        assert_eq!(b.mul_by_fp2(a), b * Fp6::new(a, Fp2::zero(), Fp2::zero()));
    }

    #[test]
    fn xi_is_a_square_and_cube_non_residue() {
        // Needed for v^3 - xi and w^6 - xi to be irreducible.
        let p = Fp::MODULUS.to_vec();
        let p2m1 = bigint::sub_small_vec(&bigint::mul_vec(&p, &p), 1);
        let (e2, r2) = bigint::div_vec(&p2m1, &[2]);
        let (e3, r3) = bigint::div_vec(&p2m1, &[3]);
        assert_eq!((r2, r3), (vec![0], vec![0]));
        assert_ne!(Fp2::xi().pow(&e2), Fp2::one());
        assert_ne!(Fp2::xi().pow(&e3), Fp2::one());
    }

    #[test]
    fn fp2_square_roots() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut non_squares = 0;
        for _ in 0..20 {
            let a = Fp2::random(&mut rng);
            let s = a.square();
            let r = s.sqrt().unwrap();
            assert!(r == a || r == -a);
            if a.sqrt().is_none() {
                non_squares += 1;
            }
        }
        assert!(non_squares > 0);
        assert_eq!(Fp2::zero().sqrt(), Some(Fp2::zero()));
        // u itself: alpha = -1 branch
        let u = Fp2::new(Fp::ZERO, Fp::ONE);
        assert_eq!(u.sqrt().unwrap().square(), u);
        assert_eq!((-Fp2::one()).sqrt().unwrap().square(), -Fp2::one());
    }

    #[test]
    fn frobenius_is_the_p_power() {
        let mut rng = StdRng::seed_from_u64(5);
        let p = Fp::MODULUS;
        let a = Fp2::random(&mut rng);
        assert_eq!(a.frobenius(), a.pow(&p));
        let b = Fp6::random(&mut rng);
        assert_eq!(b.frobenius(), b.pow(&p));
        let c = Fp12::random(&mut rng);
        assert_eq!(c.frobenius(), c.pow(&p));
        assert_eq!(c.frobenius_n(12), c);
        assert_eq!(c.frobenius_n(6), c.conjugate());
        assert_eq!(c.pow_u64(5), c * c * c * c * c);
    }
}
