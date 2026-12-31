//! The BN254 groups.
//!
//! - G1: y^2 = x^3 + 3 over Fp, generator (1, 2), prime order r (cofactor 1)
//! - G2: y^2 = x^3 + 3/xi over Fp2, the D-type sextic twist, order-r subgroup
//!
//! Points are kept in Jacobian coordinates (X, Y, Z) for x = X/Z^2,
//! y = Y/Z^3, with Z = 0 for the point at infinity. Formulas are the a = 0
//! ones from the Explicit-Formulas Database (dbl-2009-l, add-2007-bl,
//! madd-2007-bl). MSM uses Pippenger's bucket method.

use crate::bigint::{self, U256};
use crate::field::{batch_inverse, Field, Fp, Fr};
use crate::tower::{gammas, Fp2};
use rand::Rng;
use std::marker::PhantomData;
use std::sync::OnceLock;

pub trait CurveParams: 'static + Copy + Clone + std::fmt::Debug + PartialEq + Eq {
    type F: Field;
    fn b() -> Self::F;
    fn generator() -> Affine<Self>;
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct G1Params;
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct G2Params;

impl CurveParams for G1Params {
    type F = Fp;
    fn b() -> Fp {
        Fp::from_u64(3)
    }
    fn generator() -> Affine<Self> {
        Affine::new_unchecked(Fp::from_u64(1), Fp::from_u64(2))
    }
}

impl CurveParams for G2Params {
    type F = Fp2;
    fn b() -> Fp2 {
        static B: OnceLock<Fp2> = OnceLock::new();
        *B.get_or_init(|| Fp2::new(Fp::from_u64(3), Fp::ZERO) * Fp2::xi().inverse().unwrap())
    }
    fn generator() -> Affine<Self> {
        let f = |s: &str| Fp::from_dec(s).unwrap();
        Affine::new_unchecked(
            Fp2::new(
                f("10857046999023057135944570762232829481370756359578518086990519993285655852781"),
                f("11559732032986387107991004021392285783925812861821192530917403151452391805634"),
            ),
            Fp2::new(
                f("8495653923123431417604973247489272438418190587263600148770280649306958101930"),
                f("4082367875863433681332203403145435568316851327593401208105741076214120093531"),
            ),
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Affine<C: CurveParams> {
    pub x: C::F,
    pub y: C::F,
    pub infinity: bool,
}

#[derive(Copy, Clone, Debug)]
pub struct Projective<C: CurveParams> {
    pub x: C::F,
    pub y: C::F,
    pub z: C::F,
    _c: PhantomData<C>,
}

pub type G1Affine = Affine<G1Params>;
pub type G2Affine = Affine<G2Params>;
pub type G1 = Projective<G1Params>;
pub type G2 = Projective<G2Params>;

impl<C: CurveParams> Affine<C> {
    pub fn new_unchecked(x: C::F, y: C::F) -> Self {
        Affine { x, y, infinity: false }
    }

    /// Checks the curve equation (not subgroup membership).
    pub fn new(x: C::F, y: C::F) -> Option<Self> {
        let p = Self::new_unchecked(x, y);
        if p.is_on_curve() {
            Some(p)
        } else {
            None
        }
    }

    pub fn identity() -> Self {
        Affine { x: C::F::zero(), y: C::F::zero(), infinity: true }
    }

    pub fn generator() -> Self {
        C::generator()
    }

    pub fn is_on_curve(&self) -> bool {
        self.infinity || self.y.square() == self.x.square() * self.x + C::b()
    }

    /// [r]P = O. Every G1 point passes (cofactor 1); G2 needs the check.
    pub fn is_in_subgroup(&self) -> bool {
        self.to_projective().mul_bigint(&Fr::MODULUS).is_identity()
    }

    pub fn to_projective(&self) -> Projective<C> {
        if self.infinity {
            Projective::identity()
        } else {
            Projective { x: self.x, y: self.y, z: C::F::one(), _c: PhantomData }
        }
    }

    pub fn neg(&self) -> Self {
        if self.infinity {
            *self
        } else {
            Affine { x: self.x, y: -self.y, infinity: false }
        }
    }
}

impl<C: CurveParams> PartialEq for Projective<C> {
    fn eq(&self, o: &Self) -> bool {
        if self.is_identity() || o.is_identity() {
            return self.is_identity() && o.is_identity();
        }
        // X1 Z2^2 = X2 Z1^2 and Y1 Z2^3 = Y2 Z1^3
        let z1z1 = self.z.square();
        let z2z2 = o.z.square();
        self.x * z2z2 == o.x * z1z1 && self.y * z2z2 * o.z == o.y * z1z1 * self.z
    }
}
impl<C: CurveParams> Eq for Projective<C> {}

impl<C: CurveParams> Projective<C> {
    pub fn identity() -> Self {
        Projective { x: C::F::zero(), y: C::F::one(), z: C::F::zero(), _c: PhantomData }
    }

    pub fn generator() -> Self {
        C::generator().to_projective()
    }

    pub fn is_identity(&self) -> bool {
        self.z.is_zero()
    }

    pub fn to_affine(&self) -> Affine<C> {
        match self.z.inverse() {
            None => Affine::identity(),
            Some(zi) => {
                let zi2 = zi.square();
                Affine::new_unchecked(self.x * zi2, self.y * zi2 * zi)
            }
        }
    }

    pub fn neg(&self) -> Self {
        Projective { x: self.x, y: -self.y, z: self.z, _c: PhantomData }
    }

    pub fn double(&self) -> Self {
        if self.is_identity() {
            return *self;
        }
        // dbl-2009-l
        let a = self.x.square();
        let b = self.y.square();
        let c = b.square();
        let d = ((self.x + b).square() - a - c).double();
        let e = a.double() + a;
        let f = e.square();
        let x3 = f - d.double();
        let y3 = e * (d - x3) - c.double().double().double();
        let z3 = (self.y * self.z).double();
        Projective { x: x3, y: y3, z: z3, _c: PhantomData }
    }

    pub fn add(&self, o: &Self) -> Self {
        if self.is_identity() {
            return *o;
        }
        if o.is_identity() {
            return *self;
        }
        // add-2007-bl
        let z1z1 = self.z.square();
        let z2z2 = o.z.square();
        let u1 = self.x * z2z2;
        let u2 = o.x * z1z1;
        let s1 = self.y * o.z * z2z2;
        let s2 = o.y * self.z * z1z1;
        let h = u2 - u1;
        let r = s2 - s1;
        if h.is_zero() {
            return if r.is_zero() { self.double() } else { Self::identity() };
        }
        let i = h.double().square();
        let j = h * i;
        let rr = r.double();
        let v = u1 * i;
        let x3 = rr.square() - j - v.double();
        let y3 = rr * (v - x3) - (s1 * j).double();
        let z3 = ((self.z + o.z).square() - z1z1 - z2z2) * h;
        Projective { x: x3, y: y3, z: z3, _c: PhantomData }
    }

    /// Mixed addition with an affine point (Z2 = 1).
    pub fn add_affine(&self, o: &Affine<C>) -> Self {
        if o.infinity {
            return *self;
        }
        if self.is_identity() {
            return o.to_projective();
        }
        // madd-2007-bl
        let z1z1 = self.z.square();
        let u2 = o.x * z1z1;
        let s2 = o.y * self.z * z1z1;
        let h = u2 - self.x;
        let r = s2 - self.y;
        if h.is_zero() {
            return if r.is_zero() { self.double() } else { Self::identity() };
        }
        let hh = h.square();
        let i = hh.double().double();
        let j = h * i;
        let rr = r.double();
        let v = self.x * i;
        let x3 = rr.square() - j - v.double();
        let y3 = rr * (v - x3) - (self.y * j).double();
        let z3 = (self.z + h).square() - z1z1 - hh;
        Projective { x: x3, y: y3, z: z3, _c: PhantomData }
    }

    pub fn sub(&self, o: &Self) -> Self {
        self.add(&o.neg())
    }

    /// Double and add over the bits of a 256-bit integer.
    pub fn mul_bigint(&self, k: &U256) -> Self {
        let mut acc = Self::identity();
        for i in (0..bigint::bits(k)).rev() {
            acc = acc.double();
            if bigint::bit(k, i) {
                acc = acc.add(self);
            }
        }
        acc
    }

    pub fn mul(&self, k: &Fr) -> Self {
        self.mul_bigint(&k.to_canonical())
    }

    pub fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self::generator().mul(&Fr::random(rng))
    }
}

/// Convert many points to affine with a single field inversion.
pub fn batch_normalize<C: CurveParams>(points: &[Projective<C>]) -> Vec<Affine<C>> {
    let mut zs: Vec<C::F> = points.iter().map(|p| p.z).collect();
    batch_inverse(&mut zs);
    points
        .iter()
        .zip(zs)
        .map(|(p, zi)| {
            if p.is_identity() {
                Affine::identity()
            } else {
                let zi2 = zi.square();
                Affine::new_unchecked(p.x * zi2, p.y * zi2 * zi)
            }
        })
        .collect()
}

/// sum k_i P_i the slow way, one scalar multiplication at a time.
pub fn msm_naive<C: CurveParams>(bases: &[Affine<C>], scalars: &[Fr]) -> Projective<C> {
    assert_eq!(bases.len(), scalars.len());
    bases
        .iter()
        .zip(scalars)
        .fold(Projective::identity(), |acc, (b, s)| acc.add(&b.to_projective().mul(s)))
}

/// Window size that roughly minimizes the operation count for n points.
pub fn pippenger_window(n: usize) -> usize {
    if n < 32 {
        3
    } else {
        ((n as f64).ln().ceil() as usize).clamp(4, 16)
    }
}

/// Pippenger's bucket method: split each 254-bit scalar into c-bit windows;
/// for every window, drop each point into the bucket of its digit, then sum
/// the buckets as sum_j j * B_j with a running sum (2^c additions), and
/// combine windows with c doublings each.
pub fn msm<C: CurveParams>(bases: &[Affine<C>], scalars: &[Fr]) -> Projective<C> {
    assert_eq!(bases.len(), scalars.len());
    if bases.is_empty() {
        return Projective::identity();
    }
    let c = pippenger_window(bases.len());
    let ks: Vec<U256> = scalars.iter().map(|s| s.to_canonical()).collect();
    let nwin = 254usize.div_ceil(c);
    let mut window_sums = Vec::with_capacity(nwin);
    for w in 0..nwin {
        let mut buckets = vec![Projective::<C>::identity(); (1 << c) - 1];
        for (b, k) in bases.iter().zip(&ks) {
            let d = bigint::window(k, w * c, c);
            if d != 0 {
                buckets[d - 1] = buckets[d - 1].add_affine(b);
            }
        }
        let mut running = Projective::identity();
        let mut sum = Projective::identity();
        for b in buckets.iter().rev() {
            running = running.add(b);
            sum = sum.add(&running);
        }
        window_sums.push(sum);
    }
    let mut acc = Projective::identity();
    for s in window_sums.iter().rev() {
        for _ in 0..c {
            acc = acc.double();
        }
        acc = acc.add(s);
    }
    acc
}

/// Precomputed table for many multiplications of one fixed base (setup):
/// table[i][j] = j * 2^(w i) * G, so k*G is one mixed addition per window.
pub struct FixedBase<C: CurveParams> {
    w: usize,
    table: Vec<Vec<Affine<C>>>,
}

impl<C: CurveParams> FixedBase<C> {
    pub fn new(base: &Projective<C>, w: usize) -> Self {
        let nwin = 254usize.div_ceil(w);
        let mut all = Vec::with_capacity(nwin << w);
        let mut b = *base;
        for _ in 0..nwin {
            let mut acc = Projective::identity();
            for _ in 0..(1usize << w) {
                all.push(acc);
                acc = acc.add(&b);
            }
            b = acc; // 2^w * b
        }
        let flat = batch_normalize(&all);
        let table = flat.chunks(1 << w).map(|c| c.to_vec()).collect();
        FixedBase { w, table }
    }

    pub fn mul(&self, k: &Fr) -> Projective<C> {
        let k = k.to_canonical();
        let mut acc = Projective::identity();
        for (i, row) in self.table.iter().enumerate() {
            let d = bigint::window(&k, i * self.w, self.w);
            if d != 0 {
                acc = acc.add_affine(&row[d]);
            }
        }
        acc
    }

    pub fn mul_many(&self, ks: &[Fr]) -> Vec<Affine<C>> {
        let proj: Vec<_> = ks.iter().map(|k| self.mul(k)).collect();
        batch_normalize(&proj)
    }
}

/// The untwist-Frobenius-twist endomorphism on G2:
/// pi(x, y) = (conj(x) * xi^((p-1)/3), conj(y) * xi^((p-1)/2)).
pub fn g2_frobenius(p: &G2Affine) -> G2Affine {
    if p.infinity {
        return *p;
    }
    let g = gammas();
    G2Affine::new_unchecked(p.x.conjugate() * g[2], p.y.conjugate() * g[3])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn group_laws<C: CurveParams>(rng: &mut StdRng) {
        let g = Projective::<C>::generator();
        assert!(C::generator().is_on_curve());
        let a = Fr::random(rng);
        let b = Fr::random(rng);
        let pa = g.mul(&a);
        let pb = g.mul(&b);
        assert_eq!(pa.add(&pb), g.mul(&(a + b)));
        assert_eq!(pa.add(&pb), pb.add(&pa));
        assert_eq!(pa.double(), pa.add(&pa));
        assert_eq!(pa.add_affine(&pa.to_affine()), pa.double());
        assert_eq!(pa.add_affine(&pb.to_affine()), pa.add(&pb));
        assert_eq!(pa.mul(&b), g.mul(&(a * b)));
        assert!(pa.sub(&pa).is_identity());
        assert!(pa.add_affine(&pa.neg().to_affine()).is_identity());
        assert!(pa.to_affine().is_on_curve());
        assert_eq!(pa.to_affine().to_projective(), pa);
        // order r
        assert!(g.mul_bigint(&Fr::MODULUS).is_identity());
        assert!(C::generator().is_in_subgroup());
        // identities
        let o = Projective::<C>::identity();
        assert_eq!(o.add(&pa), pa);
        assert_eq!(pa.add(&o), pa);
        assert!(o.double().is_identity());
        assert_eq!(o.add_affine(&pa.to_affine()), pa);
        assert_eq!(pa.add_affine(&Affine::identity()), pa);
        assert!(o.to_affine().infinity);
        assert!(Affine::<C>::identity().to_projective().is_identity());
        assert_eq!(Affine::<C>::identity().neg(), Affine::identity());
        assert_ne!(o, pa);
        assert_eq!(o, o);
        assert!(g.mul(&Fr::ZERO).is_identity());
    }

    #[test]
    fn g1_and_g2_group_laws() {
        let mut rng = StdRng::seed_from_u64(7);
        group_laws::<G1Params>(&mut rng);
        group_laws::<G2Params>(&mut rng);
    }

    #[test]
    fn curve_checks() {
        assert!(G1Affine::new(Fp::from_u64(1), Fp::from_u64(2)).is_some());
        assert!(G1Affine::new(Fp::from_u64(1), Fp::from_u64(3)).is_none());
        let g = G2Affine::generator();
        let bad = G2Affine::new(g.x, g.y + Fp2::one());
        assert!(bad.is_none());
        // A point on the twist curve but outside the order-r subgroup:
        // find x with x^3 + b' a square in Fp2 by brute force over small x.
        let mut found = false;
        for i in 1..50u64 {
            let x = Fp2::new(Fp::from_u64(i), Fp::ONE);
            let rhs = x.square() * x + G2Params::b();
            if let Some(y) = fp2_sqrt(&rhs) {
                let p = G2Affine::new(x, y).unwrap();
                assert!(!p.is_in_subgroup());
                found = true;
                break;
            }
        }
        assert!(found);
    }

    // Square root in Fp2 for the test above (p = 3 mod 4, algorithm 9 of
    // Adj and Rodriguez-Henriquez 2012).
    fn fp2_sqrt(a: &Fp2) -> Option<Fp2> {
        let p = Fp::MODULUS;
        let (e, _) = bigint::div_small(&bigint::sub(&p, &[3, 0, 0, 0]).0, 4);
        let a1 = a.pow(&e);
        let alpha = a1.square() * *a;
        let x0 = a1 * *a;
        if alpha == -Fp2::one() {
            return Some(Fp2::new(-x0.c1, x0.c0));
        }
        let (e2, _) = bigint::div_small(&bigint::sub(&p, &[1, 0, 0, 0]).0, 2);
        let b = (alpha + Fp2::one()).pow(&e2);
        let x = b * x0;
        if x.square() == *a {
            Some(x)
        } else {
            None
        }
    }

    #[test]
    fn msm_matches_naive() {
        let mut rng = StdRng::seed_from_u64(8);
        for n in [0usize, 1, 5, 40, 300] {
            let bases: Vec<G1Affine> = (0..n).map(|_| G1::random(&mut rng).to_affine()).collect();
            let mut scalars: Vec<Fr> = (0..n).map(|_| Fr::random(&mut rng)).collect();
            if n > 3 {
                scalars[0] = Fr::ZERO;
                scalars[1] = -Fr::ONE;
                scalars[2] = Fr::ONE;
            }
            assert_eq!(msm(&bases, &scalars), msm_naive(&bases, &scalars));
        }
        let bases: Vec<G2Affine> = (0..20).map(|_| G2::random(&mut rng).to_affine()).collect();
        let scalars: Vec<Fr> = (0..20).map(|_| Fr::random(&mut rng)).collect();
        assert_eq!(msm(&bases, &scalars), msm_naive(&bases, &scalars));
        assert_eq!(pippenger_window(10), 3);
        assert_eq!(pippenger_window(1 << 20), 14);
    }

    #[test]
    fn fixed_base_matches_double_and_add() {
        let mut rng = StdRng::seed_from_u64(9);
        let g = G1::generator();
        let t = FixedBase::new(&g, 6);
        let ks: Vec<Fr> = (0..10).map(|_| Fr::random(&mut rng)).collect();
        let out = t.mul_many(&ks);
        for (k, p) in ks.iter().zip(out) {
            assert_eq!(p.to_projective(), g.mul(k));
        }
        assert!(t.mul(&Fr::ZERO).is_identity());
        assert_eq!(t.mul(&(-Fr::ONE)), g.neg());
        let t2 = FixedBase::new(&G2::generator(), 4);
        let k = Fr::random(&mut rng);
        assert_eq!(t2.mul(&k), G2::generator().mul(&k));
    }

    #[test]
    fn g2_frobenius_acts_as_p() {
        // On the order-r subgroup of the twist, pi acts as multiplication by p mod r.
        let mut rng = StdRng::seed_from_u64(10);
        let q = G2::random(&mut rng).to_affine();
        let pi = g2_frobenius(&q);
        assert!(pi.is_on_curve());
        let p_mod_r = Fr::from_u256_reduced(Fp::MODULUS);
        assert_eq!(pi.to_projective(), q.to_projective().mul(&p_mod_r));
        assert_eq!(g2_frobenius(&G2Affine::identity()), G2Affine::identity());
    }
}
