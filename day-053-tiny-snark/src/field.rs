//! BN254 base field Fp and scalar field Fr in Montgomery form.
//!
//! Elements are four 64-bit limbs holding a * R mod m with R = 2^256.
//! Multiplication is CIOS (coarsely integrated operand scanning) Montgomery
//! multiplication; both moduli are 254 bits, so no carry ever reaches a
//! fifth limb and one conditional subtraction is enough.

use crate::bigint::{self, U256};
use rand::Rng;
use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// The operations the tower, curve and polynomial code need from a field.
pub trait Field:
    Copy
    + Clone
    + PartialEq
    + Eq
    + fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(&self) -> bool;
    fn square(&self) -> Self;
    fn double(&self) -> Self;
    fn inverse(&self) -> Option<Self>;
    fn random<R: Rng + ?Sized>(rng: &mut R) -> Self;

    /// Square and multiply by a little-endian exponent.
    fn pow(&self, exp: &[u64]) -> Self {
        let mut res = Self::one();
        for limb in exp.iter().rev() {
            for i in (0..64).rev() {
                res = res.square();
                if (limb >> i) & 1 == 1 {
                    res *= *self;
                }
            }
        }
        res
    }
}

#[inline(always)]
fn mont_mul(a: &U256, b: &U256, m: &U256, inv: u64) -> U256 {
    let mut t = [0u64; 6];
    for i in 0..4 {
        let mut c: u64 = 0;
        for j in 0..4 {
            let s = t[j] as u128 + (a[j] as u128) * (b[i] as u128) + c as u128;
            t[j] = s as u64;
            c = (s >> 64) as u64;
        }
        let s = t[4] as u128 + c as u128;
        t[4] = s as u64;
        t[5] = (s >> 64) as u64;

        let k = t[0].wrapping_mul(inv);
        let s = t[0] as u128 + (k as u128) * (m[0] as u128);
        let mut c = (s >> 64) as u64;
        for j in 1..4 {
            let s = t[j] as u128 + (k as u128) * (m[j] as u128) + c as u128;
            t[j - 1] = s as u64;
            c = (s >> 64) as u64;
        }
        let s = t[4] as u128 + c as u128;
        t[3] = s as u64;
        t[4] = t[5] + (s >> 64) as u64;
    }
    let res = [t[0], t[1], t[2], t[3]];
    if t[4] != 0 || bigint::geq(&res, m) {
        bigint::sub(&res, m).0
    } else {
        res
    }
}

macro_rules! mont_field {
    ($name:ident, $doc:expr, $modulus:expr, $r:expr, $r2:expr, $inv:expr) => {
        #[doc = $doc]
        #[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
        pub struct $name(pub(crate) U256);

        impl $name {
            pub const MODULUS: U256 = $modulus;
            const R: U256 = $r;
            const R2: U256 = $r2;
            const INV: u64 = $inv;

            pub const ZERO: Self = $name([0; 4]);
            pub const ONE: Self = $name(Self::R);

            /// From a canonical integer; None if it is not below the modulus.
            pub fn from_canonical(v: U256) -> Option<Self> {
                if bigint::geq(&v, &Self::MODULUS) {
                    None
                } else {
                    Some($name(mont_mul(&v, &Self::R2, &Self::MODULUS, Self::INV)))
                }
            }

            /// From any 256-bit integer, reduced mod the modulus.
            pub fn from_u256_reduced(mut v: U256) -> Self {
                while bigint::geq(&v, &Self::MODULUS) {
                    v = bigint::sub(&v, &Self::MODULUS).0;
                }
                Self::from_canonical(v).unwrap()
            }

            pub fn from_u64(v: u64) -> Self {
                Self::from_canonical([v, 0, 0, 0]).unwrap()
            }

            pub fn from_i64(v: i64) -> Self {
                if v < 0 {
                    -Self::from_u64(v.unsigned_abs())
                } else {
                    Self::from_u64(v as u64)
                }
            }

            /// The canonical integer in [0, modulus).
            pub fn to_canonical(&self) -> U256 {
                mont_mul(&self.0, &[1, 0, 0, 0], &Self::MODULUS, Self::INV)
            }

            pub fn from_dec(s: &str) -> Option<Self> {
                Self::from_canonical(bigint::from_dec(s)?)
            }

            pub fn to_dec(&self) -> String {
                bigint::to_dec(&self.to_canonical())
            }

            pub fn to_le_bytes(&self) -> [u8; 32] {
                let mut out = [0u8; 32];
                let c = self.to_canonical();
                for i in 0..4 {
                    out[8 * i..8 * i + 8].copy_from_slice(&c[i].to_le_bytes());
                }
                out
            }

            /// The modulus as 32 little-endian bytes (snarkjs file headers).
            pub fn modulus_le_bytes() -> [u8; 32] {
                let mut out = [0u8; 32];
                for i in 0..4 {
                    out[8 * i..8 * i + 8].copy_from_slice(&Self::MODULUS[i].to_le_bytes());
                }
                out
            }

            pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
                if b.len() != 32 {
                    return None;
                }
                let mut v = [0u64; 4];
                for i in 0..4 {
                    let mut w = [0u8; 8];
                    w.copy_from_slice(&b[8 * i..8 * i + 8]);
                    v[i] = u64::from_le_bytes(w);
                }
                Self::from_canonical(v)
            }

            /// Legendre symbol based square root test, a^((m-1)/2).
            pub fn legendre(&self) -> i32 {
                if self.is_zero() {
                    return 0;
                }
                let (e, _) = bigint::div_small(&bigint::sub(&Self::MODULUS, &[1, 0, 0, 0]).0, 2);
                if Field::pow(self, &e) == Self::ONE {
                    1
                } else {
                    -1
                }
            }
        }

        impl Field for $name {
            #[inline]
            fn zero() -> Self {
                Self::ZERO
            }
            #[inline]
            fn one() -> Self {
                Self::ONE
            }
            #[inline]
            fn is_zero(&self) -> bool {
                bigint::is_zero(&self.0)
            }
            #[inline]
            fn square(&self) -> Self {
                $name(mont_mul(&self.0, &self.0, &Self::MODULUS, Self::INV))
            }
            #[inline]
            fn double(&self) -> Self {
                *self + *self
            }
            fn inverse(&self) -> Option<Self> {
                if self.is_zero() {
                    return None;
                }
                // Fermat: a^(m-2)
                let e = bigint::sub(&Self::MODULUS, &[2, 0, 0, 0]).0;
                Some(self.pow(&e))
            }
            fn random<R: Rng + ?Sized>(rng: &mut R) -> Self {
                loop {
                    let mut v = [rng.gen::<u64>(), rng.gen(), rng.gen(), rng.gen()];
                    v[3] &= (1u64 << 62) - 1; // 254-bit moduli
                    if let Some(x) = Self::from_canonical(v) {
                        return x;
                    }
                }
            }
        }

        impl Add for $name {
            type Output = Self;
            #[inline]
            fn add(self, o: Self) -> Self {
                // both < 2^254, so the sum never overflows 256 bits
                let (s, _) = bigint::add(&self.0, &o.0);
                if bigint::geq(&s, &Self::MODULUS) {
                    $name(bigint::sub(&s, &Self::MODULUS).0)
                } else {
                    $name(s)
                }
            }
        }

        impl Sub for $name {
            type Output = Self;
            #[inline]
            fn sub(self, o: Self) -> Self {
                let (d, borrow) = bigint::sub(&self.0, &o.0);
                if borrow {
                    $name(bigint::add(&d, &Self::MODULUS).0)
                } else {
                    $name(d)
                }
            }
        }

        impl Mul for $name {
            type Output = Self;
            #[inline]
            fn mul(self, o: Self) -> Self {
                $name(mont_mul(&self.0, &o.0, &Self::MODULUS, Self::INV))
            }
        }

        impl Neg for $name {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                if self.is_zero() {
                    self
                } else {
                    $name(bigint::sub(&Self::MODULUS, &self.0).0)
                }
            }
        }

        impl AddAssign for $name {
            #[inline]
            fn add_assign(&mut self, o: Self) {
                *self = *self + o;
            }
        }
        impl SubAssign for $name {
            #[inline]
            fn sub_assign(&mut self, o: Self) {
                *self = *self - o;
            }
        }
        impl MulAssign for $name {
            #[inline]
            fn mul_assign(&mut self, o: Self) {
                *self = *self * o;
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.to_dec())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.to_dec())
            }
        }
    };
}

mont_field!(
    Fp,
    "The BN254 base field, p = 21888242871839275222246405745257275088696311157297823662689037894645226208583.",
    [0x3c208c16d87cfd47, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029],
    [0xd35d438dc58f0d9d, 0x0a78eb28f5c70b3d, 0x666ea36f7879462c, 0x0e0a77c19a07df2f],
    [0xf32cfc5b538afa89, 0xb5e71911d44501fb, 0x47ab1eff0a417ff6, 0x06d89f71cab8351f],
    0x87d20782e4866389
);

mont_field!(
    Fr,
    "The BN254 scalar field, r = 21888242871839275222246405745257275088548364400416034343698204186575808495617.",
    [0x43e1f593f0000001, 0x2833e84879b97091, 0xb85045b68181585d, 0x30644e72e131a029],
    [0xac96341c4ffffffb, 0x36fc76959f60cd29, 0x666ea36f7879462e, 0x0e0a77c19a07df2f],
    [0x1bb8e645ae216da7, 0x53fe3ab1e35c59e3, 0x8c49833d53bb8085, 0x0216d0b17f4e44a5],
    0xc2e1f593efffffff
);

impl Fr {
    pub const MODULUS_DEC: &'static str =
        "21888242871839275222246405745257275088548364400416034343698204186575808495617";
    /// r - 1 = 2^28 * t with t odd.
    pub const TWO_ADICITY: u32 = 28;
    /// A generator of the whole multiplicative group Fr*.
    pub const GENERATOR: u64 = 5;

    /// A primitive 2^k-th root of unity, k <= 28.
    pub fn root_of_unity(k: u32) -> Option<Fr> {
        if k > Self::TWO_ADICITY {
            return None;
        }
        let mut e = bigint::sub(&Self::MODULUS, &[1, 0, 0, 0]).0;
        for _ in 0..k {
            e = bigint::div_small(&e, 2).0;
        }
        Some(Fr::from_u64(Self::GENERATOR).pow(&e))
    }
}

/// Invert many elements with one inversion (Montgomery's trick). Zeros stay zero.
pub fn batch_inverse<F: Field>(v: &mut [F]) {
    let mut prefix = Vec::with_capacity(v.len());
    let mut acc = F::one();
    for x in v.iter() {
        prefix.push(acc);
        if !x.is_zero() {
            acc *= *x;
        }
    }
    let mut inv = acc.inverse().expect("product of non-zero elements");
    for i in (0..v.len()).rev() {
        if v[i].is_zero() {
            continue;
        }
        let x = v[i];
        v[i] = inv * prefix[i];
        inv *= x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn check_field_axioms<F: Field>(rng: &mut StdRng) {
        for _ in 0..200 {
            let a = F::random(rng);
            let b = F::random(rng);
            let c = F::random(rng);
            assert_eq!(a + b, b + a);
            assert_eq!(a * b, b * a);
            assert_eq!((a + b) + c, a + (b + c));
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a - a, F::zero());
            assert_eq!(a + (-a), F::zero());
            assert_eq!(a.square(), a * a);
            assert_eq!(a.double(), a + a);
            if !a.is_zero() {
                assert_eq!(a * a.inverse().unwrap(), F::one());
            }
        }
        assert!(F::zero().inverse().is_none());
        assert_eq!(-F::zero(), F::zero());
    }

    #[test]
    fn fp_and_fr_axioms() {
        let mut rng = StdRng::seed_from_u64(1);
        check_field_axioms::<Fp>(&mut rng);
        check_field_axioms::<Fr>(&mut rng);
    }

    #[test]
    fn canonical_round_trips() {
        let p_minus_1 = Fp::from_dec(
            "21888242871839275222246405745257275088696311157297823662689037894645226208582",
        )
        .unwrap();
        assert_eq!(p_minus_1 + Fp::ONE, Fp::ZERO);
        assert_eq!(-Fp::ONE, p_minus_1);
        assert!(Fp::from_dec(
            "21888242871839275222246405745257275088696311157297823662689037894645226208583"
        )
        .is_none());
        assert_eq!(Fr::from_u64(12345).to_dec(), "12345");
        assert_eq!(crate::bigint::from_dec(Fr::MODULUS_DEC).unwrap(), Fr::MODULUS);
        assert_eq!(format!("{}", Fr::from_u64(7)), "7");
        assert_eq!(format!("{:?}", Fp::from_u64(7)), "Fp(7)");
        assert_eq!(Fr::from_i64(-1), -Fr::ONE);
        assert_eq!(Fr::from_i64(5), Fr::from_u64(5));
        let x = Fr::from_u64(0xdeadbeef) * Fr::from_u64(0x12345678);
        assert_eq!(Fr::from_le_bytes(&x.to_le_bytes()), Some(x));
        assert!(Fr::from_le_bytes(&[0u8; 31]).is_none());
        assert!(Fr::from_le_bytes(&[0xff; 32]).is_none());
        assert_eq!(Fp::from_u256_reduced(Fp::MODULUS), Fp::ZERO);
        assert_eq!(
            Fp::from_u256_reduced([u64::MAX; 4]).to_dec(),
            // 2^256 - 1 mod p, checked with Python
            "6350874878119819312338956282401532409788428879151445726012394534686998597020"
        );
    }

    #[test]
    fn small_arithmetic_matches_integers() {
        let a = Fp::from_u64(123456789);
        let b = Fp::from_u64(987654321);
        assert_eq!((a * b).to_dec(), (123456789u128 * 987654321u128).to_string());
        assert_eq!((b - a).to_dec(), "864197532");
        assert_eq!(Fp::from_u64(3).pow(&[5]), Fp::from_u64(243));
    }

    #[test]
    fn roots_of_unity_and_legendre() {
        let w = Fr::root_of_unity(28).unwrap();
        let mut x = w;
        for _ in 0..27 {
            x = x.square();
        }
        assert_eq!(x, -Fr::ONE); // primitive: w^(2^27) = -1
        assert_eq!(x.square(), Fr::ONE);
        assert!(Fr::root_of_unity(29).is_none());
        assert_eq!(Fr::root_of_unity(0).unwrap(), Fr::ONE);
        // 5 is a non-residue (it generates the group); 4 is a residue
        assert_eq!(Fr::from_u64(5).legendre(), -1);
        assert_eq!(Fr::from_u64(4).legendre(), 1);
        assert_eq!(Fr::ZERO.legendre(), 0);
        // -1 is a non-residue mod p since p = 3 mod 4
        assert_eq!((-Fp::ONE).legendre(), -1);
    }

    #[test]
    fn batch_inverse_works() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut v: Vec<Fr> = (0..20).map(|_| Fr::random(&mut rng)).collect();
        v[3] = Fr::ZERO;
        let orig = v.clone();
        batch_inverse(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            if a.is_zero() {
                assert!(b.is_zero());
            } else {
                assert_eq!(*a * *b, Fr::ONE);
            }
        }
    }
}
