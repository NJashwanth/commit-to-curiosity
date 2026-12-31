//! Polynomials over Fr: radix-2 NTT on power-of-two domains, coset
//! evaluation, Lagrange bases and interpolation.
//!
//! Fr has 2-adicity 28 (r - 1 = 2^28 t), so domains go up to 2^28 points.

use crate::field::{batch_inverse, Field, Fr};

#[derive(Clone, Debug)]
pub struct Domain {
    pub size: usize,
    pub log_size: u32,
    pub omega: Fr,
    pub omega_inv: Fr,
    pub size_inv: Fr,
    /// Multiplicative coset shift (the group generator 5, not in any 2^k subgroup).
    pub coset: Fr,
    pub coset_inv: Fr,
}

impl Domain {
    /// The smallest power-of-two domain with at least `min_size` points.
    pub fn new(min_size: usize) -> Option<Domain> {
        let size = min_size.max(1).next_power_of_two();
        let log_size = size.trailing_zeros();
        let omega = Fr::root_of_unity(log_size)?;
        let coset = Fr::from_u64(Fr::GENERATOR);
        Some(Domain {
            size,
            log_size,
            omega,
            omega_inv: omega.inverse().unwrap(),
            size_inv: Fr::from_u64(size as u64).inverse().unwrap(),
            coset,
            coset_inv: coset.inverse().unwrap(),
        })
    }

    pub fn elements(&self) -> Vec<Fr> {
        powers(self.omega, self.size)
    }

    /// Coefficients -> evaluations at omega^i (in place, len = size).
    pub fn ntt(&self, a: &mut [Fr]) {
        assert_eq!(a.len(), self.size);
        ntt_core(a, self.omega);
    }

    /// Evaluations at omega^i -> coefficients.
    pub fn intt(&self, a: &mut [Fr]) {
        assert_eq!(a.len(), self.size);
        ntt_core(a, self.omega_inv);
        for x in a.iter_mut() {
            *x *= self.size_inv;
        }
    }

    /// Coefficients -> evaluations at g * omega^i.
    pub fn coset_ntt(&self, a: &mut [Fr]) {
        scale_by_powers(a, self.coset);
        self.ntt(a);
    }

    /// Evaluations at g * omega^i -> coefficients.
    pub fn coset_intt(&self, a: &mut [Fr]) {
        self.intt(a);
        scale_by_powers(a, self.coset_inv);
    }

    /// Z(x) = x^n - 1, zero exactly on the domain.
    pub fn vanishing_at(&self, x: Fr) -> Fr {
        x.pow(&[self.size as u64]) - Fr::ONE
    }

    /// All Lagrange basis polynomials at tau:
    /// L_i(tau) = (tau^n - 1) / n * omega^i / (tau - omega^i).
    pub fn lagrange_at(&self, tau: Fr) -> Vec<Fr> {
        let z = self.vanishing_at(tau);
        let elems = self.elements();
        if z.is_zero() {
            // tau is a domain point
            return elems.iter().map(|&w| if w == tau { Fr::ONE } else { Fr::ZERO }).collect();
        }
        let mut den: Vec<Fr> = elems.iter().map(|&w| tau - w).collect();
        batch_inverse(&mut den);
        let k = z * self.size_inv;
        elems.iter().zip(den).map(|(&w, d)| k * w * d).collect()
    }
}

fn powers(x: Fr, n: usize) -> Vec<Fr> {
    let mut out = Vec::with_capacity(n);
    let mut acc = Fr::ONE;
    for _ in 0..n {
        out.push(acc);
        acc *= x;
    }
    out
}

fn scale_by_powers(a: &mut [Fr], g: Fr) {
    let mut acc = Fr::ONE;
    for x in a.iter_mut() {
        *x *= acc;
        acc *= g;
    }
}

/// Iterative Cooley-Tukey: bit-reverse, then log n layers of butterflies.
fn ntt_core(a: &mut [Fr], omega: Fr) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let log_n = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log_n);
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let w_len = omega.pow(&[(n / len) as u64]);
        let half = len / 2;
        let tw = powers(w_len, half);
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[start + k];
                let v = a[start + k + half] * tw[k];
                a[start + k] = u + v;
                a[start + k + half] = u - v;
            }
        }
        len <<= 1;
    }
}

/// Horner evaluation of sum c_i x^i.
pub fn evaluate(coeffs: &[Fr], x: Fr) -> Fr {
    coeffs.iter().rev().fold(Fr::ZERO, |acc, &c| acc * x + c)
}

/// Product of two coefficient vectors via NTT.
pub fn mul(a: &[Fr], b: &[Fr]) -> Vec<Fr> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let n = a.len() + b.len() - 1;
    let d = Domain::new(n).unwrap();
    let mut fa = a.to_vec();
    fa.resize(d.size, Fr::ZERO);
    let mut fb = b.to_vec();
    fb.resize(d.size, Fr::ZERO);
    d.ntt(&mut fa);
    d.ntt(&mut fb);
    for (x, y) in fa.iter_mut().zip(fb) {
        *x *= y;
    }
    d.intt(&mut fa);
    fa.truncate(n);
    fa
}

/// The unique polynomial of degree < n through n points (O(n^2) Lagrange).
pub fn interpolate(xs: &[Fr], ys: &[Fr]) -> Vec<Fr> {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len();
    let mut out = vec![Fr::ZERO; n];
    for i in 0..n {
        // basis numerator prod_{j != i} (x - x_j), built up as coefficients
        let mut num = vec![Fr::ONE];
        let mut den = Fr::ONE;
        for j in 0..n {
            if i == j {
                continue;
            }
            let mut next = vec![Fr::ZERO; num.len() + 1];
            for (k, &c) in num.iter().enumerate() {
                next[k + 1] += c;
                next[k] -= c * xs[j];
            }
            num = next;
            den *= xs[i] - xs[j];
        }
        let s = ys[i] * den.inverse().expect("distinct x values");
        for (o, c) in out.iter_mut().zip(num) {
            *o += c * s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn rand_vec(rng: &mut StdRng, n: usize) -> Vec<Fr> {
        (0..n).map(|_| Fr::random(rng)).collect()
    }

    #[test]
    fn ntt_matches_naive_evaluation() {
        let mut rng = StdRng::seed_from_u64(20);
        for n in [1usize, 2, 8, 64] {
            let d = Domain::new(n).unwrap();
            let coeffs = rand_vec(&mut rng, n);
            let mut evals = coeffs.clone();
            d.ntt(&mut evals);
            for (i, w) in d.elements().iter().enumerate() {
                assert_eq!(evals[i], evaluate(&coeffs, *w));
            }
            d.intt(&mut evals);
            assert_eq!(evals, coeffs);
            let mut ce = coeffs.clone();
            d.coset_ntt(&mut ce);
            for (i, w) in d.elements().iter().enumerate() {
                assert_eq!(ce[i], evaluate(&coeffs, d.coset * *w));
            }
            d.coset_intt(&mut ce);
            assert_eq!(ce, coeffs);
        }
        assert_eq!(Domain::new(5).unwrap().size, 8);
        assert_eq!(Domain::new(0).unwrap().size, 1);
        assert!(Domain::new((1 << 28) + 1).is_none());
    }

    #[test]
    fn vanishing_and_lagrange() {
        let mut rng = StdRng::seed_from_u64(21);
        let d = Domain::new(16).unwrap();
        for w in d.elements() {
            assert!(d.vanishing_at(w).is_zero());
        }
        assert!(!d.vanishing_at(d.coset).is_zero());
        let tau = Fr::random(&mut rng);
        let l = d.lagrange_at(tau);
        // sum of all Lagrange polys is 1, and sum L_i(tau) y_i is the interpolant
        assert_eq!(l.iter().fold(Fr::ZERO, |a, &b| a + b), Fr::ONE);
        let ys = rand_vec(&mut rng, 16);
        let mut coeffs = ys.clone();
        d.intt(&mut coeffs);
        let direct = l.iter().zip(&ys).fold(Fr::ZERO, |a, (&x, &y)| a + x * y);
        assert_eq!(direct, evaluate(&coeffs, tau));
        // tau on the domain picks out one point
        let l3 = d.lagrange_at(d.elements()[3]);
        assert_eq!(l3[3], Fr::ONE);
        assert_eq!(l3.iter().filter(|x| x.is_zero()).count(), 15);
    }

    #[test]
    fn multiplication_and_interpolation() {
        let mut rng = StdRng::seed_from_u64(22);
        let a = rand_vec(&mut rng, 7);
        let b = rand_vec(&mut rng, 12);
        let c = mul(&a, &b);
        assert_eq!(c.len(), 18);
        let x = Fr::random(&mut rng);
        assert_eq!(evaluate(&c, x), evaluate(&a, x) * evaluate(&b, x));
        assert!(mul(&[], &b).is_empty());
        let xs = rand_vec(&mut rng, 6);
        let ys = rand_vec(&mut rng, 6);
        let p = interpolate(&xs, &ys);
        for (x, y) in xs.iter().zip(&ys) {
            assert_eq!(evaluate(&p, *x), *y);
        }
        assert_eq!(evaluate(&[], x), Fr::ZERO);
    }
}
