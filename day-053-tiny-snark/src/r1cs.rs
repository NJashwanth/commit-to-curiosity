//! Rank-1 constraint systems and a small circuit builder.
//!
//! A constraint is <A, z> * <B, z> = <C, z> for the full assignment
//! z = (1, public..., private...), the same wire order snarkjs uses
//! (constant one, then public signals, then the rest).
//!
//! The builder records witness values as it goes (like bellman's
//! ConstraintSystem), so building a circuit with concrete inputs yields both
//! the R1CS and a satisfying assignment.

use crate::bigint;
use crate::field::{Field, Fr};
use std::ops::{Add, Mul, Neg, Sub};

/// Sparse linear combination over wire indices.
pub type Lc = Vec<(usize, Fr)>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constraint {
    pub a: Lc,
    pub b: Lc,
    pub c: Lc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct R1cs {
    pub num_public: usize,
    pub num_private: usize,
    pub constraints: Vec<Constraint>,
}

pub fn eval_lc(lc: &Lc, z: &[Fr]) -> Fr {
    lc.iter().fold(Fr::ZERO, |acc, (i, c)| acc + *c * z[*i])
}

impl R1cs {
    /// 1 + public + private
    pub fn num_vars(&self) -> usize {
        1 + self.num_public + self.num_private
    }

    /// Ok, or the index of the first violated constraint.
    pub fn is_satisfied(&self, z: &[Fr]) -> Result<(), usize> {
        if z.len() != self.num_vars() || z[0] != Fr::ONE {
            return Err(usize::MAX);
        }
        for (k, c) in self.constraints.iter().enumerate() {
            if eval_lc(&c.a, z) * eval_lc(&c.b, z) != eval_lc(&c.c, z) {
                return Err(k);
            }
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Variable {
    One,
    Public(usize),
    Private(usize),
}

/// Linear combination of builder variables.
#[derive(Clone, Debug, Default)]
pub struct LinearCombination(pub Vec<(Variable, Fr)>);

impl LinearCombination {
    pub fn zero() -> Self {
        LinearCombination(vec![])
    }
    pub fn constant(c: Fr) -> Self {
        LinearCombination(vec![(Variable::One, c)])
    }
    pub fn scale(&self, k: Fr) -> Self {
        LinearCombination(self.0.iter().map(|(v, c)| (*v, *c * k)).collect())
    }
}

impl From<Variable> for LinearCombination {
    fn from(v: Variable) -> Self {
        LinearCombination(vec![(v, Fr::ONE)])
    }
}

impl Add for LinearCombination {
    type Output = Self;
    fn add(mut self, o: Self) -> Self {
        self.0.extend(o.0);
        self
    }
}
impl Sub for LinearCombination {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self + (-o)
    }
}
impl Neg for LinearCombination {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale(-Fr::ONE)
    }
}
impl Mul<Fr> for LinearCombination {
    type Output = Self;
    fn mul(self, k: Fr) -> Self {
        self.scale(k)
    }
}

#[derive(Default)]
pub struct Builder {
    pub public: Vec<Fr>,
    pub private: Vec<Fr>,
    constraints: Vec<(LinearCombination, LinearCombination, LinearCombination)>,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc_public(&mut self, value: Fr) -> Variable {
        self.public.push(value);
        Variable::Public(self.public.len() - 1)
    }

    pub fn alloc_private(&mut self, value: Fr) -> Variable {
        self.private.push(value);
        Variable::Private(self.private.len() - 1)
    }

    pub fn var_value(&self, v: Variable) -> Fr {
        match v {
            Variable::One => Fr::ONE,
            Variable::Public(i) => self.public[i],
            Variable::Private(i) => self.private[i],
        }
    }

    pub fn value(&self, lc: &LinearCombination) -> Fr {
        lc.0.iter().fold(Fr::ZERO, |acc, (v, c)| acc + *c * self.var_value(*v))
    }

    /// Add the constraint a * b = c.
    pub fn enforce(&mut self, a: LinearCombination, b: LinearCombination, c: LinearCombination) {
        self.constraints.push((a, b, c));
    }

    pub fn num_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Map variables to wire indices, merge duplicate terms, and return the
    /// R1CS with the full assignment z.
    pub fn finish(self) -> (R1cs, Vec<Fr>) {
        let npub = self.public.len();
        let index = |v: Variable| match v {
            Variable::One => 0,
            Variable::Public(i) => 1 + i,
            Variable::Private(i) => 1 + npub + i,
        };
        let compile = |lc: &LinearCombination| -> Lc {
            let mut terms: Vec<(usize, Fr)> = lc.0.iter().map(|(v, c)| (index(*v), *c)).collect();
            terms.sort_by_key(|t| t.0);
            let mut out: Lc = Vec::new();
            for (i, c) in terms {
                match out.last_mut() {
                    Some(last) if last.0 == i => last.1 += c,
                    _ => out.push((i, c)),
                }
            }
            out.retain(|t| !t.1.is_zero());
            out
        };
        let constraints = self
            .constraints
            .iter()
            .map(|(a, b, c)| Constraint { a: compile(a), b: compile(b), c: compile(c) })
            .collect();
        let mut z = vec![Fr::ONE];
        z.extend(&self.public);
        z.extend(&self.private);
        (R1cs { num_public: npub, num_private: self.private.len(), constraints }, z)
    }
}

// ---------------------------------------------------------------- gadgets

fn one() -> LinearCombination {
    Variable::One.into()
}

/// b * (1 - b) = 0
pub fn enforce_boolean(cs: &mut Builder, b: Variable) {
    cs.enforce(b.into(), one() - b.into(), LinearCombination::zero());
}

/// A private boolean wire.
pub fn boolean(cs: &mut Builder, value: bool) -> Variable {
    let b = cs.alloc_private(if value { Fr::ONE } else { Fr::ZERO });
    enforce_boolean(cs, b);
    b
}

/// c = a + b, as (a + b) * 1 = c.
pub fn add(cs: &mut Builder, a: &LinearCombination, b: &LinearCombination) -> Variable {
    let sum = a.clone() + b.clone();
    let c = cs.alloc_private(cs.value(&sum));
    cs.enforce(sum, one(), c.into());
    c
}

/// c = a * b.
pub fn mul(cs: &mut Builder, a: &LinearCombination, b: &LinearCombination) -> Variable {
    let c = cs.alloc_private(cs.value(a) * cs.value(b));
    cs.enforce(a.clone(), b.clone(), c.into());
    c
}

/// Prove 0 <= x < 2^bits: decompose into boolean wires and enforce
/// (sum 2^i b_i) * 1 = x. Returns the bits, least significant first. If x
/// does not fit, the witness is still produced but does not satisfy.
pub fn range_check(cs: &mut Builder, x: &LinearCombination, bits: usize) -> Vec<Variable> {
    assert!(bits <= 253, "must stay below the field size");
    let v = cs.value(x).to_canonical();
    let mut wires = Vec::with_capacity(bits);
    let mut sum = LinearCombination::zero();
    let mut pow2 = Fr::ONE;
    for i in 0..bits {
        let b = boolean(cs, bigint::bit(&v, i));
        sum = sum + LinearCombination::from(b) * pow2;
        pow2 = pow2.double();
        wires.push(b);
    }
    cs.enforce(sum, one(), x.clone());
    wires
}

/// A chain of n multiplications x_{i+1} = x_i * x_i + i, used by the
/// benchmark to get an exact constraint count.
pub fn bench_circuit(n: usize, seed: Fr) -> (R1cs, Vec<Fr>) {
    let mut cs = Builder::new();
    let x0 = cs.alloc_private(seed);
    let mut x: LinearCombination = x0.into();
    for i in 0..n.saturating_sub(1) {
        let sq = mul(&mut cs, &x, &x);
        x = LinearCombination::from(sq) + LinearCombination::constant(Fr::from_u64(i as u64));
    }
    let out_value = cs.value(&x) * cs.value(&x);
    let out = cs.alloc_public(out_value);
    cs.enforce(x.clone(), x, out.into());
    cs.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_satisfaction() {
        let mut cs = Builder::new();
        let x = cs.alloc_private(Fr::from_u64(3));
        let y = cs.alloc_private(Fr::from_u64(4));
        let s = add(&mut cs, &x.into(), &y.into());
        let p = mul(&mut cs, &x.into(), &y.into());
        let out = cs.alloc_public(Fr::from_u64(84));
        // (s + p - 7) * s = out  ->  (7 + 12 - 7) * 7 = 84
        let lhs = LinearCombination::from(s) + p.into() - LinearCombination::constant(Fr::from_u64(7));
        cs.enforce(lhs, s.into(), out.into());
        assert_eq!(cs.num_constraints(), 3);
        assert_eq!(cs.var_value(Variable::One), Fr::ONE);
        let (r1cs, z) = cs.finish();
        assert_eq!(r1cs.num_public, 1);
        assert_eq!(r1cs.num_vars(), 6);
        assert_eq!(z[1], Fr::from_u64(84)); // public comes right after one
        assert_eq!(r1cs.is_satisfied(&z), Ok(()));
        let mut bad = z.clone();
        bad[1] = Fr::from_u64(85);
        assert_eq!(r1cs.is_satisfied(&bad), Err(2));
        assert_eq!(r1cs.is_satisfied(&z[..3]), Err(usize::MAX));
    }

    #[test]
    fn duplicate_terms_merge_and_cancel() {
        let mut cs = Builder::new();
        let x = cs.alloc_private(Fr::from_u64(5));
        let lc = LinearCombination::from(x) + x.into() - x.into() - x.into() + LinearCombination::constant(Fr::ONE);
        cs.enforce(lc, LinearCombination::from(x) * Fr::from_u64(2), LinearCombination::constant(Fr::from_u64(2)) * Fr::ONE);
        let (r1cs, _) = cs.finish();
        assert_eq!(r1cs.constraints[0].a, vec![(0, Fr::ONE)]);
        assert_eq!(r1cs.constraints[0].b, vec![(1, Fr::from_u64(2))]);
    }

    #[test]
    fn boolean_and_range_gadgets() {
        let mut cs = Builder::new();
        let t = boolean(&mut cs, true);
        let f = boolean(&mut cs, false);
        assert_eq!(cs.var_value(t), Fr::ONE);
        assert_eq!(cs.var_value(f), Fr::ZERO);
        let x = cs.alloc_private(Fr::from_u64(200));
        let bits = range_check(&mut cs, &x.into(), 8);
        assert_eq!(bits.len(), 8);
        let (r1cs, z) = cs.finish();
        assert!(r1cs.is_satisfied(&z).is_ok());
        // a non-boolean value breaks the boolean constraint
        let mut bad = z.clone();
        bad[1] = Fr::from_u64(2);
        assert_eq!(r1cs.is_satisfied(&bad), Err(0));

        // 300 does not fit in 8 bits
        let mut cs = Builder::new();
        let x = cs.alloc_private(Fr::from_u64(300));
        range_check(&mut cs, &x.into(), 8);
        let (r1cs, z) = cs.finish();
        assert_eq!(r1cs.is_satisfied(&z), Err(8));
    }

    #[test]
    fn bench_circuit_has_exact_size() {
        for n in [1usize, 2, 10, 100] {
            let (r1cs, z) = bench_circuit(n, Fr::from_u64(3));
            assert_eq!(r1cs.constraints.len(), n);
            assert_eq!(r1cs.num_public, 1);
            assert!(r1cs.is_satisfied(&z).is_ok());
        }
    }
}
