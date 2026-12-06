//! Variables and literals.
//!
//! A variable is a 0-based index. A literal packs a variable and a sign into
//! one `u32`: `2 * var` is the positive literal and `2 * var + 1` the negative
//! one, so negation is a single XOR and literals index arrays directly.

use std::fmt;
use std::ops::Not;

/// A propositional variable, numbered from 0.
pub type Var = u32;

/// A literal: a variable or its negation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Lit(pub u32);

impl Lit {
    /// The literal for `var`, negated when `negative` is true.
    pub fn new(var: Var, negative: bool) -> Lit {
        Lit(var * 2 + negative as u32)
    }

    /// The positive literal of `var`.
    pub fn pos(var: Var) -> Lit {
        Lit::new(var, false)
    }

    /// The negative literal of `var`.
    pub fn neg(var: Var) -> Lit {
        Lit::new(var, true)
    }

    pub fn var(self) -> Var {
        self.0 >> 1
    }

    pub fn is_neg(self) -> bool {
        self.0 & 1 == 1
    }

    /// Index for arrays sized `2 * num_vars`.
    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// From a DIMACS integer (1-based, negative means negated). Panics on 0.
    pub fn from_dimacs(x: i64) -> Lit {
        assert!(x != 0, "0 is not a literal");
        Lit::new((x.unsigned_abs() - 1) as Var, x < 0)
    }

    /// To a DIMACS integer.
    pub fn to_dimacs(self) -> i64 {
        let v = self.var() as i64 + 1;
        if self.is_neg() {
            -v
        } else {
            v
        }
    }
}

impl Not for Lit {
    type Output = Lit;
    fn not(self) -> Lit {
        Lit(self.0 ^ 1)
    }
}

impl fmt::Debug for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_dimacs())
    }
}

impl fmt::Display for Lit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_dimacs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_and_negation() {
        let a = Lit::pos(3);
        assert_eq!(a.var(), 3);
        assert!(!a.is_neg());
        assert_eq!(!a, Lit::neg(3));
        assert_eq!(!!a, a);
        assert_eq!(a.index(), 6);
        assert_eq!((!a).index(), 7);
    }

    #[test]
    fn dimacs_round_trip() {
        for x in [1i64, -1, 7, -42] {
            assert_eq!(Lit::from_dimacs(x).to_dimacs(), x);
        }
        assert_eq!(Lit::from_dimacs(-2), Lit::neg(1));
        assert_eq!(format!("{} {:?}", Lit::neg(0), Lit::pos(4)), "-1 5");
    }

    #[test]
    #[should_panic]
    fn zero_is_not_a_literal() {
        Lit::from_dimacs(0);
    }
}
