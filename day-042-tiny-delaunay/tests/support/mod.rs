//! An independent exact oracle: a small signed big integer, and exact
//! determinants of doubles computed by scaling every coordinate to a common
//! power of two.
#![allow(dead_code)]

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Big {
    pub neg: bool,
    pub mag: Vec<u32>, // little endian, no trailing zeros
}

fn trim(v: &mut Vec<u32>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

fn cmp_mag(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let s = *a.get(i).unwrap_or(&0) as u64 + *b.get(i).unwrap_or(&0) as u64 + carry;
        out.push(s as u32);
        carry = s >> 32;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    trim(&mut out);
    out
}

fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    // requires a >= b
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for i in 0..a.len() {
        let mut d = a[i] as i64 - *b.get(i).unwrap_or(&0) as i64 - borrow;
        if d < 0 {
            d += 1 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.push(d as u32);
    }
    trim(&mut out);
    out
}

impl Big {
    pub fn zero() -> Big {
        Big {
            neg: false,
            mag: vec![],
        }
    }
    pub fn from_u64_shl(m: u64, shift: u32, neg: bool) -> Big {
        let mut mag = vec![0u32; (shift / 32) as usize];
        let s = shift % 32;
        let wide = (m as u128) << s;
        mag.push(wide as u32);
        mag.push((wide >> 32) as u32);
        mag.push((wide >> 64) as u32);
        trim(&mut mag);
        let neg = neg && !mag.is_empty();
        Big { neg, mag }
    }
    pub fn add(&self, o: &Big) -> Big {
        if self.neg == o.neg {
            let mag = add_mag(&self.mag, &o.mag);
            let neg = self.neg && !mag.is_empty();
            return Big { neg, mag };
        }
        match cmp_mag(&self.mag, &o.mag) {
            std::cmp::Ordering::Equal => Big::zero(),
            std::cmp::Ordering::Greater => Big {
                neg: self.neg,
                mag: sub_mag(&self.mag, &o.mag),
            },
            std::cmp::Ordering::Less => Big {
                neg: o.neg,
                mag: sub_mag(&o.mag, &self.mag),
            },
        }
    }
    pub fn negate(&self) -> Big {
        Big {
            neg: !self.neg && !self.mag.is_empty(),
            mag: self.mag.clone(),
        }
    }
    pub fn sub(&self, o: &Big) -> Big {
        self.add(&o.negate())
    }
    pub fn mul(&self, o: &Big) -> Big {
        if self.mag.is_empty() || o.mag.is_empty() {
            return Big::zero();
        }
        let mut out = vec![0u64; self.mag.len() + o.mag.len() + 1];
        for (i, &x) in self.mag.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &y) in o.mag.iter().enumerate() {
                let t = out[i + j] + x as u64 * y as u64 + carry;
                out[i + j] = t & 0xffff_ffff;
                carry = t >> 32;
            }
            let mut k = i + o.mag.len();
            while carry > 0 {
                let t = out[k] + carry;
                out[k] = t & 0xffff_ffff;
                carry = t >> 32;
                k += 1;
            }
        }
        let mut mag: Vec<u32> = out.into_iter().map(|x| x as u32).collect();
        trim(&mut mag);
        Big {
            neg: self.neg != o.neg,
            mag,
        }
    }
    pub fn signum(&self) -> i32 {
        if self.mag.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }
}

/// Mantissa and exponent with x = m * 2^e exactly.
fn decompose(x: f64) -> (u64, i32, bool) {
    if x == 0.0 {
        return (0, 0, false);
    }
    let bits = x.to_bits();
    let neg = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    if exp == 0 {
        (frac, -1074, neg)
    } else {
        (frac | (1 << 52), exp - 1075, neg)
    }
}

/// Converts doubles to big integers sharing one power-of-two scale.
pub fn to_bigs(xs: &[f64]) -> Vec<Big> {
    let emin = xs
        .iter()
        .filter(|&&x| x != 0.0)
        .map(|&x| decompose(x).1)
        .min()
        .unwrap_or(0);
    xs.iter()
        .map(|&x| {
            let (m, e, neg) = decompose(x);
            if m == 0 {
                Big::zero()
            } else {
                Big::from_u64_shl(m, (e - emin) as u32, neg)
            }
        })
        .collect()
}

pub fn exact_orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i32 {
    let v = to_bigs(&[a[0], a[1], b[0], b[1], c[0], c[1]]);
    let acx = v[0].sub(&v[4]);
    let acy = v[1].sub(&v[5]);
    let bcx = v[2].sub(&v[4]);
    let bcy = v[3].sub(&v[5]);
    acx.mul(&bcy).sub(&acy.mul(&bcx)).signum()
}

pub fn exact_incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> i32 {
    let v = to_bigs(&[a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]);
    let adx = v[0].sub(&v[6]);
    let ady = v[1].sub(&v[7]);
    let bdx = v[2].sub(&v[6]);
    let bdy = v[3].sub(&v[7]);
    let cdx = v[4].sub(&v[6]);
    let cdy = v[5].sub(&v[7]);
    let alift = adx.mul(&adx).add(&ady.mul(&ady));
    let blift = bdx.mul(&bdx).add(&bdy.mul(&bdy));
    let clift = cdx.mul(&cdx).add(&cdy.mul(&cdy));
    let bc = bdx.mul(&cdy).sub(&cdx.mul(&bdy));
    let ca = cdx.mul(&ady).sub(&adx.mul(&cdy));
    let ab = adx.mul(&bdy).sub(&bdx.mul(&ady));
    alift
        .mul(&bc)
        .add(&blift.mul(&ca))
        .add(&clift.mul(&ab))
        .signum()
}

/// A small deterministic generator for tests.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

pub fn sgn(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}
