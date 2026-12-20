//! Insertion orders: input order, random, Hilbert curve, and BRIO
//! (biased randomized insertion order: random rounds of doubling size, each
//! sorted along a Hilbert curve, as in Amenta, Choi and Rote).

use crate::predicates::P;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Input,
    Random,
    Hilbert,
    Brio,
}

impl Order {
    pub fn parse(s: &str) -> Option<Order> {
        match s {
            "input" => Some(Order::Input),
            "random" => Some(Order::Random),
            "hilbert" => Some(Order::Hilbert),
            "brio" => Some(Order::Brio),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Order::Input => "input",
            Order::Random => "random",
            Order::Hilbert => "hilbert",
            Order::Brio => "brio",
        }
    }
}

/// Position of (x, y) along a Hilbert curve filling a 2^order square.
pub fn hilbert_d(order: u32, mut x: u32, mut y: u32) -> u64 {
    let n: u32 = 1 << order;
    let mut d: u64 = 0;
    let mut s = n >> 1;
    while s > 0 {
        let rx = ((x & s) > 0) as u32;
        let ry = ((y & s) > 0) as u32;
        d += s as u64 * s as u64 * ((3 * rx) ^ ry) as u64;
        if ry == 0 {
            if rx == 1 {
                x = n - 1 - x;
                y = n - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

/// Hilbert keys for every point on a 2^16 grid over the bounding box.
pub fn hilbert_keys(pts: &[P]) -> Vec<u64> {
    let (mut x0, mut y0, mut x1, mut y1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for p in pts {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let w = (x1 - x0).max(y1 - y0);
    let scale = if w > 0.0 { 65535.0 / w } else { 0.0 };
    pts.iter()
        .map(|p| {
            let gx = ((p[0] - x0) * scale) as u32;
            let gy = ((p[1] - y0) * scale) as u32;
            hilbert_d(16, gx.min(65535), gy.min(65535))
        })
        .collect()
}

fn sort_by_key(idx: &mut [u32], keys: &[u64]) {
    idx.sort_unstable_by_key(|&i| (keys[i as usize], i));
}

/// The order in which to insert the points.
pub fn insertion_order(pts: &[P], order: Order, seed: u64) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..pts.len() as u32).collect();
    let mut rng = Rng::new(seed);
    match order {
        Order::Input => {}
        Order::Random => rng.shuffle(&mut idx),
        Order::Hilbert => sort_by_key(&mut idx, &hilbert_keys(pts)),
        Order::Brio => {
            let keys = hilbert_keys(pts);
            rng.shuffle(&mut idx);
            // rounds: [0, n/2^k), ..., [n/4, n/2), [n/2, n), first round at least 64
            let mut end = idx.len();
            while end > 0 {
                let start = if end <= 64 { 0 } else { end / 2 };
                sort_by_key(&mut idx[start..end], &keys);
                end = start;
            }
        }
    }
    idx
}
