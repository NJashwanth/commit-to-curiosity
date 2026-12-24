//! FLAC's fixed polynomial predictors (orders 0 to 4) and libFLAC's way of
//! guessing the best one from sums of absolute residuals.

/// Guess the best fixed order the way libFLAC does: sum |residual| of every
/// order over samples 4.., pick the smallest (lower order wins ties), and
/// estimate bits per residual sample from each sum. Returns (order, bits).
pub fn guess_order(s: &[i64]) -> (u32, [f32; 5]) {
    let n = s.len();
    let mut t = [0u64; 5];
    for i in 4..n {
        let e0 = s[i];
        let e1 = e0 - s[i - 1];
        let e2 = e1 - (s[i - 1] - s[i - 2]);
        let e3 = e2 - (s[i - 1] - 2 * s[i - 2] + s[i - 3]);
        let e4 = e3 - (s[i - 1] - 3 * s[i - 2] + 3 * s[i - 3] - s[i - 4]);
        t[0] += e0.unsigned_abs();
        t[1] += e1.unsigned_abs();
        t[2] += e2.unsigned_abs();
        t[3] += e3.unsigned_abs();
        t[4] += e4.unsigned_abs();
    }
    let order = if t[0] <= t[1].min(t[2]).min(t[3]).min(t[4]) {
        0
    } else if t[1] <= t[2].min(t[3]).min(t[4]) {
        1
    } else if t[2] <= t[3].min(t[4]) {
        2
    } else if t[3] <= t[4] {
        3
    } else {
        4
    };
    let len = (n.saturating_sub(4)) as f64;
    let ln2 = std::f64::consts::LN_2;
    let mut bits = [0f32; 5];
    for (b, &e) in bits.iter_mut().zip(&t) {
        *b = if e > 0 { ((ln2 * e as f64 / len).ln() / ln2) as f32 } else { 0.0 };
    }
    (order, bits)
}

/// Residual of a fixed predictor for samples order.. of `s`.
pub fn residual(s: &[i64], order: usize) -> Vec<i64> {
    let n = s.len();
    let mut r = Vec::with_capacity(n.saturating_sub(order));
    for i in order..n {
        r.push(match order {
            0 => s[i],
            1 => s[i] - s[i - 1],
            2 => s[i] - 2 * s[i - 1] + s[i - 2],
            3 => s[i] - 3 * s[i - 1] + 3 * s[i - 2] - s[i - 3],
            _ => s[i] - 4 * s[i - 1] + 6 * s[i - 2] - 4 * s[i - 3] + s[i - 4],
        });
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::restore_fixed;

    #[test]
    fn polynomials_vanish() {
        let cubic: Vec<i64> = (0..64).map(|i: i64| i * i * i - 5 * i * i + 3).collect();
        assert_eq!(guess_order(&cubic).0, 4);
        assert!(residual(&cubic, 4).iter().all(|&e| e == 0));
        let line: Vec<i64> = (0..64).map(|i| 3 * i - 7).collect();
        let (o, bits) = guess_order(&line);
        assert_eq!(o, 2);
        assert_eq!(bits[2], 0.0);
        let zero = vec![0i64; 32];
        assert_eq!(guess_order(&zero).0, 0);
        for order in 0..=4 {
            let x: Vec<i64> = (0..50).map(|i| (i * 37 % 11) - 5).collect();
            let mut y = x[..order].to_vec();
            y.extend(residual(&x, order));
            restore_fixed(&mut y, order);
            assert_eq!(x, y);
        }
    }
}
