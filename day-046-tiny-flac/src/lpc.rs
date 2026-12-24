//! Linear prediction the way libFLAC 1.4 does it: f32 windowed signal, f64
//! autocorrelation, Levinson-Durbin with f32 coefficients, libFLAC's order
//! guess and its error-feedback coefficient quantizer.

/// Multiply the integer signal by a window, in f32 as libFLAC does.
pub fn window_data(s: &[i64], w: &[f32]) -> Vec<f32> {
    s.iter().zip(w).map(|(&x, &w)| x as f32 * w).collect()
}

/// libFLAC's partial windowing used by subdivide_tukey: the first `part`
/// samples take the window's opening taper and the next `part` its closing
/// taper, starting at `shift` in the signal.
pub fn window_data_partial(s: &[i64], w: &[f32], len: usize, part: usize, shift: usize, out_len: usize) -> Vec<f32> {
    let mut out = vec![0f32; out_len];
    if part + shift < len {
        let mut i = 0;
        while i < part {
            out[i] = s[shift + i] as f32 * w[i];
            i += 1;
        }
        i = i.min(len - part - shift);
        let mut j = len - part;
        while j < len && i < out_len {
            out[i] = s[shift + i] as f32 * w[j];
            i += 1;
            j += 1;
        }
    }
    out
}

/// Autocorrelation at lags 0..lag, accumulated in f64 sample by sample.
pub fn autocorrelation(x: &[f32], lag: usize) -> Vec<f64> {
    let n = x.len();
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut a = vec![0f64; lag];
    let full = if n >= lag { n - lag + 1 } else { 0 };
    for s in 0..full {
        let d = xd[s];
        for (ac, &v) in a.iter_mut().zip(&xd[s..s + lag]) {
            *ac += d * v;
        }
    }
    for s in full..n {
        let d = xd[s];
        for (ac, &v) in a.iter_mut().zip(&xd[s..]) {
            *ac += d * v;
        }
    }
    a
}

/// Levinson-Durbin. Returns the predictor coefficients of every order
/// (rounded to f32 as libFLAC stores them) and each order's error. May stop
/// early if the error reaches zero.
pub fn levinson(autoc: &[f64], max_order: usize) -> (Vec<Vec<f32>>, Vec<f64>) {
    let mut err = autoc[0];
    let mut lpc = vec![0f64; max_order];
    let mut coeffs = Vec::with_capacity(max_order);
    let mut errors = Vec::with_capacity(max_order);
    for i in 0..max_order {
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        let mut j = 0;
        while j < (i >> 1) {
            let tmp = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
            j += 1;
        }
        if i & 1 == 1 {
            lpc[j] += lpc[j] * r;
        }
        err *= 1.0 - r * r;
        coeffs.push((0..=i).map(|j| (-lpc[j]) as f32).collect());
        errors.push(err);
        if err == 0.0 {
            break;
        }
    }
    (coeffs, errors)
}

/// Expected bits per residual sample for a prediction error.
pub fn expected_bits(err: f64, samples: usize) -> f64 {
    let scale = 0.5 / samples as f64;
    if err > 0.0 {
        let b = 0.5 * (scale * err).ln() / std::f64::consts::LN_2;
        if b >= 0.0 { b } else { 0.0 }
    } else if err < 0.0 {
        1e32
    } else {
        0.0
    }
}

/// libFLAC's guess of the best order from the Levinson errors.
pub fn best_order(errors: &[f64], blocksize: usize, overhead_per_order: u32) -> usize {
    let scale = 0.5 / blocksize as f64;
    let mut best = 0;
    let mut best_bits = u32::MAX as f64;
    for (i, &e) in errors.iter().enumerate() {
        let order = i + 1;
        let b = if e > 0.0 {
            let b = 0.5 * (scale * e).ln() / std::f64::consts::LN_2;
            if b >= 0.0 { b } else { 0.0 }
        } else if e < 0.0 {
            1e32
        } else {
            0.0
        };
        let bits = b * (blocksize - order) as f64 + (order as u32 * overhead_per_order) as f64;
        if bits < best_bits {
            best = i;
            best_bits = bits;
        }
    }
    best + 1
}

/// Quantize coefficients to `precision` bits with error feedback. Returns
/// (coefficients, shift) or None if they cannot be represented.
pub fn quantize(lp: &[f32], precision: u32) -> Option<(Vec<i32>, u32)> {
    let precision = precision - 1;
    let qmax = (1i32 << precision) - 1;
    let qmin = -(1i32 << precision);
    let cmax = lp.iter().fold(0f64, |m, &c| m.max((c as f64).abs()));
    if cmax <= 0.0 {
        return None;
    }
    let (_, e) = frexp(cmax);
    let log2cmax = e - 1;
    let mut shift = precision as i32 - log2cmax - 1;
    if shift > 15 {
        shift = 15;
    } else if shift < -16 {
        return None;
    }
    let mut q = Vec::with_capacity(lp.len());
    let mut error = 0f64;
    for &c in lp {
        if shift >= 0 {
            error += (c * (1i32 << shift) as f32) as f64;
        } else {
            error += (c / (1i32 << -shift) as f32) as f64;
        }
        let v = (error.round() as i64).clamp(qmin as i64, qmax as i64) as i32;
        error -= v as f64;
        q.push(v);
    }
    Some((q, shift.max(0) as u32))
}

fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let (m, e) = frexp(x * (1u64 << 54) as f64);
        return (m, e - 54);
    }
    let e = exp - 1022;
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, e)
}

/// LPC residual; None if any residual falls outside 32 bits.
pub fn residual(s: &[i64], q: &[i32], shift: u32) -> Option<Vec<i64>> {
    let order = q.len();
    // Coefficients reversed so that the prediction is a dot product with
    // the `order` samples before i, oldest first.
    let qr: Vec<i64> = q.iter().rev().map(|&c| c as i64).collect();
    let mut r = Vec::with_capacity(s.len().saturating_sub(order));
    for i in order..s.len() {
        let acc: i64 = qr.iter().zip(&s[i - order..i]).map(|(c, v)| c * v).sum();
        let e = s[i] - (acc >> shift);
        if e < i32::MIN as i64 || e > i32::MAX as i64 {
            return None;
        }
        r.push(e);
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::restore_lpc;

    #[test]
    fn predicts_a_sine() {
        let s: Vec<i64> = (0..4096).map(|i| (10000.0 * (i as f64 * 0.05).sin()) as i64).collect();
        let w = crate::window::tukey(4096, 0.5);
        let a = autocorrelation(&window_data(&s, &w), 9);
        let (c, e) = levinson(&a, 8);
        assert!(e[1] < e[0] * 0.01);
        let o = best_order(&e, 4096, 5 + 16);
        assert!(o >= 2);
        let (q, sh) = quantize(&c[o - 1], 12).unwrap();
        let r = residual(&s, &q, sh).unwrap();
        let mut y = s[..o].to_vec();
        y.extend(&r);
        let qq: Vec<i64> = q.iter().map(|&v| v as i64).collect();
        restore_lpc(&mut y, &qq, sh);
        assert_eq!(y, s);
        assert!(r.iter().map(|v| v.abs()).max().unwrap() < 10);
        assert!(quantize(&[0.0, 0.0], 12).is_none());
        assert_eq!(frexp(8.0), (0.5, 4));
        assert_eq!(frexp(1e-310).1, -1029);
        assert!(expected_bits(0.0, 10) == 0.0 && expected_bits(-1.0, 10) > 1e30 && expected_bits(1e-9, 10) == 0.0);
        let e2 = levinson(&[1.0, 1.0, 1.0], 2);
        assert_eq!(e2.1.len(), 1);
        let p = window_data_partial(&s, &w, 4096, 1024, 0, 2048);
        assert_eq!(p.len(), 2048);
        assert!(window_data_partial(&s, &w, 4096, 3000, 2000, 10).iter().all(|&v| v == 0.0));
    }
}
