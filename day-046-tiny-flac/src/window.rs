//! Apodization windows, computed the way libFLAC computes them (in f32 from
//! f64 cosines), so that windowed signals match bit for bit.

use std::f64::consts::PI;

/// `0.5f - 0.5f * cosf(k * M_PI * n / d)` exactly as libFLAC writes it: the
/// argument is formed in double, then the cosine and the rest run in float.
/// (Computing the cosine in double instead changes enough windowed samples
/// to change the chosen coefficients in about 1 frame in 25.)
fn taper(k: f64, n: f64, d: f64) -> f32 {
    0.5f32 - 0.5f32 * ((k * PI * n / d) as f32).cos()
}

#[derive(Debug, Clone, PartialEq)]
pub enum Apodization {
    Rectangle,
    Hann,
    Welch,
    Tukey(f32),
    PartialTukey { n: u32, ov: f32, p: f32 },
    PunchoutTukey { n: u32, ov: f32, p: f32 },
    SubdivideTukey { parts: u32, p: f32 },
}

impl Apodization {
    /// Parse libFLAC's -A syntax for one function, e.g. "tukey(5e-1)".
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        let (name, args) = match s.find('(') {
            Some(i) => (&s[..i], s[i + 1..].trim_end_matches(')')),
            None => (s, ""),
        };
        let nums: Vec<f32> = args.split('/').filter(|x| !x.is_empty()).map(|x| x.parse().ok()).collect::<Option<_>>()?;
        let n0 = |d: f32| nums.first().copied().unwrap_or(d);
        let n1 = |d: f32| nums.get(1).copied().unwrap_or(d);
        let n2 = |d: f32| nums.get(2).copied().unwrap_or(d);
        Some(match name {
            "rectangle" => Apodization::Rectangle,
            "hann" => Apodization::Hann,
            "welch" => Apodization::Welch,
            "tukey" => Apodization::Tukey(n0(0.5)),
            "partial_tukey" => Apodization::PartialTukey { n: n0(2.0) as u32, ov: n1(0.1).min(0.99), p: n2(0.2) },
            "punchout_tukey" => Apodization::PunchoutTukey { n: n0(2.0) as u32, ov: n1(0.2).min(0.99), p: n2(0.2) },
            "subdivide_tukey" if n0(2.0) as u32 > 1 => Apodization::SubdivideTukey { parts: n0(2.0) as u32, p: n1(0.5).clamp(0.0, 1.0) },
            _ => return None,
        })
    }
}

pub fn rectangle(l: usize) -> Vec<f32> {
    vec![1.0; l]
}

pub fn hann(l: usize) -> Vec<f32> {
    let n = l as f64 - 1.0;
    (0..l).map(|i| taper(2.0, i as f64, n)).collect()
}

pub fn welch(l: usize) -> Vec<f32> {
    let n2 = (l as f64 - 1.0) / 2.0;
    (0..l).map(|i| { let k = (i as f64 - n2) / n2; (1.0 - k * k) as f32 }).collect()
}

/// libFLAC's tukey(p): a rectangle with Hann tapers of p/2 at each end.
pub fn tukey(l: usize, p: f32) -> Vec<f32> {
    if p <= 0.0 {
        return rectangle(l);
    }
    if p >= 1.0 {
        return hann(l);
    }
    let np = ((p / 2.0f32) * l as f32) as i64 - 1;
    let mut w = rectangle(l);
    if np > 0 {
        let np = np as usize;
        for n in 0..=np {
            w[n] = taper(1.0, n as f64, np as f64);
            w[l - np - 1 + n] = taper(1.0, (n + np) as f64, np as f64);
        }
    }
    w
}

/// libFLAC's partial Tukey window: zero outside [start, end) of the block.
pub fn partial_tukey(l: usize, p: f32, start: f32, end: f32) -> Vec<f32> {
    let p = p.clamp(0.05, 0.95);
    let start_n = (start * l as f32) as i64;
    let end_n = (end * l as f32) as i64;
    let nn = end_n - start_n;
    let np = (p / 2.0f32 * nn as f32) as i64;
    let l = l as i64;
    let mut w = vec![0f32; l as usize];
    let mut n = 0i64;
    while n < start_n && n < l {
        n += 1;
    }
    let mut i = 1i64;
    while n < start_n + np && n < l {
        w[n as usize] = taper(1.0, i as f64, np as f64);
        n += 1;
        i += 1;
    }
    while n < end_n - np && n < l {
        w[n as usize] = 1.0;
        n += 1;
    }
    let mut i = np;
    while n < end_n && n < l {
        w[n as usize] = taper(1.0, i as f64, np as f64);
        n += 1;
        i -= 1;
    }
    w
}

/// libFLAC's punchout Tukey window: one minus a partial window, tapered.
pub fn punchout_tukey(l: usize, p: f32, start: f32, end: f32) -> Vec<f32> {
    let p = p.clamp(0.05, 0.95);
    let start_n = (start * l as f32) as i64;
    let end_n = (end * l as f32) as i64;
    let ns = start_n;
    let ne = l as i64 - end_n;
    let nps = (p / 2.0f32 * ns as f32) as i64;
    let npe = (p / 2.0f32 * ne as f32) as i64;
    let l = l as i64;
    let mut w = vec![0f32; l as usize];
    let mut n = 0i64;
    let mut i = 1i64;
    while n < nps && n < l {
        w[n as usize] = taper(1.0, i as f64, nps as f64);
        n += 1;
        i += 1;
    }
    while n < start_n - nps && n < l {
        w[n as usize] = 1.0;
        n += 1;
    }
    let mut i = nps;
    while n < start_n && n < l {
        w[n as usize] = taper(1.0, i as f64, nps as f64);
        n += 1;
        i -= 1;
    }
    while n < end_n && n < l {
        w[n as usize] = 0.0;
        n += 1;
    }
    let mut i = 1i64;
    while n < end_n + npe && n < l {
        w[n as usize] = taper(1.0, i as f64, npe as f64);
        n += 1;
        i += 1;
    }
    while n < l - npe && n < l {
        w[n as usize] = 1.0;
        n += 1;
    }
    let mut i = npe;
    while n < l {
        w[n as usize] = taper(1.0, i as f64, npe as f64);
        n += 1;
        i -= 1;
    }
    w
}

/// The windows one apodization stands for, the way libFLAC expands it:
/// partial_tukey(n) and punchout_tukey(n) become n windows (or one plain
/// Tukey window when n <= 1), and subdivide_tukey(n) keeps a single root
/// window, tukey(p/n), that its partial windows are cut from.
pub fn windows(a: &Apodization, l: usize) -> Vec<Vec<f32>> {
    match a {
        Apodization::Rectangle => vec![rectangle(l)],
        Apodization::Hann => vec![hann(l)],
        Apodization::Welch => vec![welch(l)],
        Apodization::Tukey(p) => vec![tukey(l, *p)],
        Apodization::SubdivideTukey { parts, p } => vec![tukey(l, *p / *parts as f32)],
        Apodization::PartialTukey { n, ov, p } | Apodization::PunchoutTukey { n, ov, p } => {
            if *n <= 1 {
                return vec![tukey(l, *p)];
            }
            let ou = 1.0f32 / (1.0f32 - ov) - 1.0f32;
            let parts = *n as f32;
            (0..*n)
                .map(|m| {
                    let start = m as f32 / (parts + ou);
                    let end = (m as f32 + 1.0 + ou) / (parts + ou);
                    if matches!(a, Apodization::PartialTukey { .. }) {
                        partial_tukey(l, *p, start, end)
                    } else {
                        punchout_tukey(l, *p, start, end)
                    }
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shapes() {
        let t = tukey(4096, 0.5);
        assert_eq!(t[0], 0.0);
        assert_eq!(t[2048], 1.0);
        assert_eq!(t[4095], 0.0);
        assert!(t[100] > 0.0 && t[100] < 1.0);
        assert_eq!(tukey(10, 0.0), rectangle(10));
        assert_eq!(tukey(10, 1.0), hann(10));
        let p = partial_tukey(1000, 0.2, 0.0, 0.5);
        assert!(p[700] == 0.0 && p[250] == 1.0);
        let q = punchout_tukey(1000, 0.2, 0.25, 0.5);
        assert!(q[300] == 0.0 && q[100] == 1.0 && q[800] == 1.0);
        assert!(welch(9)[4] == 1.0);
        assert_eq!(Apodization::parse("tukey(5e-1)"), Some(Apodization::Tukey(0.5)));
        assert_eq!(Apodization::parse("subdivide_tukey(3)"), Some(Apodization::SubdivideTukey { parts: 3, p: 0.5 }));
        assert_eq!(Apodization::parse("partial_tukey(2)"), Some(Apodization::PartialTukey { n: 2, ov: 0.1, p: 0.2 }));
        assert_eq!(Apodization::parse("punchout_tukey(3/0/0.1)"), Some(Apodization::PunchoutTukey { n: 3, ov: 0.0, p: 0.1 }));
        assert!(Apodization::parse("subdivide_tukey(1)").is_none());
        assert_eq!(windows(&Apodization::PartialTukey { n: 1, ov: 0.1, p: 0.2 }, 100), vec![tukey(100, 0.2)]);
        assert_eq!(windows(&Apodization::PunchoutTukey { n: 3, ov: 0.2, p: 0.2 }, 300).len(), 3);
        assert!(Apodization::parse("rectangle").is_some() && Apodization::parse("hann").is_some() && Apodization::parse("welch").is_some());
        assert!(Apodization::parse("kaiser(3)").is_none());
        assert!(Apodization::parse("tukey(x)").is_none());
    }
}
