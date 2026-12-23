//! A dense 2D array of f64 stored row by row (x fastest).

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Field {
    pub nx: usize,
    pub ny: usize,
    pub data: Vec<f64>,
}

impl Field {
    pub fn new(nx: usize, ny: usize) -> Field {
        Field { nx, ny, data: vec![0.0; nx * ny] }
    }

    pub fn from_fn(nx: usize, ny: usize, f: impl Fn(usize, usize) -> f64) -> Field {
        let mut out = Field::new(nx, ny);
        for j in 0..ny {
            for i in 0..nx {
                out.data[j * nx + i] = f(i, j);
            }
        }
        out
    }

    #[inline(always)]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    #[inline(always)]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[j * self.nx + i]
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        let k = j * self.nx + i;
        self.data[k] = v;
    }

    pub fn fill(&mut self, v: f64) {
        self.data.iter_mut().for_each(|x| *x = v);
    }

    pub fn mean(&self) -> f64 {
        self.data.iter().sum::<f64>() / self.data.len() as f64
    }

    pub fn sub_mean(&mut self) {
        let m = self.mean();
        self.data.iter_mut().for_each(|x| *x -= m);
    }

    pub fn norm2(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    }

    pub fn min_max(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &x in &self.data {
            lo = lo.min(x);
            hi = hi.max(x);
        }
        (lo, hi)
    }

    /// Bilinear sample at continuous index coordinates (x, y), clamped to the array.
    pub fn sample(&self, x: f64, y: f64) -> f64 {
        let x = x.clamp(0.0, (self.nx - 1) as f64);
        let y = y.clamp(0.0, (self.ny - 1) as f64);
        let i0 = (x.floor() as usize).min(self.nx.saturating_sub(2));
        let j0 = (y.floor() as usize).min(self.ny.saturating_sub(2));
        let i1 = (i0 + 1).min(self.nx - 1);
        let j1 = (j0 + 1).min(self.ny - 1);
        let fx = x - i0 as f64;
        let fy = y - j0 as f64;
        let a = self.get(i0, j0) * (1.0 - fx) + self.get(i1, j0) * fx;
        let b = self.get(i0, j1) * (1.0 - fx) + self.get(i1, j1) * fx;
        a * (1.0 - fy) + b * fy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        let mut f = Field::from_fn(3, 2, |i, j| (i + 10 * j) as f64);
        assert_eq!(f.get(2, 1), 12.0);
        assert_eq!(f.idx(1, 1), 4);
        assert_eq!(f.min_max(), (0.0, 12.0));
        assert_eq!(f.max_abs(), 12.0);
        assert!((f.mean() - 6.0).abs() < 1e-12);
        f.sub_mean();
        assert!(f.mean().abs() < 1e-12);
        f.fill(2.0);
        assert!((f.norm2() - (24.0f64).sqrt()).abs() < 1e-12);
        f.set(0, 0, 5.0);
        assert_eq!(f.get(0, 0), 5.0);
    }

    #[test]
    fn bilinear() {
        let f = Field::from_fn(4, 4, |i, j| i as f64 + 2.0 * j as f64);
        assert!((f.sample(1.5, 2.25) - (1.5 + 4.5)).abs() < 1e-12);
        assert!((f.sample(3.0, 3.0) - 9.0).abs() < 1e-12);
        assert!((f.sample(-1.0, 10.0) - 6.0).abs() < 1e-12);
    }
}
