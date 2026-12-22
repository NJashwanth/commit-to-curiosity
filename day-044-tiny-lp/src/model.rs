//! The problem description: variables with bounds, cost and integrality,
//! and rows `lo <= a x <= hi`, stored column by column.

pub const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sense {
    Minimize,
    Maximize,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub sense: Sense,
    /// Constant added to the objective.
    pub offset: f64,
    pub col_names: Vec<String>,
    pub cost: Vec<f64>,
    pub col_lo: Vec<f64>,
    pub col_hi: Vec<f64>,
    pub integer: Vec<bool>,
    /// Column-major nonzeros: `cols[j]` holds `(row, value)` pairs, rows ascending.
    pub cols: Vec<Vec<(usize, f64)>>,
    pub row_names: Vec<String>,
    pub row_lo: Vec<f64>,
    pub row_hi: Vec<f64>,
}

impl Default for Model {
    fn default() -> Self {
        Self::new("model")
    }
}

impl Model {
    pub fn new(name: &str) -> Self {
        Model {
            name: name.to_string(),
            sense: Sense::Minimize,
            offset: 0.0,
            col_names: vec![],
            cost: vec![],
            col_lo: vec![],
            col_hi: vec![],
            integer: vec![],
            cols: vec![],
            row_names: vec![],
            row_lo: vec![],
            row_hi: vec![],
        }
    }
    pub fn num_cols(&self) -> usize {
        self.cost.len()
    }
    pub fn num_rows(&self) -> usize {
        self.row_lo.len()
    }
    pub fn nnz(&self) -> usize {
        self.cols.iter().map(|c| c.len()).sum()
    }
    pub fn num_integer(&self) -> usize {
        self.integer.iter().filter(|&&b| b).count()
    }
    pub fn is_mip(&self) -> bool {
        self.integer.iter().any(|&b| b)
    }

    /// Add a variable and return its index.
    pub fn add_col(&mut self, name: &str, lo: f64, hi: f64, cost: f64, integer: bool) -> usize {
        self.col_names.push(name.to_string());
        self.cost.push(cost);
        self.col_lo.push(lo);
        self.col_hi.push(hi);
        self.integer.push(integer);
        self.cols.push(vec![]);
        self.cost.len() - 1
    }

    /// Add a row `lo <= sum coef * x <= hi` and return its index.
    pub fn add_row(&mut self, name: &str, lo: f64, hi: f64, entries: &[(usize, f64)]) -> usize {
        let r = self.row_lo.len();
        self.row_names.push(name.to_string());
        self.row_lo.push(lo);
        self.row_hi.push(hi);
        for &(j, v) in entries {
            if v != 0.0 {
                self.cols[j].push((r, v));
            }
        }
        r
    }

    /// Objective value of a point, including the offset, in the model's own sense.
    pub fn objective(&self, x: &[f64]) -> f64 {
        self.offset + self.cost.iter().zip(x).map(|(c, v)| c * v).sum::<f64>()
    }

    /// Row activities `A x`.
    pub fn activity(&self, x: &[f64]) -> Vec<f64> {
        let mut act = vec![0.0; self.num_rows()];
        for (j, col) in self.cols.iter().enumerate() {
            if x[j] != 0.0 {
                for &(r, v) in col {
                    act[r] += v * x[j];
                }
            }
        }
        act
    }

    /// Largest bound or row violation of a point, relative to `1 + |bound|`.
    pub fn max_violation(&self, x: &[f64]) -> f64 {
        let mut worst: f64 = 0.0;
        let viol = |v: f64, lo: f64, hi: f64| -> f64 {
            let mut w: f64 = 0.0;
            if v < lo {
                w = w.max((lo - v) / (1.0 + lo.abs()));
            }
            if v > hi {
                w = w.max((v - hi) / (1.0 + hi.abs()));
            }
            w
        };
        for j in 0..self.num_cols() {
            worst = worst.max(viol(x[j], self.col_lo[j], self.col_hi[j]));
        }
        let act = self.activity(x);
        for r in 0..self.num_rows() {
            worst = worst.max(viol(act[r], self.row_lo[r], self.row_hi[r]));
        }
        worst
    }

    /// Largest distance of an integer variable from the nearest integer.
    pub fn max_fractionality(&self, x: &[f64]) -> f64 {
        let mut worst: f64 = 0.0;
        for j in 0..self.num_cols() {
            if self.integer[j] {
                worst = worst.max((x[j] - x[j].round()).abs());
            }
        }
        worst
    }

    /// The same problem with the integrality restrictions dropped.
    pub fn relaxation(&self) -> Model {
        let mut m = self.clone();
        for b in m.integer.iter_mut() {
            *b = false;
        }
        m
    }

    /// Row-major copy of the matrix: `rows[r]` holds `(col, value)`.
    pub fn row_major(&self) -> Vec<Vec<(usize, f64)>> {
        let mut rows = vec![vec![]; self.num_rows()];
        for (j, col) in self.cols.iter().enumerate() {
            for &(r, v) in col {
                rows[r].push((j, v));
            }
        }
        rows
    }
}
