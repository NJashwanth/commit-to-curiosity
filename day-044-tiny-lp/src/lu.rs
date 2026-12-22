//! Sparse LU factorization of the simplex basis, Gilbert-Peierls style:
//! columns are taken one at a time (sparsest first), each is solved
//! against the L found so far by a depth-first sparse triangular solve, and
//! the pivot is the sparsest row whose entry is within a threshold of the
//! largest. Basis changes are kept as a product-form eta file until the
//! next refactorization.

#[derive(Clone, Debug, PartialEq)]
pub enum LuError {
    /// The basis is singular: `positions` had no acceptable pivot and
    /// `rows` were never pivoted. Replacing each position with the logical
    /// of one of those rows gives a nonsingular basis.
    Singular { positions: Vec<usize>, rows: Vec<usize> },
}

#[derive(Clone, Debug, Default)]
pub struct Lu {
    pub m: usize,
    /// order[k] = basis position factored at step k; prow[k] = its pivot row.
    order: Vec<usize>,
    prow: Vec<usize>,
    /// L column k: (row, multiplier) for rows pivoted after step k.
    l: Vec<Vec<(usize, f64)>>,
    /// U column k: (step j < k, value) and the diagonal.
    u: Vec<Vec<(usize, f64)>>,
    udiag: Vec<f64>,
    /// step at which each row was pivoted (usize::MAX if not yet).
    step_of_row: Vec<usize>,
    /// Product-form etas: (position r, column alpha as (position, value)).
    etas: Vec<(usize, f64, Vec<(usize, f64)>)>,
    pub eta_nnz: usize,
    pub factor_nnz: usize,
}

pub const THRESHOLD: f64 = 0.1;

impl Lu {
    /// Factor the m x m matrix whose columns are `cols[p]` (row, value) for p in 0..m.
    pub fn factor(m: usize, cols: &[&[(usize, f64)]]) -> Result<Lu, LuError> {
        assert_eq!(cols.len(), m);
        let mut row_count = vec![0usize; m];
        for c in cols {
            for &(r, _) in c.iter() {
                row_count[r] += 1;
            }
        }
        // column order: sparsest first, singleton columns first of all
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&p| (cols[p].len(), p));
        let mut lu = Lu {
            m,
            order: order.clone(),
            prow: vec![usize::MAX; m],
            l: Vec::with_capacity(m),
            u: Vec::with_capacity(m),
            udiag: vec![0.0; m],
            step_of_row: vec![usize::MAX; m],
            etas: vec![],
            eta_nnz: 0,
            factor_nnz: 0,
        };
        let mut x = vec![0.0f64; m];
        let mut mark = vec![false; m];
        let mut pattern: Vec<usize> = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut bad: Vec<usize> = vec![];
        for k in 0..m {
            let p = order[k];
            // sparse solve L x = b via DFS over steps whose pivot rows appear
            pattern.clear();
            for &(r, v) in cols[p].iter() {
                x[r] += v;
                if !mark[r] {
                    // DFS from row r
                    mark[r] = true;
                    stack.push((r, 0));
                    while let Some(&mut (row, ref mut idx)) = stack.last_mut() {
                        let s = lu.step_of_row[row];
                        let children: &[(usize, f64)] = if s == usize::MAX { &[] } else { &lu.l[s] };
                        if *idx < children.len() {
                            let child = children[*idx].0;
                            *idx += 1;
                            if !mark[child] {
                                mark[child] = true;
                                stack.push((child, 0));
                            }
                        } else {
                            pattern.push(row);
                            stack.pop();
                        }
                    }
                }
            }
            // pattern is in reverse topological order; process steps in increasing order
            pattern.reverse();
            for &row in pattern.iter() {
                let s = lu.step_of_row[row];
                if s != usize::MAX {
                    let v = x[row];
                    if v != 0.0 {
                        for &(i, lv) in lu.l[s].iter() {
                            x[i] -= lv * v;
                        }
                    }
                }
            }
            // choose pivot among unpivoted rows of the pattern
            let mut maxv: f64 = 0.0;
            for &row in pattern.iter() {
                if lu.step_of_row[row] == usize::MAX {
                    maxv = maxv.max(x[row].abs());
                }
            }
            let mut ucol = vec![];
            let mut lcol = vec![];
            if maxv <= 1e-11 {
                for &row in pattern.iter() {
                    x[row] = 0.0;
                    mark[row] = false;
                }
                for &(r, _) in cols[p].iter() {
                    row_count[r] -= 1;
                }
                bad.push(p);
                lu.prow[k] = usize::MAX;
                lu.u.push(vec![]);
                lu.l.push(vec![]);
                continue;
            }
            let mut best = usize::MAX;
            let mut best_cnt = usize::MAX;
            let mut best_abs = 0.0;
            for &row in pattern.iter() {
                if lu.step_of_row[row] == usize::MAX {
                    let a = x[row].abs();
                    if a >= THRESHOLD * maxv
                        && (row_count[row] < best_cnt || (row_count[row] == best_cnt && a > best_abs))
                    {
                        best = row;
                        best_cnt = row_count[row];
                        best_abs = a;
                    }
                }
            }
            let piv = x[best];
            for &row in pattern.iter() {
                let v = x[row];
                let s = lu.step_of_row[row];
                if s != usize::MAX {
                    if v != 0.0 {
                        ucol.push((s, v));
                    }
                } else if row != best && v != 0.0 {
                    lcol.push((row, v / piv));
                }
                x[row] = 0.0;
                mark[row] = false;
            }
            for &(r, _) in cols[p].iter() {
                row_count[r] -= 1;
            }
            lu.factor_nnz += ucol.len() + lcol.len() + 1;
            lu.prow[k] = best;
            lu.step_of_row[best] = k;
            lu.udiag[k] = piv;
            lu.u.push(ucol);
            lu.l.push(lcol);
        }
        if !bad.is_empty() {
            let rows = (0..m).filter(|&r| lu.step_of_row[r] == usize::MAX).collect();
            return Err(LuError::Singular { positions: bad, rows });
        }
        Ok(lu)
    }

    /// Solve B y = a. `a` is indexed by row on entry; on exit it holds y by basis position.
    pub fn ftran(&self, a: &mut Vec<f64>) {
        let m = self.m;
        for k in 0..m {
            let v = a[self.prow[k]];
            if v != 0.0 {
                for &(i, l) in &self.l[k] {
                    a[i] -= l * v;
                }
            }
        }
        let mut w: Vec<f64> = (0..m).map(|k| a[self.prow[k]]).collect();
        let mut y = vec![0.0; m];
        for k in (0..m).rev() {
            let yk = w[k] / self.udiag[k];
            if yk != 0.0 {
                for &(j, u) in &self.u[k] {
                    w[j] -= u * yk;
                }
            }
            y[self.order[k]] = yk;
        }
        for (r, piv, col) in &self.etas {
            let yr = y[*r] / piv;
            if yr != 0.0 {
                for &(i, v) in col {
                    y[i] -= v * yr;
                }
            }
            y[*r] = yr;
        }
        *a = y;
    }

    /// Solve B^T y = e. `e` is indexed by basis position on entry; on exit it holds y by row.
    pub fn btran(&self, e: &mut Vec<f64>) {
        let m = self.m;
        for (r, piv, col) in self.etas.iter().rev() {
            let mut s = e[*r];
            for &(i, v) in col {
                s -= v * e[i];
            }
            e[*r] = s / piv;
        }
        let mut w = vec![0.0; m];
        for k in 0..m {
            let mut s = e[self.order[k]];
            for &(j, u) in &self.u[k] {
                s -= u * w[j];
            }
            w[k] = s / self.udiag[k];
        }
        let mut z = vec![0.0; m];
        for k in 0..m {
            z[self.prow[k]] = w[k];
        }
        for k in (0..m).rev() {
            let mut s = z[self.prow[k]];
            for &(i, l) in &self.l[k] {
                s -= l * z[i];
            }
            z[self.prow[k]] = s;
        }
        *e = z;
    }

    /// Record that basis position `r` was replaced by a column whose FTRAN is `alpha`.
    pub fn update(&mut self, r: usize, alpha: &[f64]) {
        let piv = alpha[r];
        let col: Vec<(usize, f64)> = alpha
            .iter()
            .enumerate()
            .filter(|&(i, &v)| i != r && v.abs() > 1e-14)
            .map(|(i, &v)| (i, v))
            .collect();
        self.eta_nnz += col.len() + 1;
        self.etas.push((r, piv, col));
    }

    pub fn num_updates(&self) -> usize {
        self.etas.len()
    }
}
