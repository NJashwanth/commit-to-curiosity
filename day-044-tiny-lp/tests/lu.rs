use tinylp::lu::{Lu, LuError};
use tinylp::util::Rng;

fn random_matrix(rng: &mut Rng, m: usize, density: f64) -> Vec<Vec<(usize, f64)>> {
    // diagonal plus random entries, so it is (almost surely) nonsingular
    let mut cols = vec![];
    for j in 0..m {
        let mut c = vec![(j, 1.0 + rng.f64() * 3.0)];
        for i in 0..m {
            if i != j && rng.chance(density) {
                c.push((i, rng.f64() * 2.0 - 1.0));
            }
        }
        c.sort_by_key(|e| e.0);
        cols.push(c);
    }
    // shuffle columns so the diagonal is hidden
    for j in (1..m).rev() {
        let k = rng.below(j + 1);
        cols.swap(j, k);
    }
    cols
}

fn matvec(cols: &[Vec<(usize, f64)>], y: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for (p, c) in cols.iter().enumerate() {
        for &(r, v) in c {
            out[r] += v * y[p];
        }
    }
    out
}

#[test]
fn ftran_and_btran_solve_random_sparse_systems() {
    let mut rng = Rng::new(3);
    for trial in 0..60 {
        let m = 1 + rng.below(80);
        let cols = random_matrix(&mut rng, m, 0.05);
        let refs: Vec<&[(usize, f64)]> = cols.iter().map(|c| c.as_slice()).collect();
        let lu = Lu::factor(m, &refs).unwrap();
        let b: Vec<f64> = (0..m).map(|_| rng.f64() - 0.5).collect();
        let mut y = b.clone();
        lu.ftran(&mut y);
        let back = matvec(&cols, &y, m);
        for i in 0..m {
            assert!((back[i] - b[i]).abs() < 1e-9, "trial {} ftran", trial);
        }
        // btran: B^T z = e
        let e: Vec<f64> = (0..m).map(|_| rng.f64() - 0.5).collect();
        let mut z = e.clone();
        lu.btran(&mut z);
        for p in 0..m {
            let v: f64 = cols[p].iter().map(|&(r, a)| a * z[r]).sum();
            assert!((v - e[p]).abs() < 1e-9, "trial {} btran", trial);
        }
    }
}

#[test]
fn eta_updates_match_a_fresh_factorization() {
    let mut rng = Rng::new(9);
    let m = 40;
    let mut cols = random_matrix(&mut rng, m, 0.08);
    let refs: Vec<&[(usize, f64)]> = cols.iter().map(|c| c.as_slice()).collect();
    let mut lu = Lu::factor(m, &refs).unwrap();
    for _ in 0..30 {
        // replace a random column with a new one
        let r = rng.below(m);
        let mut newc = vec![(r, 2.0 + rng.f64())];
        for i in 0..m {
            if i != r && rng.chance(0.1) {
                newc.push((i, rng.f64() - 0.5));
            }
        }
        newc.sort_by_key(|e| e.0);
        let mut alpha = vec![0.0; m];
        for &(i, v) in &newc {
            alpha[i] = v;
        }
        lu.ftran(&mut alpha);
        if alpha[r].abs() < 1e-3 {
            continue;
        }
        lu.update(r, &alpha);
        cols[r] = newc;
        let b: Vec<f64> = (0..m).map(|_| rng.f64()).collect();
        let mut y = b.clone();
        lu.ftran(&mut y);
        let back = matvec(&cols, &y, m);
        for i in 0..m {
            assert!((back[i] - b[i]).abs() < 1e-8);
        }
        let mut z = b.clone();
        lu.btran(&mut z);
        for p in 0..m {
            let v: f64 = cols[p].iter().map(|&(rr, a)| a * z[rr]).sum();
            assert!((v - b[p]).abs() < 1e-8);
        }
    }
    assert!(lu.num_updates() > 10);
    assert!(lu.eta_nnz > 0);
}

#[test]
fn singular_basis_names_columns_and_rows() {
    // columns 0 and 2 are equal; row 2 is never touched
    let cols = vec![vec![(0, 1.0), (1, 1.0)], vec![(1, 2.0)], vec![(0, 1.0), (1, 1.0)]];
    let refs: Vec<&[(usize, f64)]> = cols.iter().map(|c| c.as_slice()).collect();
    match Lu::factor(3, &refs) {
        Err(LuError::Singular { positions, rows }) => {
            assert_eq!(positions.len(), 1);
            assert_eq!(rows, vec![2]);
        }
        Ok(_) => panic!("should be singular"),
    }
}
