//! A plain O(NM) longest common subsequence, used as the ground truth that
//! the fast algorithms are tested against, plus checks on edit scripts.

/// Length of the longest common subsequence of `a` and `b`.
pub fn lcs_len(a: &[u32], b: &[u32]) -> usize {
    let m = b.len();
    let mut prev = vec![0usize; m + 1];
    let mut cur = vec![0usize; m + 1];
    for &x in a {
        for j in 0..m {
            cur[j + 1] = if x == b[j] { prev[j] + 1 } else { cur[j].max(prev[j + 1]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

/// The smallest number of deleted plus inserted lines that turns `a` into `b`.
pub fn min_edit_cost(a: &[u32], b: &[u32]) -> usize {
    a.len() + b.len() - 2 * lcs_len(a, b)
}

/// Number of changed lines on both sides.
pub fn cost(ca: &[bool], cb: &[bool]) -> usize {
    ca.iter().filter(|&&c| c).count() + cb.iter().filter(|&&c| c).count()
}

/// An edit script is valid when the lines it leaves unchanged on each side
/// form the same sequence, so pairing them up in order gives equal lines.
pub fn is_valid(a: &[u32], b: &[u32], ca: &[bool], cb: &[bool]) -> bool {
    if ca.len() != a.len() || cb.len() != b.len() {
        return false;
    }
    let ka = a.iter().zip(ca).filter(|(_, c)| !**c).map(|(x, _)| *x);
    let kb = b.iter().zip(cb).filter(|(_, c)| !**c).map(|(x, _)| *x);
    ka.eq(kb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_lcs() {
        // ABCABBA against CBABAC: LCS 4, edit distance 5 (Myers' example)
        let a = [0, 1, 2, 0, 1, 1, 0];
        let b = [2, 1, 0, 1, 0, 2];
        assert_eq!(lcs_len(&a, &b), 4);
        assert_eq!(min_edit_cost(&a, &b), 5);
        assert_eq!(min_edit_cost(&[], &[1, 2]), 2);
    }

    #[test]
    fn validity() {
        let a = [0, 1, 2];
        let b = [0, 2];
        assert!(is_valid(&a, &b, &[false, true, false], &[false, false]));
        assert!(!is_valid(&a, &b, &[false, false, true], &[false, false]));
        assert!(!is_valid(&a, &b, &[false, true], &[false, false]));
        assert_eq!(cost(&[true, false], &[true, true]), 3);
    }
}
