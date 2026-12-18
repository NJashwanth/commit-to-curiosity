//! Myers' O(ND) diff in the shape git's xdiff gives it.
//!
//! Before the search, xdiff trims the common head and tail and throws away
//! lines that cannot match: a line of A that never occurs in B is changed
//! whatever happens, and a line that occurs very often in B is dropped when
//! it sits in a run of such lines. The search itself is the linear-space
//! divide and conquer from Myers' paper: run the greedy forward and backward
//! searches toward each other until they overlap on a diagonal, split the box
//! there and recurse. Unless a minimal diff is asked for, two heuristics
//! stop the search early on big, very different inputs.

/// Integer square root rounded to a power of two, as xdiff computes it.
pub fn bogosqrt(mut n: i64) -> i64 {
    let mut i = 1;
    while n > 0 {
        i <<= 1;
        n >>= 2;
    }
    i
}

const MAX_EQLIMIT: i64 = 1024;
const SIMSCAN_WINDOW: i64 = 100;
const KPDIS_RUN: i64 = 4;
const MAX_COST_MIN: i64 = 256;
const SNAKE_CNT: i64 = 20;
const HEUR_MIN_COST: i64 = 256;
const K_HEUR: i64 = 4;
const LINE_MAX: i64 = i64::MAX;

/// Counters for the experiments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub discarded: usize,
    pub splits: usize,
    pub heuristic_splits: usize,
}

/// Marks changed lines of `a` and `b` the way git does. Class numbers are
/// compared for equality only. `minimal` is git's `--minimal`: it turns off
/// the search's cut-off heuristics but, as in git, not the discarding of
/// lines with many matches, so it is not always minimal.
pub fn diff(a: &[u32], b: &[u32], minimal: bool) -> (Vec<bool>, Vec<bool>) {
    diff_stats(a, b, minimal, true).0
}

/// A truly minimal diff: no heuristics and no discarding of lines that have
/// matches, so the script always reaches the LCS bound.
pub fn diff_exact(a: &[u32], b: &[u32]) -> (Vec<bool>, Vec<bool>) {
    diff_stats(a, b, true, false).0
}

pub fn diff_stats(a: &[u32], b: &[u32], minimal: bool, discard_multi: bool) -> ((Vec<bool>, Vec<bool>), Stats) {
    let n = a.len() as i64;
    let m = b.len() as i64;
    let mut stats = Stats::default();
    let mut rchg1 = vec![false; a.len()];
    let mut rchg2 = vec![false; b.len()];

    // xdl_trim_ends
    let lim = n.min(m);
    let mut i = 0;
    while i < lim && a[i as usize] == b[i as usize] {
        i += 1;
    }
    let dstart = i;
    let lim = lim - dstart;
    let mut j = 0;
    while j < lim && a[(n - 1 - j) as usize] == b[(m - 1 - j) as usize] {
        j += 1;
    }
    let dend1 = n - j - 1;
    let dend2 = m - j - 1;

    // xdl_cleanup_records: count each class on both sides
    let classes = a.iter().chain(b).map(|&x| x as usize + 1).max().unwrap_or(0);
    let mut len1 = vec![0i64; classes];
    let mut len2 = vec![0i64; classes];
    for &x in a {
        len1[x as usize] += 1;
    }
    for &x in b {
        len2[x as usize] += 1;
    }
    let mark = |nrec: i64, start: i64, end: i64, side: &[u32], other: &[i64]| -> Vec<u8> {
        let mlim = bogosqrt(nrec).min(MAX_EQLIMIT);
        let mut dis = vec![0u8; side.len() + 1];
        let mut k = start;
        while k <= end {
            let nm = other[side[k as usize] as usize];
            dis[k as usize] = if nm == 0 {
                0
            } else if nm >= mlim && discard_multi {
                2
            } else {
                1
            };
            k += 1;
        }
        dis
    };
    let dis1 = mark(n, dstart, dend1, a, &len2);
    let dis2 = mark(m, dstart, dend2, b, &len1);
    let keep = |dis: &[u8], start: i64, end: i64, side: &[u32], rchg: &mut [bool], stats: &mut Stats| {
        let mut ha = Vec::new();
        let mut rindex = Vec::new();
        let mut k = start;
        while k <= end {
            let d = dis[k as usize];
            if d == 1 || (d == 2 && !clean_mmatch(dis, k, start, end)) {
                rindex.push(k as usize);
                ha.push(side[k as usize]);
            } else {
                rchg[k as usize] = true;
                stats.discarded += 1;
            }
            k += 1;
        }
        (ha, rindex)
    };
    let (ha1, rindex1) = keep(&dis1, dstart, dend1, a, &mut rchg1, &mut stats);
    let (ha2, rindex2) = keep(&dis2, dstart, dend2, b, &mut rchg2, &mut stats);

    let nreff1 = ha1.len() as i64;
    let nreff2 = ha2.len() as i64;
    let ndiags = nreff1 + nreff2 + 3;
    let mxcost = bogosqrt(ndiags).max(MAX_COST_MIN);
    let mut kvdf = vec![0i64; ndiags as usize];
    let mut kvdb = vec![0i64; ndiags as usize];
    let env = Env { ha1: &ha1, ha2: &ha2, off: nreff2 + 1, mxcost };

    // xdl_recs_cmp, with an explicit stack instead of recursion
    let mut stack = vec![(0i64, nreff1, 0i64, nreff2, minimal)];
    while let Some((mut off1, mut lim1, mut off2, mut lim2, need_min)) = stack.pop() {
        while off1 < lim1 && off2 < lim2 && ha1[off1 as usize] == ha2[off2 as usize] {
            off1 += 1;
            off2 += 1;
        }
        while off1 < lim1 && off2 < lim2 && ha1[(lim1 - 1) as usize] == ha2[(lim2 - 1) as usize] {
            lim1 -= 1;
            lim2 -= 1;
        }
        if off1 == lim1 {
            for k in off2..lim2 {
                rchg2[rindex2[k as usize]] = true;
            }
        } else if off2 == lim2 {
            for k in off1..lim1 {
                rchg1[rindex1[k as usize]] = true;
            }
        } else {
            let spl = env.split(off1, lim1, off2, lim2, &mut kvdf, &mut kvdb, need_min);
            stats.splits += 1;
            if spl.heuristic {
                stats.heuristic_splits += 1;
            }
            // push the high half first so the low half runs first, like the recursion
            stack.push((spl.i1, lim1, spl.i2, lim2, spl.min_hi));
            stack.push((off1, spl.i1, off2, spl.i2, spl.min_lo));
        }
    }
    ((rchg1, rchg2), stats)
}

/// xdl_clean_mmatch: drop a line with many matches only when it sits inside
/// a run made mostly of lines with no match at all.
fn clean_mmatch(dis: &[u8], i: i64, s: i64, e: i64) -> bool {
    let s = if i - s > SIMSCAN_WINDOW { i - SIMSCAN_WINDOW } else { s };
    let e = if e - i > SIMSCAN_WINDOW { i + SIMSCAN_WINDOW } else { e };
    let (mut rdis0, mut rpdis0) = (0, 1);
    let mut r = 1;
    while i - r >= s {
        match dis[(i - r) as usize] {
            0 => rdis0 += 1,
            2 => rpdis0 += 1,
            _ => break,
        }
        r += 1;
    }
    if rdis0 == 0 {
        return false;
    }
    let (mut rdis1, mut rpdis1) = (0, 1);
    r = 1;
    while i + r <= e {
        match dis[(i + r) as usize] {
            0 => rdis1 += 1,
            2 => rpdis1 += 1,
            _ => break,
        }
        r += 1;
    }
    if rdis1 == 0 {
        return false;
    }
    rdis1 += rdis0;
    rpdis1 += rpdis0;
    rpdis1 * KPDIS_RUN < rpdis1 + rdis1
}

struct Env<'a> {
    ha1: &'a [u32],
    ha2: &'a [u32],
    off: i64,
    mxcost: i64,
}

struct Split {
    i1: i64,
    i2: i64,
    min_lo: bool,
    min_hi: bool,
    heuristic: bool,
}

impl Env<'_> {
    /// xdl_split: find the middle snake of the box (off1..lim1, off2..lim2).
    #[allow(clippy::too_many_arguments)]
    fn split(&self, off1: i64, lim1: i64, off2: i64, lim2: i64, kvdf: &mut [i64], kvdb: &mut [i64], need_min: bool) -> Split {
        let (ha1, ha2, o) = (self.ha1, self.ha2, self.off);
        let f = |d: i64| (d + o) as usize;
        let dmin = off1 - lim2;
        let dmax = lim1 - off2;
        let fmid = off1 - off2;
        let bmid = lim1 - lim2;
        let odd = (fmid - bmid) & 1 != 0;
        let (mut fmin, mut fmax) = (fmid, fmid);
        let (mut bmin, mut bmax) = (bmid, bmid);
        kvdf[f(fmid)] = off1;
        kvdb[f(bmid)] = lim1;
        let mut ec = 1i64;
        loop {
            let mut got_snake = false;
            if fmin > dmin {
                fmin -= 1;
                kvdf[f(fmin - 1)] = -1;
            } else {
                fmin += 1;
            }
            if fmax < dmax {
                fmax += 1;
                kvdf[f(fmax + 1)] = -1;
            } else {
                fmax -= 1;
            }
            let mut d = fmax;
            while d >= fmin {
                let mut i1 = if kvdf[f(d - 1)] >= kvdf[f(d + 1)] { kvdf[f(d - 1)] + 1 } else { kvdf[f(d + 1)] };
                let prev1 = i1;
                let mut i2 = i1 - d;
                while i1 < lim1 && i2 < lim2 && ha1[i1 as usize] == ha2[i2 as usize] {
                    i1 += 1;
                    i2 += 1;
                }
                if i1 - prev1 > SNAKE_CNT {
                    got_snake = true;
                }
                kvdf[f(d)] = i1;
                if odd && bmin <= d && d <= bmax && kvdb[f(d)] <= i1 {
                    return Split { i1, i2, min_lo: true, min_hi: true, heuristic: false };
                }
                d -= 2;
            }

            if bmin > dmin {
                bmin -= 1;
                kvdb[f(bmin - 1)] = LINE_MAX;
            } else {
                bmin += 1;
            }
            if bmax < dmax {
                bmax += 1;
                kvdb[f(bmax + 1)] = LINE_MAX;
            } else {
                bmax -= 1;
            }
            let mut d = bmax;
            while d >= bmin {
                let mut i1 = if kvdb[f(d - 1)] < kvdb[f(d + 1)] { kvdb[f(d - 1)] } else { kvdb[f(d + 1)] - 1 };
                let prev1 = i1;
                let mut i2 = i1 - d;
                while i1 > off1 && i2 > off2 && ha1[(i1 - 1) as usize] == ha2[(i2 - 1) as usize] {
                    i1 -= 1;
                    i2 -= 1;
                }
                if prev1 - i1 > SNAKE_CNT {
                    got_snake = true;
                }
                kvdb[f(d)] = i1;
                if !odd && fmin <= d && d <= fmax && i1 <= kvdf[f(d)] {
                    return Split { i1, i2, min_lo: true, min_hi: true, heuristic: false };
                }
                d -= 2;
            }

            if need_min {
                ec += 1;
                continue;
            }

            // Heuristic 1: a long snake far along a diagonal is a good place
            // to cut even if the two searches have not met.
            if got_snake && ec > HEUR_MIN_COST {
                let mut best = 0;
                let mut spl = (0, 0);
                let mut d = fmax;
                while d >= fmin {
                    let dd = if d > fmid { d - fmid } else { fmid - d };
                    let i1 = kvdf[f(d)];
                    let i2 = i1 - d;
                    let v = (i1 - off1) + (i2 - off2) - dd;
                    if v > K_HEUR * ec && v > best && off1 + SNAKE_CNT <= i1 && i1 < lim1 && off2 + SNAKE_CNT <= i2 && i2 < lim2 {
                        let mut k = 1;
                        while ha1[(i1 - k) as usize] == ha2[(i2 - k) as usize] {
                            if k == SNAKE_CNT {
                                best = v;
                                spl = (i1, i2);
                                break;
                            }
                            k += 1;
                        }
                    }
                    d -= 2;
                }
                if best > 0 {
                    return Split { i1: spl.0, i2: spl.1, min_lo: true, min_hi: false, heuristic: true };
                }
                let mut d = bmax;
                while d >= bmin {
                    let dd = if d > bmid { d - bmid } else { bmid - d };
                    let i1 = kvdb[f(d)];
                    let i2 = i1 - d;
                    let v = (lim1 - i1) + (lim2 - i2) - dd;
                    if v > K_HEUR * ec && v > best && off1 < i1 && i1 <= lim1 - SNAKE_CNT && off2 < i2 && i2 <= lim2 - SNAKE_CNT {
                        let mut k = 0;
                        while ha1[(i1 + k) as usize] == ha2[(i2 + k) as usize] {
                            if k == SNAKE_CNT - 1 {
                                best = v;
                                spl = (i1, i2);
                                break;
                            }
                            k += 1;
                        }
                    }
                    d -= 2;
                }
                if best > 0 {
                    return Split { i1: spl.0, i2: spl.1, min_lo: false, min_hi: true, heuristic: true };
                }
            }

            // Heuristic 2: enough is enough. Cut at the furthest reaching
            // point of either search.
            if ec >= self.mxcost {
                let (mut fbest, mut fbest1) = (-1i64, -1i64);
                let mut d = fmax;
                while d >= fmin {
                    let mut i1 = kvdf[f(d)].min(lim1);
                    let mut i2 = i1 - d;
                    if lim2 < i2 {
                        i1 = lim2 + d;
                        i2 = lim2;
                    }
                    if fbest < i1 + i2 {
                        fbest = i1 + i2;
                        fbest1 = i1;
                    }
                    d -= 2;
                }
                let (mut bbest, mut bbest1) = (LINE_MAX, LINE_MAX);
                let mut d = bmax;
                while d >= bmin {
                    let mut i1 = off1.max(kvdb[f(d)]);
                    let mut i2 = i1 - d;
                    if i2 < off2 {
                        i1 = off2 + d;
                        i2 = off2;
                    }
                    if i1 + i2 < bbest {
                        bbest = i1 + i2;
                        bbest1 = i1;
                    }
                    d -= 2;
                }
                return if (lim1 + lim2) - bbest < fbest - (off1 + off2) {
                    Split { i1: fbest1, i2: fbest - fbest1, min_lo: true, min_hi: false, heuristic: true }
                } else {
                    Split { i1: bbest1, i2: bbest - bbest1, min_lo: false, min_hi: true, heuristic: true }
                };
            }
            ec += 1;
        }
    }
}

/// The textbook greedy forward search (Myers 1986, section 2), kept for
/// comparison: it remembers every V array and walks back through them.
/// Memory is O(D^2), so it is only for small inputs and tests.
pub fn greedy(a: &[u32], b: &[u32]) -> (Vec<bool>, Vec<bool>) {
    let n = a.len() as i64;
    let m = b.len() as i64;
    let max = (n + m) as usize;
    let off = max as i64 + 1;
    let mut v = vec![0i64; 2 * max + 3];
    let mut trace: Vec<Vec<i64>> = Vec::new();
    'outer: for d in 0..=max as i64 {
        let mut k = -d;
        while k <= d {
            let mut x = if k == -d || (k != d && v[(k - 1 + off) as usize] < v[(k + 1 + off) as usize]) {
                v[(k + 1 + off) as usize]
            } else {
                v[(k - 1 + off) as usize] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[(k + off) as usize] = x;
            if x >= n && y >= m {
                trace.push(v.clone());
                break 'outer;
            }
            k += 2;
        }
        trace.push(v.clone());
    }
    let mut ca = vec![false; a.len()];
    let mut cb = vec![false; b.len()];
    let (mut x, mut y) = (n, m);
    for d in (1..trace.len() as i64).rev() {
        let v = &trace[(d - 1) as usize];
        let k = x - y;
        let down = k == -d || (k != d && v[(k - 1 + off) as usize] < v[(k + 1 + off) as usize]);
        let pk = if down { k + 1 } else { k - 1 };
        let px = v[(pk + off) as usize];
        let py = px - pk;
        // walk back along the snake to the end of the single edit
        let (sx, sy) = if down { (px, py + 1) } else { (px + 1, py) };
        while x > sx && y > sy {
            x -= 1;
            y -= 1;
        }
        if down {
            cb[py as usize] = true;
        } else {
            ca[px as usize] = true;
        }
        x = px;
        y = py;
    }
    (ca, cb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcs;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn random_pair(seed: &mut u64, alpha: u64, n: usize) -> (Vec<u32>, Vec<u32>) {
        let a: Vec<u32> = (0..rng(seed) as usize % n).map(|_| (rng(seed) % alpha) as u32).collect();
        let mut b = Vec::new();
        for &x in &a {
            match rng(seed) % 6 {
                0 => {}
                1 => {
                    b.push((rng(seed) % alpha) as u32);
                    b.push(x);
                }
                2 => b.push((rng(seed) % alpha) as u32),
                _ => b.push(x),
            }
        }
        if rng(seed) % 3 == 0 {
            b.push((rng(seed) % alpha) as u32);
        }
        (a, b)
    }

    #[test]
    fn bogosqrt_matches_xdiff() {
        assert_eq!(bogosqrt(0), 1);
        assert_eq!(bogosqrt(1), 2);
        assert_eq!(bogosqrt(4), 4);
        assert_eq!(bogosqrt(100), 16);
        assert_eq!(bogosqrt(1 << 20), 2048);
    }

    #[test]
    fn edges() {
        assert_eq!(diff(&[], &[], false), (vec![], vec![]));
        assert_eq!(diff(&[1, 2], &[], false).0, vec![true, true]);
        assert_eq!(diff(&[], &[1], false).1, vec![true]);
        assert_eq!(diff(&[1, 2, 3], &[1, 2, 3], false).0, vec![false; 3]);
        let (ca, cb) = diff_exact(&[0, 1, 2, 0, 1, 1, 0], &[2, 1, 0, 1, 0, 2]);
        assert_eq!(lcs::cost(&ca, &cb), 5);
    }

    #[test]
    fn minimal_matches_lcs_and_greedy() {
        let mut seed = 0x1234_5678_9abc_def1;
        for round in 0..3000 {
            let alpha = [2, 3, 5, 20][round % 4];
            let (a, b) = random_pair(&mut seed, alpha, 60);
            let best = lcs::min_edit_cost(&a, &b);
            let (ca, cb) = diff_exact(&a, &b);
            assert!(lcs::is_valid(&a, &b, &ca, &cb), "{a:?} {b:?}");
            assert_eq!(lcs::cost(&ca, &cb), best, "{a:?} {b:?}");
            let (ga, gb) = diff(&a, &b, true);
            assert!(lcs::is_valid(&a, &b, &ga, &gb));
            assert!(lcs::cost(&ga, &gb) >= best);
            let (ga, gb) = greedy(&a, &b);
            assert!(lcs::is_valid(&a, &b, &ga, &gb), "greedy {a:?} {b:?}");
            assert_eq!(lcs::cost(&ga, &gb), best);
            // without --minimal the discards may cost a little, never validity
            let (da, db) = diff(&a, &b, false);
            assert!(lcs::is_valid(&a, &b, &da, &db));
            assert!(lcs::cost(&da, &db) >= best);
        }
    }

    #[test]
    fn heuristics_fire_on_big_different_inputs() {
        let mut seed = 99;
        let a: Vec<u32> = (0..6000).map(|_| (rng(&mut seed) % 50) as u32).collect();
        let b: Vec<u32> = (0..6000).map(|_| (rng(&mut seed) % 50) as u32).collect();
        let ((ca, cb), st) = diff_stats(&a, &b, false, true);
        assert!(lcs::is_valid(&a, &b, &ca, &cb));
        assert!(st.heuristic_splits > 0, "{st:?}");
        let ((ma, mb), st2) = diff_stats(&a, &b, true, false);
        assert!(lcs::is_valid(&a, &b, &ma, &mb));
        assert_eq!(st2.heuristic_splits, 0);
        assert!(lcs::cost(&ma, &mb) <= lcs::cost(&ca, &cb));
        assert_eq!(lcs::cost(&ma, &mb), lcs::min_edit_cost(&a, &b));
    }

    #[test]
    fn snake_heuristic_keeps_long_runs() {
        // two very different files that share long identical stretches
        let mut seed = 7;
        let mut a = Vec::new();
        let mut b = Vec::new();
        for block in 0..40u32 {
            for _ in 0..30 {
                a.push(1000 + (rng(&mut seed) % 40) as u32);
                b.push(1000 + (rng(&mut seed) % 40) as u32);
            }
            for i in 0..25 {
                a.push(block * 100 + i);
                b.push(block * 100 + i);
            }
        }
        let ((ca, cb), st) = diff_stats(&a, &b, false, true);
        assert!(lcs::is_valid(&a, &b, &ca, &cb));
        assert!(st.heuristic_splits > 0, "{st:?}");
        let best = lcs::min_edit_cost(&a, &b);
        let got = lcs::cost(&ca, &cb);
        // the heuristics trade a longer script for time
        assert!(got >= best && got < 2 * best, "{got} {best}");
    }

    #[test]
    fn discards_lines_with_no_match() {
        let a = [1, 2, 3, 4, 5];
        let b = [1, 9, 3, 8, 5];
        let ((ca, cb), st) = diff_stats(&a, &b, false, true);
        assert_eq!(ca, vec![false, true, false, true, false]);
        assert_eq!(cb, vec![false, true, false, true, false]);
        assert_eq!(st.discarded, 4);
    }
}
