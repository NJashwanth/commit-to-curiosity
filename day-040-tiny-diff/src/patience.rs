//! Patience diff (Bram Cohen), as git's xpatience.c does it.
//!
//! Lines that occur exactly once in each file are anchors. The longest
//! increasing run of anchors (found with patience sorting) is matched, the
//! matches are grown up and down through equal neighbours, and the gaps in
//! between are diffed again the same way, where lines that were not unique
//! in the whole file may now be. A gap with no unique common line falls
//! back to Myers.

use std::collections::HashMap;

const NON_UNIQUE: usize = usize::MAX;

struct Entry {
    line1: usize,
    line2: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

/// Runs over the whole files. `rchg` arrays are marked in place.
pub fn diff(a: &[u32], b: &[u32], minimal: bool) -> (Vec<bool>, Vec<bool>) {
    let mut ca = vec![false; a.len()];
    let mut cb = vec![false; b.len()];
    run(a, b, &mut ca, &mut cb, 1, a.len(), 1, b.len(), minimal);
    (ca, cb)
}

/// Lines are 1-based as in xdiff.
#[allow(clippy::too_many_arguments)]
fn run(a: &[u32], b: &[u32], ca: &mut [bool], cb: &mut [bool], mut line1: usize, count1: usize, mut line2: usize, count2: usize, minimal: bool) {
    if count1 == 0 {
        for _ in 0..count2 {
            cb[line2 - 1] = true;
            line2 += 1;
        }
        return;
    }
    if count2 == 0 {
        for _ in 0..count1 {
            ca[line1 - 1] = true;
            line1 += 1;
        }
        return;
    }

    // fill_hashmap
    let mut entries: Vec<Entry> = Vec::new();
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut has_matches = false;
    for l in line1..line1 + count1 {
        let h = a[l - 1];
        if let Some(&e) = index.get(&h) {
            entries[e].line2 = NON_UNIQUE;
        } else {
            let id = entries.len();
            if id > 0 {
                entries[id - 1].next = Some(id);
            }
            entries.push(Entry { line1: l, line2: 0, previous: if id > 0 { Some(id - 1) } else { None }, next: None });
            index.insert(h, id);
        }
    }
    for l in line2..line2 + count2 {
        if let Some(&e) = index.get(&b[l - 1]) {
            has_matches = true;
            entries[e].line2 = if entries[e].line2 != 0 { NON_UNIQUE } else { l };
        }
    }

    if !has_matches {
        for i in 0..count1 {
            ca[line1 - 1 + i] = true;
        }
        for i in 0..count2 {
            cb[line2 - 1 + i] = true;
        }
        return;
    }

    // find_longest_common_sequence
    let mut sequence: Vec<usize> = Vec::with_capacity(entries.len());
    let mut longest = 0usize;
    let mut e = Some(0);
    while let Some(id) = e {
        let next = entries[id].next;
        let l2 = entries[id].line2;
        if l2 != 0 && l2 != NON_UNIQUE {
            // binary search for the longest run whose last line2 is smaller
            let (mut left, mut right) = (-1i64, longest as i64);
            while left + 1 < right {
                let middle = left + (right - left) / 2;
                if entries[sequence[middle as usize]].line2 > l2 {
                    right = middle;
                } else {
                    left = middle;
                }
            }
            entries[id].previous = if left < 0 { None } else { Some(sequence[left as usize]) };
            let i = (left + 1) as usize;
            if i == sequence.len() {
                sequence.push(id);
            } else {
                sequence[i] = id;
            }
            if i == longest {
                longest += 1;
            }
        }
        e = next;
    }

    if longest == 0 {
        // no common unique lines: ask Myers
        let (sa, sb) = crate::myers::diff(&a[line1 - 1..line1 - 1 + count1], &b[line2 - 1..line2 - 1 + count2], minimal);
        ca[line1 - 1..line1 - 1 + count1].copy_from_slice(&sa);
        cb[line2 - 1..line2 - 1 + count2].copy_from_slice(&sb);
        return;
    }

    // relink the chosen sequence through `next`
    let mut cur = sequence[longest - 1];
    entries[cur].next = None;
    while let Some(p) = entries[cur].previous {
        entries[p].next = Some(cur);
        cur = p;
    }

    // walk_common_sequence
    let end1 = line1 + count1;
    let end2 = line2 + count2;
    let mut first = Some(cur);
    loop {
        let (next1, next2) = match first {
            Some(f) => {
                let (mut n1, mut n2) = (entries[f].line1, entries[f].line2);
                while n1 > line1 && n2 > line2 && a[n1 - 2] == b[n2 - 2] {
                    n1 -= 1;
                    n2 -= 1;
                }
                (n1, n2)
            }
            None => (end1, end2),
        };
        while line1 < next1 && line2 < next2 && a[line1 - 1] == b[line2 - 1] {
            line1 += 1;
            line2 += 1;
        }
        if next1 > line1 || next2 > line2 {
            run(a, b, ca, cb, line1, next1 - line1, line2, next2 - line2, minimal);
        }
        let Some(mut f) = first else { return };
        while let Some(n) = entries[f].next {
            if entries[n].line1 == entries[f].line1 + 1 && entries[n].line2 == entries[f].line2 + 1 {
                f = n;
            } else {
                break;
            }
        }
        line1 = entries[f].line1 + 1;
        line2 = entries[f].line2 + 1;
        first = entries[f].next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcs;

    #[test]
    fn anchors_on_unique_lines() {
        // the classic: patience keeps the unique "fn b" lines matched
        let a = [1, 9, 2, 9, 3];
        let b = [1, 9, 4, 9, 2, 9, 3];
        let (ca, cb) = diff(&a, &b, false);
        assert!(lcs::is_valid(&a, &b, &ca, &cb));
        assert_eq!(lcs::cost(&ca, &cb), 2);
    }

    #[test]
    fn no_common_lines_and_empty_sides() {
        assert_eq!(diff(&[1, 2], &[3], false), (vec![true, true], vec![true]));
        assert_eq!(diff(&[], &[3], false), (vec![], vec![true]));
        assert_eq!(diff(&[3], &[], false), (vec![true], vec![]));
        // only repeated lines in common: falls back to Myers
        let (ca, cb) = diff(&[5, 5, 6], &[5, 5, 7], false);
        assert_eq!((ca, cb), (vec![false, false, true], vec![false, false, true]));
    }

    #[test]
    fn always_valid() {
        let mut seed = 0xfeed_beef_u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..3000 {
            let alpha = 2 + r() % 30;
            let a: Vec<u32> = (0..r() % 40).map(|_| (r() % alpha) as u32).collect();
            let b: Vec<u32> = (0..r() % 40).map(|_| (r() % alpha) as u32).collect();
            let (ca, cb) = diff(&a, &b, false);
            assert!(lcs::is_valid(&a, &b, &ca, &cb), "{a:?} {b:?}");
        }
    }
}
