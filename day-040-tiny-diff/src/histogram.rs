//! Histogram diff, as git's xhistogram.c does it (an idea from JGit).
//!
//! It is patience diff with counting: index every line of A by how often it
//! occurs, then scan B for the matching region whose rarest line is rarest,
//! growing each candidate match as far as the lines stay equal. Split the
//! files around that region and recurse on both sides. Lines that occur
//! more than 64 times are never used as anchors; if only such lines are
//! common, that part falls back to Myers.

const MAX_CHAIN_LENGTH: usize = 64;
const GR_PRIME: u64 = 0x9e37_0001;

/// xdl_hashbits: bits for a table at least `size` long.
pub fn hashbits(size: usize) -> u32 {
    let (mut val, mut bits) = (1usize, 0u32);
    while val < size && bits < 32 {
        val <<= 1;
        bits += 1;
    }
    if bits == 0 { 1 } else { bits }
}

/// XDL_HASHLONG on a 64-bit `unsigned long`.
pub fn hashlong(v: u64, bits: u32) -> usize {
    (v.wrapping_mul(GR_PRIME) >> (64 - bits)) as usize
}

/// The bucket of a line. git's table spreads lines out (it does not give up
/// on files with many distinct lines); class numbers fed straight to
/// XDL_HASHLONG would all land in bucket 0 (a small number
/// times a 32-bit prime never reaches the top bits of 64), and once 64
/// distinct lines share a bucket the search gives up and falls back to
/// Myers. Which bucket a line lands in never changes the answer, only that
/// give-up, so spreading the class number first is enough.
fn bucket(class: u32, bits: u32) -> usize {
    let mut z = (class as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hashlong(z ^ (z >> 31), bits)
}

pub fn diff(a: &[u32], b: &[u32], minimal: bool) -> (Vec<bool>, Vec<bool>) {
    let mut ca = vec![false; a.len()];
    let mut cb = vec![false; b.len()];
    run(a, b, &mut ca, &mut cb, 1, a.len(), 1, b.len(), minimal);
    (ca, cb)
}

#[derive(Clone, Copy, Default)]
struct Region {
    begin1: usize,
    end1: usize,
    begin2: usize,
    end2: usize,
}

struct Record {
    ptr: usize,
    cnt: usize,
    next: usize,
}

const NONE: usize = usize::MAX;

struct Index<'a> {
    a: &'a [u32],
    b: &'a [u32],
    bits: u32,
    /// head of each bucket's chain of records, newest first as xdiff keeps it
    table: Vec<usize>,
    records: Vec<Record>,
    line_map: Vec<usize>,
    next_ptrs: Vec<usize>,
    ptr_shift: usize,
    cnt: usize,
    has_common: bool,
}

impl Index<'_> {
    fn cnt_at(&self, ptr: usize) -> usize {
        self.records[self.line_map[ptr - self.ptr_shift]].cnt
    }
    fn next_ptr(&self, ptr: usize) -> usize {
        self.next_ptrs[ptr - self.ptr_shift]
    }
}

enum Found {
    Lcs(Region),
    Fallback,
}

#[allow(clippy::too_many_arguments)]
fn find_lcs(a: &[u32], b: &[u32], line1: usize, count1: usize, line2: usize, count2: usize) -> Found {
    let bits = hashbits(count1);
    let mut ix = Index {
        a,
        b,
        bits,
        table: vec![NONE; 1 << bits],
        records: Vec::new(),
        line_map: vec![0; count1],
        next_ptrs: vec![0; count1],
        ptr_shift: line1,
        cnt: 0,
        has_common: false,
    };
    // scanA: walk A backwards so every chain points from the first
    // occurrence to the next
    let end1 = line1 + count1 - 1;
    for ptr in (line1..=end1).rev() {
        let h = bucket(a[ptr - 1], bits);
        let mut found = None;
        let mut chain_len = 0;
        let mut r = ix.table[h];
        while r != NONE {
            if a[ix.records[r].ptr - 1] == a[ptr - 1] {
                found = Some(r);
                break;
            }
            r = ix.records[r].next;
            chain_len += 1;
        }
        match found {
            Some(r) => {
                ix.next_ptrs[ptr - line1] = ix.records[r].ptr;
                ix.records[r].ptr = ptr;
                ix.records[r].cnt += 1;
                ix.line_map[ptr - line1] = r;
            }
            None => {
                if chain_len == MAX_CHAIN_LENGTH {
                    // xdiff gives up here; so many distinct lines in one
                    // bucket cannot happen with a table this size
                    return Found::Fallback;
                }
                let r = ix.records.len();
                ix.records.push(Record { ptr, cnt: 1, next: ix.table[h] });
                ix.table[h] = r;
                ix.line_map[ptr - line1] = r;
            }
        }
    }

    ix.cnt = MAX_CHAIN_LENGTH + 1;
    let mut lcs = Region::default();
    let end2 = line2 + count2 - 1;
    let mut b_ptr = line2;
    while b_ptr <= end2 {
        b_ptr = try_lcs(&mut ix, &mut lcs, b_ptr, line1, end1, line2, end2);
    }
    if ix.has_common && MAX_CHAIN_LENGTH < ix.cnt { Found::Fallback } else { Found::Lcs(lcs) }
}

fn try_lcs(ix: &mut Index, lcs: &mut Region, b_ptr: usize, line1: usize, end1: usize, line2: usize, end2: usize) -> usize {
    let (a, b) = (ix.a, ix.b);
    let mut b_next = b_ptr + 1;
    let h = bucket(b[b_ptr - 1], ix.bits);
    let mut next = ix.table[h];
    while next != NONE {
        let r = next;
        next = ix.records[r].next;
        let rec_cnt = ix.records[r].cnt;
        let rec_ptr = ix.records[r].ptr;
        if rec_cnt > ix.cnt {
            if !ix.has_common {
                ix.has_common = a[rec_ptr - 1] == b[b_ptr - 1];
            }
            continue;
        }
        let mut as_ = rec_ptr;
        if a[as_ - 1] != b[b_ptr - 1] {
            continue;
        }
        ix.has_common = true;
        loop {
            let mut np = ix.next_ptr(as_);
            let mut bs = b_ptr;
            let mut ae = as_;
            let mut be = bs;
            let mut rc = rec_cnt;
            while line1 < as_ && line2 < bs && a[as_ - 2] == b[bs - 2] {
                as_ -= 1;
                bs -= 1;
                if 1 < rc {
                    rc = rc.min(ix.cnt_at(as_));
                }
            }
            while ae < end1 && be < end2 && a[ae] == b[be] {
                ae += 1;
                be += 1;
                if 1 < rc {
                    rc = rc.min(ix.cnt_at(ae));
                }
            }
            if b_next <= be {
                b_next = be + 1;
            }
            if lcs.end1 - lcs.begin1 < ae - as_ || rc < ix.cnt {
                *lcs = Region { begin1: as_, end1: ae, begin2: bs, end2: be };
                ix.cnt = rc;
            }
            if np == 0 {
                break;
            }
            let mut stop = false;
            while np <= ae {
                np = ix.next_ptr(np);
                if np == 0 {
                    stop = true;
                    break;
                }
            }
            if stop {
                break;
            }
            as_ = np;
        }
    }
    b_next
}

#[allow(clippy::too_many_arguments)]
fn run(a: &[u32], b: &[u32], ca: &mut [bool], cb: &mut [bool], mut line1: usize, mut count1: usize, mut line2: usize, mut count2: usize, minimal: bool) {
    loop {
        if count1 == 0 && count2 == 0 {
            return;
        }
        if count1 == 0 {
            for i in 0..count2 {
                cb[line2 - 1 + i] = true;
            }
            return;
        }
        if count2 == 0 {
            for i in 0..count1 {
                ca[line1 - 1 + i] = true;
            }
            return;
        }
        match find_lcs(a, b, line1, count1, line2, count2) {
            Found::Fallback => {
                let (sa, sb) = crate::myers::diff(&a[line1 - 1..line1 - 1 + count1], &b[line2 - 1..line2 - 1 + count2], minimal);
                ca[line1 - 1..line1 - 1 + count1].copy_from_slice(&sa);
                cb[line2 - 1..line2 - 1 + count2].copy_from_slice(&sb);
                return;
            }
            Found::Lcs(lcs) => {
                if lcs.begin1 == 0 && lcs.begin2 == 0 {
                    for i in 0..count1 {
                        ca[line1 - 1 + i] = true;
                    }
                    for i in 0..count2 {
                        cb[line2 - 1 + i] = true;
                    }
                    return;
                }
                run(a, b, ca, cb, line1, lcs.begin1 - line1, line2, lcs.begin2 - line2, minimal);
                let last1 = line1 + count1 - 1;
                let last2 = line2 + count2 - 1;
                count1 = last1 - lcs.end1;
                line1 = lcs.end1 + 1;
                count2 = last2 - lcs.end2;
                line2 = lcs.end2 + 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcs;

    #[test]
    fn hash_helpers() {
        assert_eq!(hashbits(0), 1);
        assert_eq!(hashbits(1), 1);
        assert_eq!(hashbits(5), 3);
        assert_eq!(hashbits(1024), 10);
        assert!(hashlong(12345, 10) < 1024);
        assert_eq!(hashlong(0, 7), 0);
        // small class numbers all hash to bucket 0 without the spreading
        assert!((1..1000).all(|v| hashlong(v, 10) == 0));
        let used: std::collections::HashSet<usize> = (0..1000).map(|v| bucket(v, 10)).collect();
        assert!(used.len() > 500);
    }

    #[test]
    fn prefers_rare_lines() {
        // "}" (class 9) is common, the function names are rare
        let a = [1, 9, 2, 9, 3, 9];
        let b = [1, 9, 4, 9, 2, 9, 3, 9];
        let (ca, cb) = diff(&a, &b, false);
        assert!(lcs::is_valid(&a, &b, &ca, &cb));
        assert_eq!(lcs::cost(&ca, &cb), 2);
    }

    #[test]
    fn falls_back_when_only_frequent_lines_match() {
        let mut a = vec![7u32; 70];
        a.push(1);
        let mut b = vec![7u32; 70];
        b.push(2);
        let (ca, cb) = diff(&a, &b, false);
        assert!(lcs::is_valid(&a, &b, &ca, &cb));
        assert_eq!(lcs::cost(&ca, &cb), 2);
        assert_eq!(diff(&[1], &[2], false), (vec![true], vec![true]));
        assert_eq!(diff(&[], &[], false), (vec![], vec![]));
    }

    #[test]
    fn always_valid() {
        let mut seed = 0x0dd_ba11_u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..3000 {
            let alpha = 2 + r() % 30;
            let a: Vec<u32> = (0..r() % 50).map(|_| (r() % alpha) as u32).collect();
            let b: Vec<u32> = (0..r() % 50).map(|_| (r() % alpha) as u32).collect();
            let (ca, cb) = diff(&a, &b, false);
            assert!(lcs::is_valid(&a, &b, &ca, &cb), "{a:?} {b:?}");
        }
    }
}
