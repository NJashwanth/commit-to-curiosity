//! Match finders. All of them work on one buffer that holds the dictionary
//! content (if any) followed by the input, and produce sequences (literal
//! run, match length, actual offset) for one block at a time.

use crate::tables::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seq {
    pub ll: u32,
    pub ml: u32,
    pub off: u32,
}

/// The offset value a sequence is coded with (1..3 are repeat codes) and the
/// repeat offsets after it, exactly as the decoder will compute them.
#[inline]
pub fn offset_value(off: u32, ll: u32, reps: &mut [u32; 3]) -> u32 {
    let ov = if ll > 0 {
        if off == reps[0] {
            1
        } else if off == reps[1] {
            2
        } else if off == reps[2] {
            3
        } else {
            off + 3
        }
    } else if off == reps[1] {
        1
    } else if off == reps[2] {
        2
    } else if reps[0] > 1 && off == reps[0] - 1 {
        3
    } else {
        off + 3
    };
    if ov > 3 {
        reps[2] = reps[1];
        reps[1] = reps[0];
        reps[0] = off;
    } else {
        let idx = (ov - 1) as usize + usize::from(ll == 0);
        if idx != 0 {
            if idx != 1 {
                reps[2] = reps[1];
            }
            reps[1] = reps[0];
            reps[0] = off;
        }
    }
    ov
}

#[inline]
fn r64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline]
fn r32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

#[inline]
fn hash(v: u64, mls: u32, bits: u32) -> usize {
    ((v << (64 - 8 * mls)).wrapping_mul(0xCF1B_BCDC_B7A5_6463) >> (64 - bits)) as usize
}

/// Length of the common run at `a` and `c` (c < a), not passing `limit`.
#[inline]
pub fn match_len(b: &[u8], a: usize, c: usize, limit: usize) -> usize {
    let mut n = 0;
    while a + n + 8 <= limit {
        let x = r64(b, a + n) ^ r64(b, c + n);
        if x != 0 {
            return n + (x.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    while a + n < limit && b[a + n] == b[c + n] {
        n += 1;
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Fast,
    Lazy,
    Opt,
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub strategy: Strategy,
    pub window_log: u32,
    pub hash_log: u32,
    pub chain_log: u32,
    pub mls: u32,
    pub depth: u32,
    pub lazy: u32,
    /// Fast: skip step growth; Opt: length that is taken without a search.
    pub target: u32,
    pub passes: u32,
}

/// Parameters for levels -7..=22, loosely shaped like zstd's own table.
pub fn level_params(level: i32) -> Params {
    use Strategy::*;
    let p = |strategy, window_log, hash_log, chain_log, mls, depth, lazy, target, passes| Params {
        strategy,
        window_log,
        hash_log,
        chain_log,
        mls,
        depth,
        lazy,
        target,
        passes,
    };
    match level.clamp(-7, 22) {
        l if l < 1 => p(Fast, 19, 16, 0, 6, 0, 0, (1 - l) as u32, 0),
        1 => p(Fast, 19, 17, 0, 6, 0, 0, 1, 0),
        2 => p(Lazy, 20, 17, 16, 6, 2, 0, 0, 0),
        3 => p(Lazy, 21, 17, 16, 5, 6, 1, 0, 0),
        4 => p(Lazy, 21, 18, 17, 5, 8, 1, 0, 0),
        5 => p(Lazy, 21, 18, 17, 5, 16, 1, 0, 0),
        6 => p(Lazy, 22, 19, 18, 5, 16, 2, 0, 0),
        7 => p(Lazy, 22, 19, 19, 5, 24, 2, 0, 0),
        8 => p(Lazy, 22, 19, 19, 5, 48, 2, 0, 0),
        9 => p(Lazy, 22, 20, 20, 5, 96, 2, 0, 0),
        10 => p(Lazy, 23, 20, 21, 5, 128, 2, 0, 0),
        11 => p(Lazy, 23, 21, 22, 4, 192, 2, 0, 0),
        12 => p(Lazy, 23, 21, 22, 4, 256, 2, 0, 0),
        13 => p(Opt, 23, 20, 21, 4, 16, 0, 64, 1),
        14 => p(Opt, 23, 21, 22, 4, 32, 0, 96, 1),
        15 => p(Opt, 23, 21, 22, 4, 48, 0, 128, 1),
        16 => p(Opt, 23, 21, 22, 4, 64, 0, 192, 2),
        17 => p(Opt, 23, 22, 23, 4, 128, 0, 256, 2),
        18 => p(Opt, 23, 22, 23, 4, 256, 0, 512, 2),
        19 => p(Opt, 23, 22, 23, 4, 512, 0, 999, 3),
        20 => p(Opt, 25, 23, 24, 4, 512, 0, 999, 3),
        21 => p(Opt, 26, 23, 24, 4, 1024, 0, 999, 3),
        _ => p(Opt, 27, 24, 24, 4, 2048, 0, 999, 3),
    }
}

/// Literal and code statistics, turned into prices for the optimal parser.
#[derive(Clone)]
pub struct Prices {
    lit: Vec<i32>,
    of: Vec<i32>,
    /// Price of every literal length and match length, extra bits included.
    ll_len: Vec<i32>,
    ml_len: Vec<i32>,
}

const PRICED_LEN: usize = 131_075;

const SCALE: f64 = 16.0;

fn price_table(freq: &[u32]) -> Vec<i32> {
    let total: f64 = freq.iter().map(|&f| f as f64 + 0.5).sum();
    freq.iter()
        .map(|&f| (SCALE * (total / (f as f64 + 0.5)).log2()) as i32)
        .collect()
}

impl Prices {
    pub fn from_seqs(lits: &[u8], seqs: &[Seq], reps: [u32; 3]) -> Prices {
        let mut lf = vec![0u32; 256];
        for &b in lits {
            lf[b as usize] += 1;
        }
        let (mut llf, mut mlf, mut off) = (vec![0u32; 36], vec![0u32; 53], vec![0u32; 32]);
        let mut r = reps;
        for s in seqs {
            llf[ll_code(s.ll)] += 1;
            mlf[ml_code(s.ml)] += 1;
            off[of_code(offset_value(s.off, s.ll, &mut r))] += 1;
        }
        let (llp, mlp) = (price_table(&llf), price_table(&mlf));
        let ll_len = (0..PRICED_LEN as u32)
            .map(|l| {
                let c = ll_code(l.min(131_071));
                llp[c] + LL_CODES[c].1 as i32 * SCALE as i32
            })
            .collect();
        let ml_len = (0..PRICED_LEN as u32)
            .map(|l| {
                let c = ml_code(l.clamp(3, 131_074));
                mlp[c] + ML_CODES[c].1 as i32 * SCALE as i32
            })
            .collect();
        Prices {
            lit: price_table(&lf),
            of: price_table(&off),
            ll_len,
            ml_len,
        }
    }

    #[inline]
    fn ll(&self, ll: u32) -> i32 {
        self.ll_len[(ll as usize).min(PRICED_LEN - 1)]
    }

    #[inline]
    fn ml(&self, ml: u32) -> i32 {
        self.ml_len[ml as usize]
    }

    #[inline]
    fn of(&self, ov: u32) -> i32 {
        let c = of_code(ov);
        self.of[c] + c as i32 * SCALE as i32
    }
}

pub struct Matcher {
    pub params: Params,
    window: usize,
    head: Vec<u32>,
    chain: Vec<u32>,
    cmask: usize,
    next: usize,
    /// Repeat offsets as the decoder will see them (reset by the encoder).
    pub reps: [u32; 3],
    prices: Option<Prices>,
    cands: Vec<(u32, u32)>,
}

impl Matcher {
    pub fn new(params: Params, input_len: usize) -> Matcher {
        // no need for tables larger than the input
        let fit = (usize::BITS - input_len.max(64).leading_zeros()) + 1;
        let hash_log = params.hash_log.min(fit.max(10));
        let chain_log = params.chain_log.min(fit.max(10));
        let chain_len: usize = if params.strategy == Strategy::Fast {
            0
        } else {
            1 << chain_log
        };
        // the binary tree keeps two links per position
        let links = if params.strategy == Strategy::Opt {
            2 * chain_len
        } else {
            chain_len
        };
        Matcher {
            params: Params {
                hash_log,
                chain_log,
                ..params
            },
            window: 1 << params.window_log,
            head: vec![0; 1 << hash_log],
            chain: vec![0; links],
            cmask: chain_len.wrapping_sub(1),
            next: 0,
            reps: [1, 4, 8],
            prices: None,
            cands: Vec::new(),
        }
    }

    #[inline]
    fn hash_at(&self, b: &[u8], i: usize) -> usize {
        hash(r64(b, i), self.params.mls, self.params.hash_log)
    }

    /// Index positions up to `target` (dictionary content, or skipped bytes).
    pub fn insert_upto(&mut self, b: &[u8], target: usize) {
        let end = target.min(b.len().saturating_sub(8));
        while self.next < end {
            if self.params.strategy == Strategy::Opt {
                let cut = self.params.depth.min(32);
                self.bt(b, self.next, usize::MAX, cut, false);
                self.next += 1;
                continue;
            }
            let h = self.hash_at(b, self.next);
            if self.params.strategy != Strategy::Fast {
                self.chain[self.next & self.cmask] = self.head[h];
            }
            self.head[h] = self.next as u32 + 1;
            self.next += 1;
        }
        self.next = self.next.max(target.min(b.len().saturating_sub(8)));
    }

    /// Find sequences for `b[start..end]`; literal bytes go to `lits`.
    pub fn block(
        &mut self,
        b: &[u8],
        start: usize,
        end: usize,
        seqs: &mut Vec<Seq>,
        lits: &mut Vec<u8>,
    ) {
        seqs.clear();
        lits.clear();
        match self.params.strategy {
            Strategy::Fast => self.fast(b, start, end, seqs),
            Strategy::Lazy => self.lazy(b, start, end, seqs),
            Strategy::Opt => self.opt(b, start, end, seqs),
        }
        let mut p = start;
        for s in seqs.iter() {
            lits.extend_from_slice(&b[p..p + s.ll as usize]);
            p += (s.ll + s.ml) as usize;
        }
        lits.extend_from_slice(&b[p..end]);
    }

    #[inline]
    fn rep_match(&self, b: &[u8], ip: usize, off: u32, lowest: usize, end: usize) -> usize {
        let off = off as usize;
        if off == 0 || ip < off || ip - off < lowest || ip + 4 > end {
            return 0;
        }
        if r32(b, ip) != r32(b, ip - off) {
            return 0;
        }
        match_len(b, ip, ip - off, end)
    }

    fn emit(&mut self, seqs: &mut Vec<Seq>, ll: usize, ml: usize, off: usize) {
        let s = Seq {
            ll: ll as u32,
            ml: ml as u32,
            off: off as u32,
        };
        offset_value(s.off, s.ll, &mut self.reps);
        seqs.push(s);
    }

    fn fast(&mut self, b: &[u8], start: usize, end: usize, seqs: &mut Vec<Seq>) {
        let ilimit = end.saturating_sub(8).min(b.len().saturating_sub(8));
        let mut ip = start;
        let mut anchor = start;
        let accel = self.params.target.max(1) as usize;
        while ip < ilimit {
            let lowest = ip.saturating_sub(self.window);
            let rep = self.reps[0];
            let rl = self.rep_match(b, ip + 1, rep, lowest, end);
            let h = self.hash_at(b, ip);
            let cand = self.head[h] as usize;
            self.head[h] = ip as u32 + 1;
            if rl >= 4 {
                let ml = rl;
                self.emit(seqs, ip + 1 - anchor, ml, rep as usize);
                ip += 1 + ml;
                anchor = ip;
            } else if cand > 0 && cand - 1 >= lowest && r32(b, cand - 1) == r32(b, ip) {
                let mut c = cand - 1;
                let mut ml = match_len(b, ip, c, end);
                while ip > anchor && c > lowest && b[ip - 1] == b[c - 1] {
                    ip -= 1;
                    c -= 1;
                    ml += 1;
                }
                self.emit(seqs, ip - anchor, ml, ip - c);
                ip += ml;
                anchor = ip;
            } else {
                ip += accel + ((ip - anchor) >> 6);
                continue;
            }
            // index a couple of positions inside the match
            if ip - 2 < ilimit && ip >= 2 {
                let h = self.hash_at(b, ip - 2);
                self.head[h] = (ip - 2) as u32 + 1;
            }
        }
    }

    /// Best hash-chain match at ip (length, offset); length 0 if none.
    fn search(&mut self, b: &[u8], ip: usize, end: usize, lowest: usize) -> (usize, usize) {
        self.insert_upto(b, ip);
        let h = self.hash_at(b, ip);
        let mut cand = self.head[h] as usize;
        let (mut best, mut best_off) = (3usize, 0usize);
        let chain_low = ip.saturating_sub(self.cmask);
        for _ in 0..self.params.depth {
            if cand == 0 {
                break;
            }
            let c = cand - 1;
            if c < lowest || c < chain_low {
                break;
            }
            if ip + best < end && b[c + best] == b[ip + best] {
                let l = match_len(b, ip, c, end);
                if l > best {
                    best = l;
                    best_off = ip - c;
                    if ip + l == end {
                        break;
                    }
                }
            }
            cand = self.chain[c & self.cmask] as usize;
        }
        if best_off == 0 {
            (0, 0)
        } else {
            (best, best_off)
        }
    }

    fn lazy(&mut self, b: &[u8], start: usize, end: usize, seqs: &mut Vec<Seq>) {
        let ilimit = end.saturating_sub(8).min(b.len().saturating_sub(8));
        let mut ip = start;
        let mut anchor = start;
        let gain = |ml: usize, off: usize, bonus: i64| {
            ml as i64 * 4 - (64 - (off as u64 + 1).leading_zeros()) as i64 + bonus
        };
        while ip < ilimit {
            let lowest = ip.saturating_sub(self.window);
            let (mut ml, mut off, mut st) = (0usize, 0usize, ip);
            let rl = self.rep_match(b, ip + 1, self.reps[0], lowest, end);
            if rl >= 4 {
                ml = rl;
                off = self.reps[0] as usize;
                st = ip + 1;
            }
            let (l2, o2) = self.search(b, ip, end, lowest);
            if l2 > ml && gain(l2, o2, 0) > gain(ml, off, 0) {
                ml = l2;
                off = o2;
                st = ip;
            }
            if ml < 4 {
                ip += 1 + ((ip - anchor) >> 8);
                continue;
            }
            for _ in 0..self.params.lazy {
                let p = st + 1;
                if p >= ilimit {
                    break;
                }
                let lowest = p.saturating_sub(self.window);
                let mut better = false;
                let rl = self.rep_match(b, p, self.reps[0], lowest, end);
                if rl >= 4 && gain(rl, 1, 3) > gain(ml, off, 4) {
                    ml = rl;
                    off = self.reps[0] as usize;
                    st = p;
                    better = true;
                }
                let (l2, o2) = self.search(b, p, end, lowest);
                if l2 >= 4 && gain(l2, o2, 0) > gain(ml, off, 4) {
                    ml = l2;
                    off = o2;
                    st = p;
                    better = true;
                }
                if !better {
                    break;
                }
            }
            let lowest = st.saturating_sub(self.window);
            while st > anchor && st - off > lowest && b[st - 1] == b[st - off - 1] {
                st -= 1;
                ml += 1;
            }
            self.emit(seqs, st - anchor, ml, off);
            ip = st + ml;
            anchor = ip;
            // a following match on the second repeat offset costs almost nothing
            while ip < ilimit {
                let r1 = self.reps[1];
                let l = self.rep_match(b, ip, r1, ip.saturating_sub(self.window), end);
                if l < 4 {
                    break;
                }
                self.emit(seqs, 0, l, r1 as usize);
                ip += l;
                anchor = ip;
            }
        }
        self.insert_upto(b, ip.min(ilimit));
    }

    /// Insert `pos` into the binary tree of its hash bucket (the suffix tree
    /// LZMA's bt4 and zstd's btopt keep), and when `collect` is set record
    /// every match that is longer than the ones before it.
    fn bt(&mut self, b: &[u8], pos: usize, end: usize, mut cut: u32, collect: bool) {
        let h = hash(r64(b, pos), 4, self.params.hash_log);
        let mut cur = self.head[h] as usize;
        self.head[h] = pos as u32 + 1;
        let size = self.cmask + 1;
        let max_delta = size.min(self.window);
        let ci = pos & self.cmask;
        let (mut p0, mut p1) = (2 * ci + 1, 2 * ci);
        let (mut len0, mut len1) = (0usize, 0usize);
        let lim = (b.len() - pos).min(self.params.target.max(64) as usize + 64);
        let mut best = 3usize;
        loop {
            if cur == 0 || cut == 0 || pos - (cur - 1) >= max_delta {
                self.chain[p0] = 0;
                self.chain[p1] = 0;
                return;
            }
            cut -= 1;
            let c = cur - 1;
            let pair = 2 * (c & self.cmask);
            let mut len = len0.min(len1);
            len += match_len(b, pos + len, c + len, pos + lim);
            if collect && len > best {
                best = len;
                let clipped = len.min(end - pos);
                if self
                    .cands
                    .last()
                    .is_none_or(|&(l, _)| (l as usize) < clipped)
                    && clipped >= 4
                {
                    self.cands.push((clipped as u32, (pos - c) as u32));
                }
            }
            if len == lim {
                self.chain[p1] = self.chain[pair];
                self.chain[p0] = self.chain[pair + 1];
                return;
            }
            if b[c + len] < b[pos + len] {
                self.chain[p1] = cur as u32;
                p1 = pair + 1;
                cur = self.chain[p1] as usize;
                len1 = len;
            } else {
                self.chain[p0] = cur as u32;
                p0 = pair;
                cur = self.chain[p0] as usize;
                len0 = len;
            }
        }
    }

    fn opt(&mut self, b: &[u8], start: usize, end: usize, seqs: &mut Vec<Seq>) {
        // first prices: from the last block, or from a lazy parse of this one
        let reps0 = self.reps;
        if self.prices.is_none() {
            // a quick lazy parse with its own tables, only for statistics
            let mut q = level_params(6);
            q.window_log = self.params.window_log;
            let mut m = Matcher::new(q, end - start);
            m.reps = reps0;
            let (mut tmp, mut l) = (Vec::new(), Vec::new());
            m.insert_upto(b, start);
            m.block(b, start, end, &mut tmp, &mut l);
            self.prices = Some(Prices::from_seqs(&l, &tmp, reps0));
        }
        // gather candidate matches once, then run the parse with refined prices
        let n = end - start;
        let ilimit = end.saturating_sub(8).min(b.len().saturating_sub(8));
        // candidate matches of position i are flat[at[i]..at[i + 1]]
        let mut flat: Vec<(u32, u32)> = Vec::with_capacity(n);
        let mut at: Vec<u32> = vec![0; n + 1];
        self.insert_upto(b, start);
        let mut i = start;
        while i < ilimit {
            self.cands.clear();
            self.bt(b, i, end, self.params.depth, true);
            self.next = i + 1;
            at[i - start] = flat.len() as u32;
            flat.extend_from_slice(&self.cands);
            at[i - start + 1] = flat.len() as u32;
            i += 1;
        }
        for k in (i.min(end) - start)..=n {
            at[k] = flat.len() as u32;
        }
        self.insert_upto(b, ilimit);
        let passes = self.params.passes.max(1);
        let mut result = Vec::new();
        for _ in 0..passes {
            result.clear();
            self.parse(b, start, end, reps0, &flat, &at, &mut result);
            let mut l = Vec::new();
            let mut q = start;
            for s in &result {
                l.extend_from_slice(&b[q..q + s.ll as usize]);
                q += (s.ll + s.ml) as usize;
            }
            l.extend_from_slice(&b[q..end]);
            self.prices = Some(Prices::from_seqs(&l, &result, reps0));
        }
        self.reps = reps0;
        for s in result {
            self.emit(seqs, s.ll as usize, s.ml as usize, s.off as usize);
        }
    }

    fn parse(
        &self,
        b: &[u8],
        start: usize,
        end: usize,
        reps0: [u32; 3],
        flat: &[(u32, u32)],
        at: &[u32],
        out: &mut Vec<Seq>,
    ) {
        #[derive(Clone, Copy)]
        struct Node {
            price: i64,
            litlen: u32,
            reps: [u32; 3],
            prev: u32,
            ml: u32,
            off: u32,
        }
        let pr = self.prices.as_ref().unwrap();
        let n = end - start;
        let inf = i64::MAX / 4;
        let mut nodes = vec![
            Node {
                price: inf,
                litlen: 0,
                reps: [0; 3],
                prev: 0,
                ml: 0,
                off: 0
            };
            n + 1
        ];
        nodes[0] = Node {
            price: pr.ll(0) as i64,
            litlen: 0,
            reps: reps0,
            prev: 0,
            ml: 0,
            off: 0,
        };
        let ilimit = end.saturating_sub(8).min(b.len().saturating_sub(8));
        let mut skip_to = 0usize;
        for i in 0..n {
            let nd = nodes[i];
            if nd.price >= inf {
                continue;
            }
            let pos = start + i;
            // a literal
            let lp = nd.price
                + (pr.lit[b[pos] as usize] + pr.ll(nd.litlen + 1) - pr.ll(nd.litlen)) as i64;
            if lp < nodes[i + 1].price {
                nodes[i + 1] = Node {
                    price: lp,
                    litlen: nd.litlen + 1,
                    reps: nd.reps,
                    prev: i as u32,
                    ml: 0,
                    off: 0,
                };
            }
            if i < skip_to || pos >= ilimit {
                continue;
            }
            let lowest = pos.saturating_sub(self.window);
            let relax = |l: usize, off: u32, nodes: &mut Vec<Node>| {
                let mut reps = nd.reps;
                let ov = offset_value(off, nd.litlen, &mut reps);
                let base = nd.price + (pr.of(ov) + pr.ll(0)) as i64;
                let p = base + pr.ml(l as u32) as i64;
                let t = i + l;
                if p < nodes[t].price {
                    nodes[t] = Node {
                        price: p,
                        litlen: 0,
                        reps,
                        prev: i as u32,
                        ml: l as u32,
                        off,
                    };
                }
            };
            // repeat offsets and chain matches, merged by length: each length is
            // priced once, with the first (cheapest-offset) match that reaches it
            let rep_offs = if nd.litlen > 0 {
                [nd.reps[0], nd.reps[1], nd.reps[2]]
            } else {
                [nd.reps[1], nd.reps[2], nd.reps[0].saturating_sub(1)]
            };
            let mut list: [(u32, u32); 3] = [(0, 0); 3];
            for (k, &ro) in rep_offs.iter().enumerate() {
                list[k] = (self.rep_match(b, pos, ro, lowest, end) as u32, ro);
            }
            let mut covered = 2usize;
            let mut longest = 0usize;
            let take = |l: usize, off: u32, nodes: &mut Vec<Node>, covered: &mut usize| {
                if l <= *covered {
                    return;
                }
                for k in (*covered + 1)..=l.min(64) {
                    relax(k, off, nodes);
                }
                if l > 64 {
                    relax(l, off, nodes);
                }
                *covered = l;
            };
            let mut reps_sorted = list;
            reps_sorted.sort_by(|a, b| b.0.cmp(&a.0));
            // the longest repeat first claims its lengths
            for &(rl, ro) in &reps_sorted {
                if rl >= 3 {
                    take(rl as usize, ro, &mut nodes, &mut covered);
                    longest = longest.max(rl as usize);
                }
            }
            for &(l, off) in &flat[at[i] as usize..at[i + 1] as usize] {
                take(l as usize, off, &mut nodes, &mut covered);
                longest = longest.max(l as usize);
            }
            if longest >= self.params.target as usize {
                skip_to = i + longest;
            }
        }
        // walk back
        let mut path = Vec::new();
        let mut i = n;
        while i > 0 {
            let nd = nodes[i];
            path.push((nd.prev as usize, nd.ml, nd.off));
            i = nd.prev as usize;
        }
        path.reverse();
        let mut lit = 0u32;
        for (_, ml, off) in path {
            if ml == 0 {
                lit += 1;
            } else {
                out.push(Seq { ll: lit, ml, off });
                lit = 0;
            }
        }
    }
}
