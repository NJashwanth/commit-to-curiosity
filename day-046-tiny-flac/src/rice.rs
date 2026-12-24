//! Partitioned Rice coding of residuals: libFLAC's estimate-driven choice of
//! partition order and parameters, an exact search, and the bit writer.

use crate::bits::BitWriter;

/// The entropy coding chosen for one residual.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rice {
    pub order: u32,
    /// One parameter per partition; `None` means escaped to raw bits.
    pub params: Vec<u32>,
    /// Raw bits per escaped partition (0 = not escaped).
    pub raw: Vec<u32>,
    /// Estimated (libFLAC) or exact size in bits, partition headers included.
    pub bits: u64,
}

/// Highest partition order allowed: limited by `limit`, by how often the
/// block size halves evenly, and by the predictor order fitting partition 0.
pub fn max_partition_order(limit: u32, blocksize: usize, pred_order: usize) -> u32 {
    let mut m = 0u32;
    let mut b = blocksize;
    while b & 1 == 0 && b > 0 && m < 15 {
        m += 1;
        b >>= 1;
    }
    let mut m = m.min(limit);
    while m > 0 && (blocksize >> m) <= pred_order {
        m -= 1;
    }
    m
}

/// Sum of |residual| per partition at `order`.
fn partition_sums(res: &[i64], blocksize: usize, pred_order: usize, order: u32) -> Vec<u64> {
    let parts = 1usize << order;
    let per = blocksize >> order;
    let mut sums = Vec::with_capacity(parts);
    let mut i = 0;
    for p in 0..parts {
        let n = if p == 0 { per - pred_order } else { per };
        sums.push(res[i..i + n].iter().map(|v| v.unsigned_abs()).sum());
        i += n;
    }
    sums
}

fn ilog2(v: u64) -> u32 {
    63 - v.leading_zeros()
}

/// libFLAC's estimate of one partition's size with parameter k.
fn estimate_bits(k: u32, n: u64, sum: u64) -> u64 {
    let body = if k > 0 { sum >> (k - 1) } else { sum << 1 };
    (4 + (1 + k as u64) * n + body).saturating_sub(n >> 1).min(u32::MAX as u64)
}

/// libFLAC's parameter guess from the partition's magnitude sum.
fn guess_param(sum: u64, n: u64, limit: u32) -> u32 {
    let div = 0x40000 / n;
    let k = if sum < 2 || ((sum - 1) * div) >> 18 == 0 { 0 } else { ilog2(((sum - 1) * div) >> 18) + 1 };
    k.min(limit - 1)
}

/// Choose partition order and parameters the way libFLAC 1.4 does: guess a
/// parameter from each partition's mean magnitude, score every order from
/// max down to min with the estimate, and keep the first smallest.
pub fn choose_libflac(res: &[i64], blocksize: usize, pred_order: usize, limit: u32, min_order: u32, max_order: u32) -> Rice {
    let max_order = max_partition_order(max_order, blocksize, pred_order);
    let min_order = min_order.min(max_order);
    // Sums at the finest order, then merged pairwise for coarser ones.
    let mut sums = partition_sums(res, blocksize, pred_order, max_order);
    let mut best: Option<Rice> = None;
    let mut order = max_order;
    loop {
        let per = (blocksize >> order) as u64;
        let mut bits = 6u64;
        let mut params = Vec::with_capacity(sums.len());
        for (p, &s) in sums.iter().enumerate() {
            let n = if p == 0 { per - pred_order as u64 } else { per };
            let k = guess_param(s, n, limit);
            bits += estimate_bits(k, n, s);
            params.push(k);
        }
        let bits = bits.min(u32::MAX as u64);
        if best.as_ref().is_none_or(|b| bits < b.bits) {
            best = Some(Rice { order, raw: vec![0; params.len()], params, bits });
        }
        if order == min_order {
            break;
        }
        sums = sums.chunks(2).map(|c| c[0] + c[1]).collect();
        order -= 1;
    }
    best.unwrap()
}

/// Exact size of a partition coded with parameter k.
fn exact_bits(part: &[i64], k: u32) -> u64 {
    part.iter()
        .map(|&v| {
            let u = ((v << 1) ^ (v >> 63)) as u64;
            (u >> k) + 1 + k as u64
        })
        .sum()
}

/// An exact search: for every order, every partition's best parameter (by
/// true size, escapes included), and the cheapest order overall.
pub fn choose_exact(res: &[i64], blocksize: usize, pred_order: usize, limit: u32, min_order: u32, max_order: u32, escapes: bool) -> Rice {
    let max_order = max_partition_order(max_order, blocksize, pred_order);
    let min_order = min_order.min(max_order);
    let pbits = if limit > 15 { 5 } else { 4 };
    let mut best: Option<Rice> = None;
    for order in (min_order..=max_order).rev() {
        let parts = 1usize << order;
        let per = blocksize >> order;
        let mut i = 0;
        let mut bits = 6u64;
        let mut params = Vec::with_capacity(parts);
        let mut raws = Vec::with_capacity(parts);
        for p in 0..parts {
            let n = if p == 0 { per - pred_order } else { per };
            let part = &res[i..i + n];
            i += n;
            let sum: u64 = part.iter().map(|v| v.unsigned_abs()).sum();
            let g = guess_param(sum, n.max(1) as u64, limit);
            let mut bk = g;
            let mut bb = exact_bits(part, g);
            for k in [g.saturating_sub(1), g + 1, g.saturating_sub(2), g + 2] {
                if k < limit {
                    let b = exact_bits(part, k);
                    if b < bb {
                        bb = b;
                        bk = k;
                    }
                }
            }
            let mut raw = 0;
            if escapes {
                let need = part.iter().map(|&v| if v >= 0 { 65 - v.leading_zeros() } else { 65 - (!v).leading_zeros() }).max().unwrap_or(0);
                let need = need.min(32);
                let eb = 5 + need as u64 * n as u64;
                if eb < bb && need < 32 {
                    bb = eb;
                    raw = need.max(1);
                    bk = 0;
                }
            }
            bits += pbits + bb;
            params.push(bk);
            raws.push(raw);
        }
        if best.as_ref().is_none_or(|b| bits < b.bits) {
            best = Some(Rice { order, params, raw: raws, bits });
        }
    }
    best.unwrap()
}

/// Write the residual section of a subframe.
pub fn write(w: &mut BitWriter, res: &[i64], blocksize: usize, pred_order: usize, rice: &Rice) {
    let rice2 = rice.params.iter().zip(&rice.raw).any(|(&k, &r)| r == 0 && k >= 15);
    let (pbits, escape) = if rice2 { (5, 31) } else { (4, 15) };
    w.write(rice2 as u32, 2);
    w.write(rice.order, 4);
    let per = blocksize >> rice.order;
    let mut i = 0;
    for (p, &k) in rice.params.iter().enumerate() {
        let n = if p == 0 { per - pred_order } else { per };
        let part = &res[i..i + n];
        i += n;
        if rice.raw[p] > 0 {
            w.write(escape, pbits);
            w.write(rice.raw[p], 5);
            for &v in part {
                w.write_signed(v, rice.raw[p]);
            }
        } else {
            w.write(k, pbits);
            for &v in part {
                w.write_rice(v as i32, k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn partition_limits() {
        assert_eq!(max_partition_order(8, 4096, 0), 8);
        assert_eq!(max_partition_order(8, 1152, 0), 7);
        assert_eq!(max_partition_order(3, 1151, 0), 0);
        assert_eq!(max_partition_order(8, 64, 8), 2);
        assert_eq!(max_partition_order(8, 16, 16), 0);
    }

    #[test]
    fn exact_is_exact_and_no_worse() {
        let res: Vec<i64> = (0..4096i64).map(|i| ((i * 7919) % 97 - 48) * if i > 2000 { 40 } else { 1 }).collect();
        for escapes in [false, true] {
            let e = choose_exact(&res, 4096, 0, 15, 0, 6, escapes);
            let l = choose_libflac(&res, 4096, 0, 15, 0, 6);
            let mut w = BitWriter::new();
            write(&mut w, &res, 4096, 0, &e);
            assert_eq!(w.bit_len(), e.bits);
            let mut w2 = BitWriter::new();
            write(&mut w2, &res, 4096, 0, &l);
            assert!(e.bits <= w2.bit_len());
        }
        // Escapes pay off for a partition of constant huge values.
        let flat = vec![12345i64; 256];
        let e = choose_exact(&flat, 256, 0, 15, 0, 0, true);
        assert!(e.raw[0] > 0);
        let mut w = BitWriter::new();
        write(&mut w, &flat, 256, 0, &e);
        let b = w.into_bytes();
        let mut r = BitReader::new(&b);
        assert_eq!(r.read(2).unwrap(), 0);
        assert_eq!(r.read(4).unwrap(), 0);
        assert_eq!(r.read(4).unwrap(), 15);
    }
}
