//! Huffman coding of literals: tree descriptions (weights, raw or
//! FSE-compressed), canonical code assignment, 1 and 4 stream payloads, and a
//! package-merge encoder that limits codes to 11 bits.

use crate::bits::{highbit, BackReader, BitWriter};
use crate::error::{Error, Result};
use crate::fse;

pub const MAX_BITS: u32 = 11;

/// Decoding table indexed by the next `max_bits` bits of the stream.
#[derive(Clone, Debug)]
pub struct HufDTable {
    pub max_bits: u32,
    pub entries: Vec<(u8, u8)>,
    /// Weight per symbol (0 for absent), kept so the encoder can reuse tables.
    pub weights: Vec<u8>,
}

/// Turn a full weight list (one per symbol) into a decoding table.
pub fn dtable_from_weights(weights: &[u8]) -> Result<HufDTable> {
    let mut total: u32 = 0;
    for &w in weights {
        if w > MAX_BITS as u8 {
            return Err(Error::Corrupt("Huffman weight too large"));
        }
        if w > 0 {
            total += 1 << (w - 1);
        }
    }
    if total == 0 || !total.is_power_of_two() {
        return Err(Error::Corrupt("Huffman weights do not form a code"));
    }
    let max_bits = highbit(total);
    if max_bits > MAX_BITS {
        return Err(Error::Corrupt("Huffman code longer than 11 bits"));
    }
    let mut rank_count = [0u32; 16];
    for &w in weights {
        rank_count[w as usize] += 1;
    }
    let mut rank_start = [0u32; 16];
    let mut next = 0u32;
    for w in 1..=max_bits as usize + 1 {
        rank_start[w] = next;
        next += rank_count[w] << (w - 1);
    }
    let mut entries = vec![(0u8, 0u8); 1 << max_bits];
    for (s, &w) in weights.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let len = 1u32 << (w - 1);
        let start = rank_start[w as usize];
        let nb = (max_bits + 1 - w as u32) as u8;
        for e in &mut entries[start as usize..(start + len) as usize] {
            *e = (s as u8, nb);
        }
        rank_start[w as usize] += len;
    }
    Ok(HufDTable {
        max_bits,
        entries,
        weights: weights.to_vec(),
    })
}

/// Complete a listed weight sequence with the implied last weight.
fn complete_weights(mut w: Vec<u8>) -> Result<Vec<u8>> {
    let mut total: u32 = 0;
    for &x in &w {
        if x > MAX_BITS as u8 {
            return Err(Error::Corrupt("Huffman weight too large"));
        }
        if x > 0 {
            total += 1 << (x - 1);
        }
    }
    if total == 0 {
        return Err(Error::Corrupt("Huffman weights all zero"));
    }
    let max_bits = highbit(total) + 1;
    if max_bits > MAX_BITS {
        return Err(Error::Corrupt("Huffman code longer than 11 bits"));
    }
    let rest = (1u32 << max_bits) - total;
    if !rest.is_power_of_two() {
        return Err(Error::Corrupt("Huffman last weight is not a power of two"));
    }
    w.push((highbit(rest) + 1) as u8);
    if w.len() > 256 {
        return Err(Error::Corrupt("too many Huffman weights"));
    }
    Ok(w)
}

/// Decode the two-state FSE stream of Huffman weights.
pub fn fse_decode_two_states(t: &fse::DTable, data: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut r = BackReader::new(data)?;
    let mut s1 = fse::DState::init(t, &mut r);
    let mut s2 = fse::DState::init(t, &mut r);
    let mut out = Vec::new();
    loop {
        if out.len() + 2 > max_out {
            return Err(Error::Corrupt("too many FSE weights"));
        }
        out.push(s1.symbol(t));
        s1.update(t, &mut r);
        if r.overflowed() {
            out.push(s2.symbol(t));
            break;
        }
        out.push(s2.symbol(t));
        s2.update(t, &mut r);
        if r.overflowed() {
            out.push(s1.symbol(t));
            break;
        }
    }
    Ok(out)
}

/// Read a Huffman tree description; returns the table and bytes consumed.
pub fn read_tree(data: &[u8]) -> Result<(HufDTable, usize)> {
    let &header = data
        .first()
        .ok_or(Error::Truncated("Huffman tree header"))?;
    let (listed, used) = if header < 128 {
        let size = header as usize;
        if size == 0 || data.len() < 1 + size {
            return Err(Error::Truncated("FSE-compressed Huffman weights"));
        }
        let body = &data[1..1 + size];
        let (norm, log, hl) = fse::read_ncount(body, 15, 6)?;
        if hl >= size {
            return Err(Error::Corrupt("Huffman weight stream empty"));
        }
        let t = fse::build_dtable(&norm, log)?;
        (fse_decode_two_states(&t, &body[hl..], 255)?, 1 + size)
    } else {
        let n = header as usize - 127;
        let bytes = n.div_ceil(2);
        if data.len() < 1 + bytes {
            return Err(Error::Truncated("direct Huffman weights"));
        }
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let b = data[1 + i / 2];
            w.push(if i % 2 == 0 { b >> 4 } else { b & 15 });
        }
        (w, 1 + bytes)
    };
    let full = complete_weights(listed)?;
    Ok((dtable_from_weights(&full)?, used))
}

/// Decode one Huffman stream of exactly `n` symbols into `out`.
pub fn decode_stream(t: &HufDTable, data: &[u8], n: usize, out: &mut Vec<u8>) -> Result<()> {
    let mut r = BackReader::new(data)?;
    let mb = t.max_bits;
    out.reserve(n);
    for _ in 0..n {
        let (s, nb) = t.entries[r.peek(mb) as usize];
        r.consume(nb as u32);
        out.push(s);
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("Huffman stream not consumed exactly"));
    }
    Ok(())
}

/// Decode the four-stream layout: a 6-byte jump table, then the streams.
pub fn decode_four(t: &HufDTable, data: &[u8], n: usize, out: &mut Vec<u8>) -> Result<()> {
    if data.len() < 10 {
        return Err(Error::Truncated("four Huffman streams"));
    }
    let s1 = u16::from_le_bytes([data[0], data[1]]) as usize;
    let s2 = u16::from_le_bytes([data[2], data[3]]) as usize;
    let s3 = u16::from_le_bytes([data[4], data[5]]) as usize;
    let total = 6 + s1 + s2 + s3;
    if total >= data.len() {
        return Err(Error::Corrupt("Huffman jump table past the literals"));
    }
    let seg = n.div_ceil(4);
    if seg * 3 > n {
        return Err(Error::Corrupt("too few literals for four streams"));
    }
    let b = &data[6..];
    decode_stream(t, &b[..s1], seg, out)?;
    decode_stream(t, &b[s1..s1 + s2], seg, out)?;
    decode_stream(t, &b[s1 + s2..s1 + s2 + s3], seg, out)?;
    decode_stream(t, &b[s1 + s2 + s3..], n - 3 * seg, out)?;
    Ok(())
}

/// Optimal length-limited code lengths by package-merge.
/// `counts` has one entry per symbol; absent symbols get length 0.
pub fn code_lengths(counts: &[u32], limit: u32) -> Vec<u8> {
    let mut leaves: Vec<(u64, usize)> = counts
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(s, &c)| (c as u64, s))
        .collect();
    let mut lens = vec![0u8; counts.len()];
    if leaves.len() == 1 {
        lens[leaves[0].1] = 1;
        return lens;
    }
    leaves.sort();
    // node arena: Leaf(sym) or Pkg(a, b)
    #[derive(Clone, Copy)]
    enum Node {
        Leaf(usize),
        Pkg(usize, usize),
    }
    let mut arena: Vec<Node> = Vec::new();
    let leaf_items: Vec<(u64, usize)> = leaves
        .iter()
        .map(|&(w, s)| {
            arena.push(Node::Leaf(s));
            (w, arena.len() - 1)
        })
        .collect();
    let mut list = leaf_items.clone();
    for _ in 1..limit {
        let mut pkgs = Vec::with_capacity(list.len() / 2);
        for pair in list.chunks_exact(2) {
            arena.push(Node::Pkg(pair[0].1, pair[1].1));
            pkgs.push((pair[0].0 + pair[1].0, arena.len() - 1));
        }
        // merge leaves and packages by weight, leaves first on ties
        let mut merged = Vec::with_capacity(leaf_items.len() + pkgs.len());
        let (mut i, mut j) = (0, 0);
        while i < leaf_items.len() || j < pkgs.len() {
            if j >= pkgs.len() || (i < leaf_items.len() && leaf_items[i].0 <= pkgs[j].0) {
                merged.push(leaf_items[i]);
                i += 1;
            } else {
                merged.push(pkgs[j]);
                j += 1;
            }
        }
        list = merged;
    }
    let take = 2 * leaves.len() - 2;
    let mut stack: Vec<usize> = list[..take].iter().map(|x| x.1).collect();
    while let Some(n) = stack.pop() {
        match arena[n] {
            Node::Leaf(s) => lens[s] += 1,
            Node::Pkg(a, b) => {
                stack.push(a);
                stack.push(b);
            }
        }
    }
    lens
}

/// Encoding table: (code, bits) per symbol.
#[derive(Clone, Debug)]
pub struct HufCTable {
    pub max_bits: u32,
    pub codes: Vec<(u16, u8)>,
    pub weights: Vec<u8>,
}

impl HufCTable {
    pub fn from_lengths(lens: &[u8]) -> HufCTable {
        let max = *lens.iter().max().unwrap() as u32;
        let weights: Vec<u8> = lens
            .iter()
            .map(|&l| {
                if l == 0 {
                    0
                } else {
                    (max + 1 - l as u32) as u8
                }
            })
            .collect();
        Self::from_weights(&weights)
    }

    /// Same canonical assignment as the decoder.
    pub fn from_weights(weights: &[u8]) -> HufCTable {
        let total: u32 = weights
            .iter()
            .filter(|&&w| w > 0)
            .map(|&w| 1u32 << (w - 1))
            .sum();
        let max_bits = highbit(total);
        let mut rank_count = [0u32; 16];
        for &w in weights {
            rank_count[w as usize] += 1;
        }
        let mut rank_start = [0u32; 16];
        let mut next = 0u32;
        for w in 1..=max_bits as usize + 1 {
            rank_start[w] = next;
            next += rank_count[w] << (w - 1);
        }
        let mut codes = vec![(0u16, 0u8); 256];
        for (s, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let start = rank_start[w as usize];
            codes[s] = ((start >> (w - 1)) as u16, (max_bits + 1 - w as u32) as u8);
            rank_start[w as usize] += 1 << (w - 1);
        }
        HufCTable {
            max_bits,
            codes,
            weights: weights.to_vec(),
        }
    }

    /// True if every symbol used in `counts` has a code.
    pub fn covers(&self, counts: &[u32]) -> bool {
        counts
            .iter()
            .enumerate()
            .all(|(s, &c)| c == 0 || self.codes[s].1 > 0)
    }

    pub fn cost_bits(&self, counts: &[u32]) -> u64 {
        counts
            .iter()
            .enumerate()
            .map(|(s, &c)| c as u64 * self.codes[s].1 as u64)
            .sum()
    }

    /// The tree description, choosing FSE-compressed weights when smaller.
    pub fn write_tree(&self) -> Vec<u8> {
        let last = self.weights.iter().rposition(|&w| w > 0).unwrap();
        let listed = &self.weights[..last];
        let mut direct = Vec::new();
        if listed.len() <= 128 {
            direct.push(127 + listed.len() as u8);
            for pair in listed.chunks(2) {
                direct.push((pair[0] << 4) | pair.get(1).copied().unwrap_or(0));
            }
        }
        if let Some(fse) = compress_weights(listed) {
            if direct.is_empty() || fse.len() < direct.len() {
                return fse;
            }
        }
        direct
    }

    /// Encode symbols as one backward stream.
    pub fn encode_stream(&self, syms: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::with_capacity(syms.len());
        for &s in syms.iter().rev() {
            let (c, nb) = self.codes[s as usize];
            w.add(c as u64, nb as u32);
        }
        w.close()
    }

    /// Four streams with a jump table; None if a stream exceeds 64 KiB.
    pub fn encode_four(&self, syms: &[u8]) -> Option<Vec<u8>> {
        let seg = syms.len().div_ceil(4);
        let parts: Vec<Vec<u8>> = (0..4)
            .map(|k| {
                self.encode_stream(
                    &syms[(k * seg).min(syms.len())..((k + 1) * seg).min(syms.len())],
                )
            })
            .collect();
        let mut out = Vec::new();
        for p in &parts[..3] {
            if p.len() > 0xFFFF {
                return None;
            }
            out.extend_from_slice(&(p.len() as u16).to_le_bytes());
        }
        for p in &parts {
            out.extend_from_slice(p);
        }
        Some(out)
    }
}

/// FSE-compress the listed weights with two interleaved states, checking the
/// result with the decoder (the stop rule depends on an overflow it must see).
fn compress_weights(listed: &[u8]) -> Option<Vec<u8>> {
    if listed.len() < 2 {
        return None;
    }
    let mut counts = [0u32; 13];
    for &w in listed {
        counts[w as usize] += 1;
    }
    if counts.iter().filter(|&&c| c > 0).count() < 2 {
        return None;
    }
    let mut best: Option<Vec<u8>> = None;
    for log in 5..=6 {
        let norm = fse::normalize(&counts, log);
        let ct = fse::build_ctable(&norm, log).ok()?;
        let header = fse::write_ncount(&norm, log);
        let n = listed.len();
        let mut w = BitWriter::new();
        let (mut a, mut b);
        // states by parity: even indices on state 1, odd on state 2
        if n % 2 == 1 {
            a = fse::CState::init(&ct, listed[n - 1]);
            b = fse::CState::init(&ct, listed[n - 2]);
        } else {
            b = fse::CState::init(&ct, listed[n - 1]);
            a = fse::CState::init(&ct, listed[n - 2]);
        }
        for i in (0..n - 2).rev() {
            if i % 2 == 0 {
                a.encode(&ct, &mut w, listed[i]);
            } else {
                b.encode(&ct, &mut w, listed[i]);
            }
        }
        b.flush(&ct, &mut w);
        a.flush(&ct, &mut w);
        let stream = w.close();
        let size = header.len() + stream.len();
        if size >= 128 {
            continue;
        }
        let dt = fse::build_dtable(&norm, log).ok()?;
        match fse_decode_two_states(&dt, &stream, 255) {
            Ok(back) if back == listed => {}
            _ => continue,
        }
        let mut out = vec![size as u8];
        out.extend_from_slice(&header);
        out.extend_from_slice(&stream);
        if best.as_ref().is_none_or(|b| out.len() < b.len()) {
            best = Some(out);
        }
    }
    best
}
