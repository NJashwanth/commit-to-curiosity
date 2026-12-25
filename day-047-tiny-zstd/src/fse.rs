//! Finite State Entropy, Yann Collet's tabled asymmetric numeral system.
//!
//! A distribution is a list of normalized counts that sum to 2^log, where a
//! count of -1 means "less than one" (one cell, but a state that restarts the
//! full range). The cells are spread over the table with a fixed step, and each
//! cell becomes a decoder state that emits its symbol and reads a few bits to
//! find the next state. The encoder runs the same table backwards.

use crate::bits::{highbit, BackReader, BitWriter, ForwardReader};
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Default)]
pub struct DEntry {
    pub sym: u8,
    pub nb: u8,
    pub base: u16,
}

/// Decoding table, with the distribution it was built from.
#[derive(Clone, Debug)]
pub struct DTable {
    pub log: u32,
    pub entries: Vec<DEntry>,
    pub norm: Vec<i16>,
}

/// Read a normalized count header ("FSE table description").
/// Returns (counts, accuracy log, bytes used).
pub fn read_ncount(data: &[u8], max_sym: usize, max_log: u32) -> Result<(Vec<i16>, u32, usize)> {
    if data.is_empty() {
        return Err(Error::Truncated("FSE table header"));
    }
    let mut r = ForwardReader::new(data);
    let log = r.read(4) as u32 + 5;
    if log > max_log {
        return Err(Error::Corrupt("FSE accuracy log too large"));
    }
    let mut remaining: i32 = (1 << log) + 1;
    let mut threshold: i32 = 1 << log;
    let mut nb = log + 1;
    let mut norm: Vec<i16> = Vec::new();
    let mut previous0 = false;
    while remaining > 1 {
        if norm.len() > max_sym {
            return Err(Error::Corrupt("FSE header names too many symbols"));
        }
        if previous0 {
            loop {
                let rep = r.read(2) as usize;
                for _ in 0..rep {
                    norm.push(0);
                }
                if norm.len() > max_sym + 1 {
                    return Err(Error::Corrupt("FSE zero run past the alphabet"));
                }
                if rep != 3 {
                    break;
                }
            }
            if norm.len() > max_sym {
                return Err(Error::Corrupt("FSE zero run past the alphabet"));
            }
        }
        let max = (2 * threshold - 1) - remaining;
        let low = r.peek(nb - 1) as i32;
        let mut count;
        if low & (threshold - 1) < max {
            count = low & (threshold - 1);
            r.skip(nb - 1);
        } else {
            count = r.peek(nb) as i32 & (2 * threshold - 1);
            if count >= threshold {
                count -= max;
            }
            r.skip(nb);
        }
        count -= 1;
        remaining -= count.abs();
        norm.push(count as i16);
        previous0 = count == 0;
        if remaining < 1 {
            return Err(Error::Corrupt("FSE counts exceed the table"));
        }
        while remaining < threshold {
            nb -= 1;
            threshold >>= 1;
        }
    }
    if remaining != 1 {
        return Err(Error::Corrupt("FSE counts do not fill the table"));
    }
    if r.bytes_used() > data.len() {
        return Err(Error::Truncated("FSE table header"));
    }
    Ok((norm, log, r.bytes_used()))
}

/// Write a normalized count header; the inverse of `read_ncount`.
pub fn write_ncount(norm: &[i16], log: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.add((log - 5) as u64, 4);
    let mut remaining: i32 = (1 << log) + 1;
    let mut threshold: i32 = 1 << log;
    let mut nb = log + 1;
    let mut sym = 0usize;
    let mut previous0 = false;
    while sym < norm.len() && remaining > 1 {
        if previous0 {
            let start = sym;
            while sym < norm.len() && norm[sym] == 0 {
                sym += 1;
            }
            let mut run = sym - start;
            while run >= 3 {
                w.add(3, 2);
                run -= 3;
            }
            w.add(run as u64, 2);
        }
        let mut count = norm[sym] as i32;
        sym += 1;
        let max = (2 * threshold - 1) - remaining;
        remaining -= count.abs();
        count += 1;
        if count >= threshold {
            count += max;
        }
        // values below `max` fit in one bit fewer
        w.add(count as u64, if count < max { nb - 1 } else { nb });
        previous0 = count == 1;
        while remaining < threshold {
            nb -= 1;
            threshold >>= 1;
        }
    }
    w.finish()
}

/// The fixed spread of symbols over table cells shared by encoder and decoder.
/// Returns (cell symbols, high threshold).
fn spread(norm: &[i16], log: u32) -> Result<Vec<u8>> {
    let size = 1usize << log;
    let mut cells = vec![0u8; size];
    let mut total = 0usize;
    for &c in norm {
        if c < -1 {
            return Err(Error::Corrupt("FSE count below -1"));
        }
        total += if c == -1 { 1 } else { c as usize };
    }
    if total != size {
        return Err(Error::Corrupt("FSE counts do not sum to the table size"));
    }
    let mut high = size - 1;
    for (s, &c) in norm.iter().enumerate() {
        if c == -1 {
            cells[high] = s as u8;
            high = high.wrapping_sub(1);
        }
    }
    let step = (size >> 1) + (size >> 3) + 3;
    let m = size - 1;
    let mut pos = 0usize;
    for (s, &c) in norm.iter().enumerate() {
        for _ in 0..c.max(0) {
            cells[pos] = s as u8;
            pos = (pos + step) & m;
            while pos > high {
                pos = (pos + step) & m;
            }
        }
    }
    if pos != 0 && size > 1 {
        return Err(Error::Corrupt("FSE spread did not close"));
    }
    Ok(cells)
}

pub fn build_dtable(norm: &[i16], log: u32) -> Result<DTable> {
    let size = 1usize << log;
    let cells = spread(norm, log)?;
    let mut next: Vec<u32> = norm
        .iter()
        .map(|&c| if c == -1 { 1 } else { c.max(0) as u32 })
        .collect();
    let mut entries = vec![DEntry::default(); size];
    for (u, e) in entries.iter_mut().enumerate() {
        let s = cells[u] as usize;
        let ns = next[s];
        next[s] += 1;
        let nb = log - highbit(ns);
        e.sym = s as u8;
        e.nb = nb as u8;
        e.base = ((ns << nb) as usize - size) as u16;
    }
    Ok(DTable {
        log,
        entries,
        norm: norm.to_vec(),
    })
}

/// A table that always emits `sym` and reads nothing (RLE mode).
pub fn rle_dtable(sym: u8) -> DTable {
    let mut norm = vec![0i16; sym as usize + 1];
    norm[sym as usize] = 1;
    DTable {
        log: 0,
        entries: vec![DEntry {
            sym,
            nb: 0,
            base: 0,
        }],
        norm,
    }
}

/// A decoder state walking a DTable.
pub struct DState {
    pub state: usize,
}

impl DState {
    pub fn init(t: &DTable, r: &mut BackReader) -> Self {
        DState {
            state: r.read(t.log) as usize,
        }
    }

    #[inline]
    pub fn symbol(&self, t: &DTable) -> u8 {
        t.entries[self.state].sym
    }

    #[inline]
    pub fn update(&mut self, t: &DTable, r: &mut BackReader) {
        let e = t.entries[self.state];
        self.state = e.base as usize + r.read(e.nb as u32) as usize;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SymbolTT {
    pub delta_nb: u32,
    pub delta_find: i32,
}

/// Encoding table.
#[derive(Clone, Debug)]
pub struct CTable {
    pub log: u32,
    pub states: Vec<u16>,
    pub tt: Vec<SymbolTT>,
    pub norm: Vec<i16>,
}

pub fn build_ctable(norm: &[i16], log: u32) -> Result<CTable> {
    let size = 1usize << log;
    let cells = if log == 0 {
        vec![norm.iter().position(|&c| c != 0).unwrap_or(0) as u8]
    } else {
        spread(norm, log)?
    };
    let mut cumul = vec![0usize; norm.len() + 1];
    for s in 0..norm.len() {
        let c = norm[s];
        cumul[s + 1] = cumul[s] + if c == -1 { 1 } else { c.max(0) as usize };
    }
    let mut states = vec![0u16; size];
    let mut cur = cumul.clone();
    for (u, &s) in cells.iter().enumerate() {
        states[cur[s as usize]] = (size + u) as u16;
        cur[s as usize] += 1;
    }
    let mut tt = vec![SymbolTT::default(); norm.len()];
    let mut total: i32 = 0;
    for (s, &c) in norm.iter().enumerate() {
        match c {
            0 => {
                tt[s].delta_nb = (((log + 1) << 16) as i64 - (1i64 << log)) as u32;
            }
            -1 | 1 => {
                tt[s].delta_nb = ((log << 16) as i64 - (1i64 << log)) as u32;
                tt[s].delta_find = total - 1;
                total += 1;
            }
            _ => {
                let c = c as u32;
                let max_out = log - highbit(c - 1);
                let min_plus = c << max_out;
                tt[s].delta_nb = (max_out << 16).wrapping_sub(min_plus);
                tt[s].delta_find = total - c as i32;
                total += c as i32;
            }
        }
    }
    Ok(CTable {
        log,
        states,
        tt,
        norm: norm.to_vec(),
    })
}

pub struct CState {
    pub value: u32,
}

impl CState {
    /// Start a stream on the last symbol to be encoded (no bits written).
    pub fn init(t: &CTable, sym: u8) -> Self {
        if t.log == 0 {
            return CState { value: 0 };
        }
        let tt = t.tt[sym as usize];
        let nb = (tt.delta_nb.wrapping_add(1 << 15)) >> 16;
        let v = (nb << 16).wrapping_sub(tt.delta_nb);
        let idx = ((v >> nb) as i32 + tt.delta_find) as usize;
        CState {
            value: t.states[idx] as u32,
        }
    }

    #[inline]
    pub fn encode(&mut self, t: &CTable, w: &mut BitWriter, sym: u8) {
        if t.log == 0 {
            return;
        }
        let tt = t.tt[sym as usize];
        let nb = (self.value.wrapping_add(tt.delta_nb)) >> 16;
        w.add(self.value as u64, nb);
        let idx = ((self.value >> nb) as i32 + tt.delta_find) as usize;
        self.value = t.states[idx] as u32;
    }

    pub fn flush(&self, t: &CTable, w: &mut BitWriter) {
        w.add(self.value as u64, t.log);
    }
}

/// Normalize raw counts to sum to 2^log, giving every present symbol at least
/// one cell and placing the rest where they save the most bits.
pub fn normalize(counts: &[u32], log: u32) -> Vec<i16> {
    let size = 1i64 << log;
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut norm: Vec<i16> = counts
        .iter()
        .map(|&c| {
            if c == 0 {
                0
            } else {
                ((c as u64 * size as u64 / total.max(1)) as i64).max(1) as i16
            }
        })
        .collect();
    let mut sum: i64 = norm.iter().map(|&n| n as i64).sum();
    let gain = |c: u32, n: i16| c as f64 * ((n as f64 + 1.0) / n as f64).log2();
    let loss = |c: u32, n: i16| c as f64 * (n as f64 / (n as f64 - 1.0)).log2();
    while sum < size {
        let mut best = usize::MAX;
        let mut bg = -1.0;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                let g = gain(c, norm[s]);
                if g > bg {
                    bg = g;
                    best = s;
                }
            }
        }
        norm[best] += 1;
        sum += 1;
    }
    while sum > size {
        let mut best = usize::MAX;
        let mut bl = f64::INFINITY;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 && norm[s] > 1 {
                let l = loss(c, norm[s]);
                if l < bl {
                    bl = l;
                    best = s;
                }
            }
        }
        norm[best] -= 1;
        sum -= 1;
    }
    while norm.last() == Some(&0) {
        norm.pop();
    }
    norm
}

/// Estimated cost in bits of coding `counts` with a distribution
/// (None if a used symbol has no cell).
pub fn cost_bits(counts: &[u32], norm: &[i16], log: u32) -> Option<f64> {
    let size = (1u32 << log) as f64;
    let mut bits = 0.0;
    for (s, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let n = *norm.get(s)?;
        if n == 0 {
            return None;
        }
        let p = if n == -1 { 1.0 } else { n as f64 };
        bits += c as f64 * (size / p).log2();
    }
    Some(bits)
}
