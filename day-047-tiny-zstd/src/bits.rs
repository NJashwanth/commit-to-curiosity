//! Zstandard's two kinds of bit stream.
//!
//! Headers such as FSE's normalized counts are read forward, least significant
//! bit first. Entropy-coded payloads (Huffman literals, FSE sequences) are
//! written forward but read backward: the writer appends bits LSB first and
//! closes with a single 1 bit, and the reader starts just under that marker in
//! the last byte and walks towards the start. Reading past the start yields
//! zeros and is remembered as an overflow, which is how the format detects
//! the end of the Huffman weight stream.

use crate::error::{Error, Result};

#[inline]
pub fn mask(nb: u32) -> u64 {
    if nb >= 64 {
        u64::MAX
    } else {
        (1u64 << nb) - 1
    }
}

/// Index of the highest set bit (0 for 1). `v` must be non-zero.
#[inline]
pub fn highbit(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// LSB-first forward bit reader for table headers.
pub struct ForwardReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> ForwardReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        ForwardReader { data, bit: 0 }
    }

    /// Bits not yet consumed may run past the end; they read as zero and the
    /// caller checks `bytes_used` against the input.
    pub fn peek(&self, nb: u32) -> u64 {
        let mut v = 0u64;
        let start = self.bit >> 3;
        for k in 0..8 {
            if let Some(&b) = self.data.get(start + k) {
                v |= (b as u64) << (8 * k);
            }
        }
        (v >> (self.bit & 7)) & mask(nb)
    }

    pub fn skip(&mut self, nb: u32) {
        self.bit += nb as usize;
    }

    pub fn read(&mut self, nb: u32) -> u64 {
        let v = self.peek(nb);
        self.skip(nb);
        v
    }

    pub fn bits_used(&self) -> usize {
        self.bit
    }

    pub fn bytes_used(&self) -> usize {
        self.bit.div_ceil(8)
    }
}

/// Backward reader for Huffman and FSE payloads.
pub struct BackReader {
    buf: Vec<u8>,
    /// Bits still unread below the current position; negative after overflow.
    pos: isize,
}

impl BackReader {
    pub fn new(data: &[u8]) -> Result<Self> {
        let last = *data.last().ok_or(Error::Truncated("empty bit stream"))?;
        if last == 0 {
            return Err(Error::Corrupt("bit stream has no end marker"));
        }
        let pos = (data.len() as isize - 1) * 8 + highbit(last as u32) as isize;
        let mut buf = Vec::with_capacity(data.len() + 8);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&[0; 8]);
        Ok(BackReader { buf, pos })
    }

    #[inline]
    fn get(&self, start: usize, nb: u32) -> u64 {
        let b = start >> 3;
        let w = u64::from_le_bytes(self.buf[b..b + 8].try_into().unwrap());
        (w >> (start & 7)) & mask(nb)
    }

    /// Next `nb` bits (at most 56), as the writer wrote them.
    #[inline]
    pub fn peek(&self, nb: u32) -> u64 {
        let start = self.pos - nb as isize;
        if start >= 0 {
            self.get(start as usize, nb)
        } else if self.pos <= 0 {
            0
        } else {
            self.get(0, self.pos as u32) << (-start)
        }
    }

    #[inline]
    pub fn consume(&mut self, nb: u32) {
        self.pos -= nb as isize;
    }

    #[inline]
    pub fn read(&mut self, nb: u32) -> u64 {
        if nb == 0 {
            return 0;
        }
        let v = self.peek(nb);
        self.consume(nb);
        v
    }

    pub fn overflowed(&self) -> bool {
        self.pos < 0
    }

    pub fn remaining(&self) -> isize {
        self.pos
    }
}

/// LSB-first bit writer. `close` appends the end marker used by backward
/// streams; `finish` just pads the last byte, for forward headers.
#[derive(Default)]
pub struct BitWriter {
    pub buf: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(c: usize) -> Self {
        BitWriter {
            buf: Vec::with_capacity(c),
            acc: 0,
            n: 0,
        }
    }

    /// Append the low `nb` bits of `v` (nb at most 32).
    #[inline]
    pub fn add(&mut self, v: u64, nb: u32) {
        self.acc |= (v & mask(nb)) << self.n;
        self.n += nb;
        if self.n >= 32 {
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.n -= 32;
        }
    }

    pub fn bit_len(&self) -> usize {
        self.buf.len() * 8 + self.n as usize
    }

    fn flush_partial(&mut self) {
        while self.n > 0 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.n = self.n.saturating_sub(8);
        }
        self.acc = 0;
    }

    pub fn close(mut self) -> Vec<u8> {
        self.add(1, 1);
        self.flush_partial();
        self.buf
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.flush_partial();
        self.buf
    }
}
