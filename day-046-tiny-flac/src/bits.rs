//! Bit-level I/O, most significant bit first, and FLAC's two CRCs.

use crate::{Error, Result};

const fn crc8_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

const fn crc16_table() -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x8005 } else { c << 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static CRC8: [u8; 256] = crc8_table();
static CRC16: [u16; 256] = crc16_table();

/// CRC-8 with polynomial x^8 + x^2 + x + 1, as used for frame headers.
pub fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |c, &b| CRC8[(c ^ b) as usize])
}

/// CRC-16 with polynomial x^16 + x^15 + x^2 + 1, as used for whole frames.
pub fn crc16(data: &[u8]) -> u16 {
    data.iter()
        .fold(0u16, |c, &b| (c << 8) ^ CRC16[((c >> 8) as u8 ^ b) as usize])
}

/// Writes bits MSB first into a growing byte vector.
#[derive(Default, Debug, Clone)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    acc: u64,
    nacc: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of bits written so far.
    pub fn bit_len(&self) -> u64 {
        self.bytes.len() as u64 * 8 + self.nacc as u64
    }

    /// Write the low `n` bits of `v` (n <= 32).
    #[inline]
    pub fn write(&mut self, v: u32, n: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let v = (v as u64) & ((1u64 << n) - 1);
        self.acc = (self.acc << n) | v;
        self.nacc += n;
        while self.nacc >= 8 {
            self.nacc -= 8;
            self.bytes.push((self.acc >> self.nacc) as u8);
        }
    }

    /// Write the low `n` bits of `v` (n <= 64).
    pub fn write64(&mut self, v: u64, n: u32) {
        if n > 32 {
            self.write((v >> 32) as u32, n - 32);
            self.write(v as u32, 32);
        } else {
            self.write(v as u32, n);
        }
    }

    /// Write a signed value in `n` bits, two's complement.
    pub fn write_signed(&mut self, v: i64, n: u32) {
        self.write64(v as u64, n);
    }

    /// Write `zeros` zero bits followed by a one.
    #[inline]
    pub fn write_unary(&mut self, mut zeros: u32) {
        while zeros >= 32 {
            self.write(0, 32);
            zeros -= 32;
        }
        self.write(1, zeros + 1);
    }

    /// Rice-code a signed residual with parameter `k`.
    #[inline]
    pub fn write_rice(&mut self, v: i32, k: u32) {
        let u = ((v << 1) ^ (v >> 31)) as u32;
        self.write_unary(u >> k);
        if k > 0 {
            self.write(u, k);
        }
    }

    /// FLAC's UTF-8-like coding of frame and sample numbers (up to 36 bits).
    pub fn write_utf8(&mut self, v: u64) {
        if v < 0x80 {
            self.write(v as u32, 8);
            return;
        }
        let n = match v {
            0..=0x7ff => 2,
            0x800..=0xffff => 3,
            0x1_0000..=0x1f_ffff => 4,
            0x20_0000..=0x3ff_ffff => 5,
            0x400_0000..=0x7fff_ffff => 6,
            _ => 7,
        };
        let lead = if n == 7 { 0xfe } else { (0xff00u32 >> n) & 0xff };
        self.write(lead | (v >> (6 * (n - 1))) as u32, 8);
        for i in (0..n - 1).rev() {
            self.write(0x80 | ((v >> (6 * i)) as u32 & 0x3f), 8);
        }
    }

    /// Pad with zero bits to a byte boundary.
    pub fn align(&mut self) {
        if self.nacc > 0 {
            self.write(0, 8 - self.nacc);
        }
    }

    pub fn is_aligned(&self) -> bool {
        self.nacc == 0
    }

    /// Finish and return the bytes (pads to a byte boundary).
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

/// Reads bits MSB first from a byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Next byte to load into the cache.
    pos: usize,
    cache: u64,
    ncache: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, cache: 0, ncache: 0 }
    }

    /// Bits consumed so far.
    pub fn bit_pos(&self) -> u64 {
        self.pos as u64 * 8 - self.ncache as u64
    }

    /// Byte position, valid when aligned.
    pub fn byte_pos(&self) -> usize {
        (self.bit_pos() / 8) as usize
    }

    pub fn is_aligned(&self) -> bool {
        self.ncache.is_multiple_of(8)
    }

    #[inline]
    fn refill(&mut self) {
        while self.ncache <= 56 && self.pos < self.data.len() {
            self.cache |= (self.data[self.pos] as u64) << (56 - self.ncache);
            self.pos += 1;
            self.ncache += 8;
        }
    }

    /// Read `n` bits (n <= 32) as an unsigned value.
    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Ok(0);
        }
        if self.ncache < n {
            self.refill();
            if self.ncache < n {
                return Err(Error::Eof);
            }
        }
        let v = (self.cache >> (64 - n)) as u32;
        self.cache <<= n;
        self.ncache -= n;
        Ok(v)
    }

    pub fn read64(&mut self, n: u32) -> Result<u64> {
        if n > 32 {
            let hi = self.read(n - 32)? as u64;
            Ok((hi << 32) | self.read(32)? as u64)
        } else {
            Ok(self.read(n)? as u64)
        }
    }

    /// Read `n` bits (n <= 64) as a two's complement signed value.
    pub fn read_signed(&mut self, n: u32) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read64(n)?;
        Ok(((v << (64 - n)) as i64) >> (64 - n))
    }

    /// Count zero bits up to the next one bit, and consume the one.
    #[inline]
    pub fn read_unary(&mut self) -> Result<u32> {
        let mut zeros = 0u32;
        loop {
            if self.ncache == 0 {
                self.refill();
                if self.ncache == 0 {
                    return Err(Error::Eof);
                }
            }
            let lz = self.cache.leading_zeros();
            if lz < self.ncache {
                zeros += lz;
                self.cache = self.cache.checked_shl(lz + 1).unwrap_or(0);
                self.ncache -= lz + 1;
                return Ok(zeros);
            }
            zeros += self.ncache;
            self.cache = 0;
            self.ncache = 0;
            if zeros > 1 << 28 {
                return Err(Error::Format("runaway unary code".into()));
            }
        }
    }

    /// Read a Rice-coded signed residual with parameter `k`.
    #[inline]
    pub fn read_rice(&mut self, k: u32) -> Result<i64> {
        let q = self.read_unary()? as u64;
        let r = self.read(k)? as u64;
        let u = (q << k) | r;
        Ok(((u >> 1) as i64) ^ -((u & 1) as i64))
    }

    /// Read FLAC's UTF-8-like coded number.
    pub fn read_utf8(&mut self) -> Result<u64> {
        let b = self.read(8)?;
        let n = match b {
            0x00..=0x7f => return Ok(b as u64),
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf7 => 4,
            0xf8..=0xfb => 5,
            0xfc..=0xfd => 6,
            0xfe => 7,
            _ => return Err(Error::Format(format!("bad coded number lead byte {b:#x}"))),
        };
        let mut v = if n == 7 { 0u64 } else { (b & (0x7f >> n)) as u64 };
        for _ in 1..n {
            let c = self.read(8)?;
            if c & 0xc0 != 0x80 {
                return Err(Error::Format("bad coded number continuation".into()));
            }
            v = (v << 6) | (c & 0x3f) as u64;
        }
        Ok(v)
    }

    /// Skip to the next byte boundary.
    pub fn align(&mut self) {
        let r = self.ncache % 8;
        self.cache <<= r;
        self.ncache -= r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_known_values() {
        assert_eq!(crc8(b"123456789"), 0xf4);
        assert_eq!(crc16(b"123456789"), 0xfee8);
    }

    #[test]
    fn roundtrip_mixed() {
        let mut w = BitWriter::new();
        w.write(5, 3);
        w.write_signed(-7, 5);
        w.write_unary(40);
        w.write_rice(-123, 4);
        w.write_rice(0, 0);
        w.write64(0x1_2345_6789, 36);
        for v in [0u64, 0x7f, 0x80, 0x7ff, 0x800, 0xffff, 0x10000, 0x3ffffff, 0x7fffffff, 0xf_ffff_ffff] {
            w.write_utf8(v);
        }
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(3).unwrap(), 5);
        assert_eq!(r.read_signed(5).unwrap(), -7);
        assert_eq!(r.read_unary().unwrap(), 40);
        assert_eq!(r.read_rice(4).unwrap(), -123);
        assert_eq!(r.read_rice(0).unwrap(), 0);
        assert_eq!(r.read64(36).unwrap(), 0x1_2345_6789);
        for v in [0u64, 0x7f, 0x80, 0x7ff, 0x800, 0xffff, 0x10000, 0x3ffffff, 0x7fffffff, 0xf_ffff_ffff] {
            assert_eq!(r.read_utf8().unwrap(), v);
        }
        r.align();
        assert!(r.read(1).is_err());
    }

    #[test]
    fn unary_at_the_end_of_a_full_cache() {
        let mut w = BitWriter::new();
        w.write_unary(63);
        w.write(0b101, 3);
        w.write_unary(64 + 7);
        w.write(1, 1);
        let b = w.into_bytes();
        let mut r = BitReader::new(&b);
        assert_eq!(r.read_unary().unwrap(), 63);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read_unary().unwrap(), 71);
        assert_eq!(r.read(1).unwrap(), 1);
    }

    #[test]
    fn bad_utf8() {
        assert!(BitReader::new(&[0x80]).read_utf8().is_err());
        assert!(BitReader::new(&[0xc2, 0x00]).read_utf8().is_err());
        assert!(BitReader::new(&[0xc2]).read_utf8().is_err());
        assert!(BitReader::new(&[0; 64]).read_unary().is_err());
    }
}
