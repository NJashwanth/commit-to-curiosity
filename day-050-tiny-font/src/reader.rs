//! A big-endian byte cursor. Every multi-byte number in a TrueType file is
//! big-endian, and every read here is bounds checked, so a truncated or
//! hostile font becomes an error instead of a panic.

use crate::error::{FontError, Result};

/// A read position over a borrowed byte slice.
#[derive(Debug, Clone)]
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// A cursor at the start of `data`.
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    /// A cursor at `offset` into `data` (checked on the first read).
    pub fn at(data: &'a [u8], offset: usize) -> Self {
        Reader { data, pos: offset }
    }

    /// The current position.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The length of the underlying data.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the underlying data is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Bytes left after the current position (0 if past the end).
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Move to an absolute position.
    pub fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// Advance by `n` bytes, checking they exist.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }

    /// Borrow the next `n` bytes and advance past them.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        match end {
            Some(end) => {
                let s = &self.data[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            None => Err(FontError::Truncated { offset: self.pos, need: n, len: self.data.len() }),
        }
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    pub fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_be_bytes(self.array()?))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.array()?))
    }

    /// A 24-bit unsigned integer (used by a few newer tables).
    pub fn u24(&mut self) -> Result<u32> {
        let b = self.array::<3>()?;
        Ok(((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32)
    }

    /// A signed 16.16 fixed point number.
    pub fn fixed(&mut self) -> Result<f64> {
        Ok(self.i32()? as f64 / 65536.0)
    }

    /// A signed 2.14 fixed point number (component scales).
    pub fn f2dot14(&mut self) -> Result<f64> {
        Ok(self.i16()? as f64 / 16384.0)
    }

    /// A four-byte table tag.
    pub fn tag(&mut self) -> Result<[u8; 4]> {
        self.array()
    }

    /// Read a u16 at an absolute offset without moving the cursor.
    pub fn u16_at(data: &[u8], offset: usize) -> Result<u16> {
        Reader::at(data, offset).u16()
    }

    /// Read a u32 at an absolute offset without moving the cursor.
    pub fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
        Reader::at(data, offset).u32()
    }
}

/// A sub-slice of `data`, or a truncation error if it runs past the end.
pub fn slice(data: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    Reader::at(data, offset).take(len)
}

/// Show a tag as text, with unprintable bytes escaped.
pub fn tag_str(tag: &[u8; 4]) -> String {
    tag.iter()
        .map(|&b| if (0x20..0x7f).contains(&b) { (b as char).to_string() } else { format!("\\x{b:02x}") })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_big_endian_numbers() {
        let data = [0x12, 0x34, 0xff, 0xfe, 0x00, 0x01, 0x80, 0x00, 0xab, 0xcd, 0xef];
        let mut r = Reader::new(&data);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.i16().unwrap(), -2);
        assert_eq!(r.u32().unwrap(), 0x0001_8000);
        assert_eq!(r.u24().unwrap(), 0xabcdef);
        assert_eq!(r.remaining(), 0);
        assert_eq!(r.len(), 11);
        assert!(!r.is_empty());

        let mut r = Reader::new(&data);
        assert_eq!(r.u8().unwrap(), 0x12);
        r.skip(1).unwrap();
        assert_eq!(r.i8().unwrap(), -1);
        assert_eq!(r.pos(), 3);
        r.seek(2);
        assert_eq!(r.i32().unwrap(), 0xfffe_0001u32 as i32);
    }

    #[test]
    fn fixed_point_formats() {
        // 0x4000 is 1.0 in 2.14, 0xc000 is -1.0, 0x7fff is just under 2.
        let data = [0x40, 0x00, 0xc0, 0x00, 0x70, 0x00, 0x00, 0x01, 0x80, 0x00];
        let mut r = Reader::new(&data);
        assert_eq!(r.f2dot14().unwrap(), 1.0);
        assert_eq!(r.f2dot14().unwrap(), -1.0);
        assert_eq!(r.f2dot14().unwrap(), 1.75);
        assert_eq!(r.fixed().unwrap(), 1.5);
    }

    #[test]
    fn every_read_is_bounds_checked() {
        let data = [1u8, 2, 3];
        let mut r = Reader::new(&data);
        assert_eq!(
            r.u32(),
            Err(FontError::Truncated { offset: 0, need: 4, len: 3 })
        );
        // A failed read does not move the cursor.
        assert_eq!(r.pos(), 0);
        assert_eq!(r.u16().unwrap(), 0x0102);
        assert!(r.u16().is_err());
        assert!(r.skip(2).is_err());
        assert_eq!(r.u8().unwrap(), 3);
        assert!(r.u8().is_err());
        assert!(r.tag().is_err());
        // Seeking far past the end, even near usize::MAX, is safe.
        r.seek(usize::MAX - 1);
        assert_eq!(r.remaining(), 0);
        assert!(r.u16().is_err());
        assert!(Reader::new(&[]).is_empty());
    }

    #[test]
    fn absolute_reads_and_slices() {
        let data = [0, 0, 0xde, 0xad, 0xbe, 0xef];
        assert_eq!(Reader::u16_at(&data, 2).unwrap(), 0xdead);
        assert_eq!(Reader::u32_at(&data, 2).unwrap(), 0xdeadbeef);
        assert!(Reader::u32_at(&data, 3).is_err());
        assert_eq!(slice(&data, 4, 2).unwrap(), &[0xbe, 0xef]);
        assert!(slice(&data, 5, 2).is_err());
        assert!(slice(&data, usize::MAX, 2).is_err());
    }

    #[test]
    fn tags_print_safely() {
        assert_eq!(tag_str(b"glyf"), "glyf");
        assert_eq!(tag_str(b"cvt "), "cvt ");
        assert_eq!(tag_str(&[b'a', 0, 0xff, b'z']), "a\\x00\\xffz");
        let mut r = Reader::new(b"head");
        assert_eq!(&r.tag().unwrap(), b"head");
    }
}
