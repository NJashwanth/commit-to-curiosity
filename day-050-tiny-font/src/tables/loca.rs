//! The index to location table: where each glyph's data starts in `glyf`.

use std::ops::Range;

use crate::error::{invalid, Result};
use crate::reader::Reader;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loca {
    offsets: Vec<u32>,
}

impl Loca {
    /// Parse numGlyphs + 1 offsets. Format 0 stores offset / 2 as u16,
    /// format 1 stores the offset as u32.
    pub fn parse(data: &[u8], format: i16, num_glyphs: u16) -> Result<Self> {
        let count = num_glyphs as usize + 1;
        let mut r = Reader::new(data);
        let mut offsets = Vec::with_capacity(count);
        for _ in 0..count {
            offsets.push(if format == 0 { r.u16()? as u32 * 2 } else { r.u32()? });
        }
        Ok(Loca { offsets })
    }

    /// The byte range of a glyph in a `glyf` table of `glyf_len` bytes.
    /// An empty range is a glyph with no outline (like the space).
    pub fn range(&self, gid: u16, glyf_len: usize) -> Result<Range<usize>> {
        let g = gid as usize;
        if g + 1 >= self.offsets.len() {
            return Err(invalid(format!("glyph {gid} is past the {} glyphs in loca", self.offsets.len() - 1)));
        }
        let (start, end) = (self.offsets[g] as usize, self.offsets[g + 1] as usize);
        if end < start {
            return Err(invalid(format!("loca entries for glyph {gid} go backwards ({start} then {end})")));
        }
        if end > glyf_len {
            return Err(invalid(format!("glyph {gid} ends at {end}, past the {glyf_len}-byte glyf table")));
        }
        Ok(start..end)
    }

    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FontError;

    #[test]
    fn short_offsets_are_doubled() {
        let data: Vec<u8> = [0u16, 10, 10, 25].iter().flat_map(|v| v.to_be_bytes()).collect();
        let loca = Loca::parse(&data, 0, 3).unwrap();
        assert_eq!(loca.len(), 3);
        assert!(!loca.is_empty());
        assert_eq!(loca.range(0, 50).unwrap(), 0..20);
        assert_eq!(loca.range(1, 50).unwrap(), 20..20);
        assert_eq!(loca.range(2, 50).unwrap(), 20..50);
        assert!(loca.range(2, 49).is_err());
        assert!(loca.range(3, 50).is_err());
    }

    #[test]
    fn long_offsets() {
        let data: Vec<u8> = [0u32, 7, 70_000].iter().flat_map(|v| v.to_be_bytes()).collect();
        let loca = Loca::parse(&data, 1, 2).unwrap();
        assert_eq!(loca.range(0, 70_000).unwrap(), 0..7);
        assert_eq!(loca.range(1, 70_000).unwrap(), 7..70_000);
    }

    #[test]
    fn rejects_bad_tables() {
        let back: Vec<u8> = [0u32, 9, 4].iter().flat_map(|v| v.to_be_bytes()).collect();
        let loca = Loca::parse(&back, 1, 2).unwrap();
        assert!(loca.range(1, 100).unwrap_err().to_string().contains("backwards"));
        assert!(matches!(Loca::parse(&back[..10], 1, 2), Err(FontError::Truncated { .. })));
        assert!(Loca::parse(&[0, 0], 0, 1).is_err());
    }
}
