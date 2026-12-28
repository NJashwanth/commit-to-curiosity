//! Character to glyph mapping. Format 4 covers the Basic Multilingual Plane
//! with segments; format 12 covers all of Unicode with sequential groups.

use crate::error::{invalid, FontError, Result};
use crate::reader::{slice, Reader};

/// One format 4 segment: codes start..=end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    start: u16,
    end: u16,
    delta: u16,
    /// Index into `glyph_ids` for `start`, when idRangeOffset is not zero.
    range_index: Option<usize>,
}

/// One format 12 group: codes start..=end map to start_glyph onward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    start: u32,
    end: u32,
    start_glyph: u32,
}

/// A parsed cmap subtable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmap {
    Format4 { segments: Vec<Segment>, glyph_ids: Vec<u16> },
    Format12 { groups: Vec<Group> },
}

/// Which (platform, encoding) a subtable was chosen from, for `info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CmapChoice {
    pub platform: u16,
    pub encoding: u16,
    pub format: u16,
}

impl Cmap {
    /// Parse the cmap table and keep the best Unicode subtable: a full
    /// Unicode format 12 if there is one, else a BMP format 4.
    pub fn parse(data: &[u8]) -> Result<(Cmap, CmapChoice)> {
        let mut r = Reader::new(data);
        let _version = r.u16()?;
        let n = r.u16()?;
        let mut best: Option<(u32, CmapChoice, usize)> = None;
        for _ in 0..n {
            let platform = r.u16()?;
            let encoding = r.u16()?;
            let offset = r.u32()? as usize;
            let format = match Reader::u16_at(data, offset) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
            let rank = match (unicode, format) {
                (true, 12) => 2,
                (true, 4) => 1,
                _ => 0,
            };
            if rank > 0 && best.as_ref().is_none_or(|b| rank > b.0) {
                best = Some((rank, CmapChoice { platform, encoding, format }, offset));
            }
        }
        let (_, choice, offset) =
            best.ok_or_else(|| FontError::Unsupported("no Unicode cmap subtable in format 4 or 12".into()))?;
        let sub = &data[offset..];
        let cmap = if choice.format == 12 { Cmap::parse_format12(sub)? } else { Cmap::parse_format4(sub)? };
        Ok((cmap, choice))
    }

    pub fn parse_format4(data: &[u8]) -> Result<Cmap> {
        let mut r = Reader::new(data);
        let format = r.u16()?;
        if format != 4 {
            return Err(invalid(format!("expected cmap format 4, found {format}")));
        }
        let length = r.u16()? as usize;
        let data = slice(data, 0, length.max(14).min(data.len()))?;
        let mut r = Reader::at(data, 6);
        let seg_count_x2 = r.u16()? as usize;
        if seg_count_x2 % 2 != 0 {
            return Err(invalid("cmap format 4 segCountX2 is odd"));
        }
        let seg_count = seg_count_x2 / 2;
        r.skip(6)?;
        let ends_at = 14;
        let starts_at = ends_at + seg_count_x2 + 2;
        let deltas_at = starts_at + seg_count_x2;
        let ranges_at = deltas_at + seg_count_x2;
        let ids_at = ranges_at + seg_count_x2;
        if ids_at > data.len() {
            return Err(FontError::Truncated { offset: ids_at, need: 0, len: data.len() });
        }
        let glyph_ids: Vec<u16> = data[ids_at..].chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
        let mut segments = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let end = Reader::u16_at(data, ends_at + 2 * i)?;
            let start = Reader::u16_at(data, starts_at + 2 * i)?;
            let delta = Reader::u16_at(data, deltas_at + 2 * i)?;
            let range_offset = Reader::u16_at(data, ranges_at + 2 * i)? as usize;
            if start > end {
                return Err(invalid(format!("cmap format 4 segment {i} starts at {start} after its end {end}")));
            }
            // idRangeOffset counts bytes from its own position to the glyph
            // id for `start`; turn that into an index into glyph_ids.
            let range_index = if range_offset == 0 {
                None
            } else {
                let pos = ranges_at + 2 * i + range_offset;
                if pos < ids_at || (pos - ids_at) % 2 != 0 {
                    return Err(invalid(format!("cmap format 4 segment {i} has a bad idRangeOffset")));
                }
                Some((pos - ids_at) / 2)
            };
            segments.push(Segment { start, end, delta, range_index });
        }
        Ok(Cmap::Format4 { segments, glyph_ids })
    }

    pub fn parse_format12(data: &[u8]) -> Result<Cmap> {
        let mut r = Reader::new(data);
        let format = r.u16()?;
        if format != 12 {
            return Err(invalid(format!("expected cmap format 12, found {format}")));
        }
        r.skip(10)?; // reserved, length, language
        let n = r.u32()? as usize;
        // Check the size before allocating, so a huge count is an error.
        let need = n.checked_mul(12).ok_or_else(|| invalid("cmap format 12 group count overflows"))?;
        let mut r = Reader::new(slice(data, 16, need)?);
        let mut groups = Vec::with_capacity(n);
        for i in 0..n {
            let g = Group { start: r.u32()?, end: r.u32()?, start_glyph: r.u32()? };
            if g.start > g.end {
                return Err(invalid(format!("cmap format 12 group {i} starts after it ends")));
            }
            groups.push(g);
        }
        Ok(Cmap::Format12 { groups })
    }

    /// The glyph for a code point, or 0 (.notdef) if it is not mapped.
    pub fn glyph_index(&self, c: u32) -> u16 {
        match self {
            Cmap::Format4 { segments, glyph_ids } => {
                if c > 0xffff {
                    return 0;
                }
                let c = c as u16;
                let i = segments.partition_point(|s| s.end < c);
                let Some(s) = segments.get(i) else { return 0 };
                if c < s.start {
                    return 0;
                }
                match s.range_index {
                    None => c.wrapping_add(s.delta),
                    Some(base) => match glyph_ids.get(base + (c - s.start) as usize) {
                        Some(0) | None => 0,
                        Some(&g) => g.wrapping_add(s.delta),
                    },
                }
            }
            Cmap::Format12 { groups } => {
                let i = groups.partition_point(|g| g.end < c);
                match groups.get(i) {
                    Some(g) if c >= g.start => {
                        let gid = g.start_glyph as u64 + (c - g.start) as u64;
                        u16::try_from(gid).unwrap_or(0)
                    }
                    _ => 0,
                }
            }
        }
    }

    /// How many code points map to a glyph other than .notdef.
    pub fn mapped_count(&self) -> usize {
        match self {
            Cmap::Format4 { segments, .. } => segments
                .iter()
                .flat_map(|s| s.start as u32..=s.end as u32)
                .filter(|&c| c != 0xffff && self.glyph_index(c) != 0)
                .count(),
            Cmap::Format12 { groups } => groups.iter().map(|g| (g.end - g.start) as usize + 1).sum(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn push16(v: &mut Vec<u8>, x: u16) {
        v.extend_from_slice(&x.to_be_bytes());
    }

    /// A format 4 subtable for segments (start, end, delta, glyph ids or empty).
    pub fn format4(segs: &[(u16, u16, i16, Vec<u16>)]) -> Vec<u8> {
        let n = segs.len() as u16;
        let mut ids: Vec<u16> = Vec::new();
        let mut ranges = Vec::new();
        for (i, (_, _, _, glyphs)) in segs.iter().enumerate() {
            if glyphs.is_empty() {
                ranges.push(0u16);
            } else {
                // Bytes from this idRangeOffset entry to the first id.
                ranges.push(((n as usize - i) * 2 + ids.len() * 2) as u16);
                ids.extend(glyphs);
            }
        }
        let mut v = Vec::new();
        push16(&mut v, 4);
        let length = 16 + 8 * n as usize + 2 * ids.len();
        push16(&mut v, length as u16);
        push16(&mut v, 0);
        push16(&mut v, n * 2);
        v.extend_from_slice(&[0; 6]);
        for s in segs {
            push16(&mut v, s.1);
        }
        push16(&mut v, 0);
        for s in segs {
            push16(&mut v, s.0);
        }
        for s in segs {
            push16(&mut v, s.2 as u16);
        }
        for r in &ranges {
            push16(&mut v, *r);
        }
        for g in &ids {
            push16(&mut v, *g);
        }
        v
    }

    pub fn format12(groups: &[(u32, u32, u32)]) -> Vec<u8> {
        let mut v = vec![0, 12, 0, 0];
        v.extend_from_slice(&((16 + 12 * groups.len()) as u32).to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&(groups.len() as u32).to_be_bytes());
        for g in groups {
            for x in [g.0, g.1, g.2] {
                v.extend_from_slice(&x.to_be_bytes());
            }
        }
        v
    }

    /// A cmap table holding the given (platform, encoding, subtable) list.
    pub fn cmap_table(subs: &[(u16, u16, Vec<u8>)]) -> Vec<u8> {
        let mut v = Vec::new();
        push16(&mut v, 0);
        push16(&mut v, subs.len() as u16);
        let mut offset = 4 + 8 * subs.len();
        for (p, e, s) in subs {
            push16(&mut v, *p);
            push16(&mut v, *e);
            v.extend_from_slice(&(offset as u32).to_be_bytes());
            offset += s.len();
        }
        for (_, _, s) in subs {
            v.extend_from_slice(s);
        }
        v
    }

    /// ASCII a..z by delta, A..C through the glyph id array, and the
    /// required 0xffff end segment.
    pub fn ascii_format4() -> Vec<u8> {
        format4(&[
            (0x41, 0x43, 0, vec![7, 0, 9]),
            (0x61, 0x7a, -0x60, vec![]),
            (0xffff, 0xffff, 1, vec![]),
        ])
    }

    #[test]
    fn format4_delta_and_range_offsets() {
        let cmap = Cmap::parse_format4(&ascii_format4()).unwrap();
        assert_eq!(cmap.glyph_index('a' as u32), 1);
        assert_eq!(cmap.glyph_index('z' as u32), 26);
        assert_eq!(cmap.glyph_index('A' as u32), 7);
        // A zero in the id array means unmapped, not 0 + delta.
        assert_eq!(cmap.glyph_index('B' as u32), 0);
        assert_eq!(cmap.glyph_index('C' as u32), 9);
        assert_eq!(cmap.glyph_index('D' as u32), 0);
        assert_eq!(cmap.glyph_index('0' as u32), 0);
        assert_eq!(cmap.glyph_index(0x1F600), 0);
        assert_eq!(cmap.mapped_count(), 28);
    }

    #[test]
    fn format4_delta_wraps_modulo_65536() {
        let cmap = Cmap::parse_format4(&format4(&[(0x20, 0x21, -0x1f, vec![]), (0xffff, 0xffff, 1, vec![])])).unwrap();
        assert_eq!(cmap.glyph_index(0x20), 1);
        assert_eq!(cmap.glyph_index(0x21), 2);
        // 0xffff + 1 wraps to 0.
        assert_eq!(cmap.glyph_index(0xffff), 0);
    }

    #[test]
    fn format12_reaches_past_the_bmp() {
        let cmap = Cmap::parse_format12(&format12(&[(0x41, 0x5a, 3), (0x1F600, 0x1F64F, 500)])).unwrap();
        assert_eq!(cmap.glyph_index(0x41), 3);
        assert_eq!(cmap.glyph_index(0x5a), 28);
        assert_eq!(cmap.glyph_index(0x5b), 0);
        assert_eq!(cmap.glyph_index(0x1F600), 500);
        assert_eq!(cmap.glyph_index(0x1F64F), 579);
        assert_eq!(cmap.glyph_index(0x10FFFF), 0);
        assert_eq!(cmap.mapped_count(), 26 + 80);
        // A group whose glyph ids run past u16 maps to 0 instead of wrapping.
        let big = Cmap::parse_format12(&format12(&[(0, 10, 65530)])).unwrap();
        assert_eq!(big.glyph_index(5), 65535);
        assert_eq!(big.glyph_index(6), 0);
    }

    #[test]
    fn picks_format12_over_format4() {
        let table = cmap_table(&[
            (1, 0, vec![0, 6, 0, 0]), // a Mac subtable is ignored
            (3, 1, ascii_format4()),
            (3, 10, format12(&[(0x61, 0x61, 42)])),
        ]);
        let (cmap, choice) = Cmap::parse(&table).unwrap();
        assert_eq!(choice, CmapChoice { platform: 3, encoding: 10, format: 12 });
        assert_eq!(cmap.glyph_index('a' as u32), 42);

        let table = cmap_table(&[(0, 3, ascii_format4())]);
        let (cmap, choice) = Cmap::parse(&table).unwrap();
        assert_eq!(choice.format, 4);
        assert_eq!(cmap.glyph_index('a' as u32), 1);
    }

    #[test]
    fn rejects_bad_subtables() {
        assert!(matches!(Cmap::parse(&cmap_table(&[(1, 0, vec![0, 6])])), Err(FontError::Unsupported(_))));
        // An offset past the end is skipped, leaving nothing usable.
        let mut t = cmap_table(&[(3, 1, ascii_format4())]);
        t[8..12].copy_from_slice(&9999u32.to_be_bytes());
        assert!(Cmap::parse(&t).is_err());
        assert!(Cmap::parse(&[0, 0]).is_err());
        assert!(Cmap::parse_format4(&format12(&[])).is_err());
        assert!(Cmap::parse_format12(&ascii_format4()).is_err());
        // Odd segment count, start after end, bad range offset, truncation.
        let mut odd = ascii_format4();
        odd[7] = 5;
        assert!(Cmap::parse_format4(&odd).is_err());
        let backwards = format4(&[(0x50, 0x40, 0, vec![]), (0xffff, 0xffff, 1, vec![])]);
        assert!(Cmap::parse_format4(&backwards).is_err());
        let mut bad_range = ascii_format4();
        let ranges_at = 14 + 6 + 2 + 6 + 6;
        bad_range[ranges_at..ranges_at + 2].copy_from_slice(&1u16.to_be_bytes());
        assert!(Cmap::parse_format4(&bad_range).is_err());
        let f4 = ascii_format4();
        for n in 0..30 {
            assert!(Cmap::parse_format4(&f4[..n]).is_err(), "length {n}");
        }
        let f12 = format12(&[(1, 2, 3)]);
        for n in 0..f12.len() {
            assert!(Cmap::parse_format12(&f12[..n]).is_err());
        }
        let mut huge = format12(&[]);
        huge[12..16].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Cmap::parse_format12(&huge).is_err());
        assert!(Cmap::parse_format12(&format12(&[(5, 4, 0)])).is_err());
    }
}
