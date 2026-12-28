//! The legacy `kern` table: format 0 subtables of (left, right, value)
//! pairs, sorted so a pair can be found by binary search.

use crate::error::Result;
use crate::reader::Reader;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Kern {
    /// (left << 16 | right, value in font units), sorted by key.
    pairs: Vec<(u32, i16)>,
}

const HORIZONTAL: u16 = 0x0001;
const MINIMUM: u16 = 0x0002;
const CROSS_STREAM: u16 = 0x0004;
const OVERRIDE: u16 = 0x0008;

impl Kern {
    /// Parse the Microsoft (version 0) or Apple (version 1.0) layout. Only
    /// horizontal, non-minimum, non-cross-stream format 0 subtables are
    /// kept; values from several subtables add up unless one overrides.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let version = r.u16()?;
        let apple = version == 1;
        let n_tables = if apple {
            r.skip(2)?;
            r.u32()? as usize
        } else {
            r.u16()? as usize
        };
        let mut pairs: Vec<(u32, i16)> = Vec::new();
        for _ in 0..n_tables {
            let start = r.pos();
            let (length, format, usable, override_) = if apple {
                let length = r.u32()? as usize;
                let coverage = r.u16()?;
                r.skip(2)?; // tupleIndex
                // Apple: bit 15 vertical, bit 14 cross-stream, bit 13 variation.
                let usable = coverage & 0xe000 == 0;
                (length, coverage & 0xff, usable, false)
            } else {
                r.skip(2)?; // subtable version
                let length = r.u16()? as usize;
                let coverage = r.u16()?;
                let usable = coverage & HORIZONTAL != 0 && coverage & (MINIMUM | CROSS_STREAM) == 0;
                (length, coverage >> 8, usable, coverage & OVERRIDE != 0)
            };
            if format == 0 && usable {
                let n = r.u16()? as usize;
                r.skip(6)?;
                // Some fonts overflow the u16 length; trust the pair count
                // but never read past the data.
                let n = n.min(r.remaining() / 6);
                let mut table = Vec::with_capacity(n);
                for _ in 0..n {
                    let left = r.u16()? as u32;
                    let right = r.u16()? as u32;
                    table.push((left << 16 | right, r.i16()?));
                }
                merge(&mut pairs, table, override_);
            }
            if length < 6 {
                break;
            }
            r.seek(start + length);
        }
        Ok(Kern { pairs })
    }

    /// The kerning adjustment between two glyphs, in font units.
    pub fn get(&self, left: u16, right: u16) -> i16 {
        let key = (left as u32) << 16 | right as u32;
        match self.pairs.binary_search_by_key(&key, |p| p.0) {
            Ok(i) => self.pairs[i].1,
            Err(_) => 0,
        }
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

fn merge(pairs: &mut Vec<(u32, i16)>, mut table: Vec<(u32, i16)>, override_: bool) {
    table.sort_by_key(|p| p.0);
    table.dedup_by_key(|p| p.0);
    if pairs.is_empty() {
        *pairs = table;
        return;
    }
    for (key, value) in table {
        match pairs.binary_search_by_key(&key, |p| p.0) {
            Ok(i) if override_ => pairs[i].1 = value,
            Ok(i) => pairs[i].1 = pairs[i].1.saturating_add(value),
            Err(i) => pairs.insert(i, (key, value)),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A Microsoft kern table with one format 0 subtable per entry.
    pub fn kern_table(subtables: &[(u16, Vec<(u16, u16, i16)>)]) -> Vec<u8> {
        let mut v = vec![0, 0];
        v.extend_from_slice(&(subtables.len() as u16).to_be_bytes());
        for (coverage, pairs) in subtables {
            v.extend_from_slice(&[0, 0]);
            v.extend_from_slice(&((14 + 6 * pairs.len()) as u16).to_be_bytes());
            v.extend_from_slice(&coverage.to_be_bytes());
            v.extend_from_slice(&(pairs.len() as u16).to_be_bytes());
            v.extend_from_slice(&[0; 6]);
            for (l, r, val) in pairs {
                v.extend_from_slice(&l.to_be_bytes());
                v.extend_from_slice(&r.to_be_bytes());
                v.extend_from_slice(&val.to_be_bytes());
            }
        }
        v
    }

    #[test]
    fn finds_pairs() {
        let k = Kern::parse(&kern_table(&[(1, vec![(3, 4, -50), (1, 2, -20), (3, 9, 15)])])).unwrap();
        assert_eq!(k.len(), 3);
        assert!(!k.is_empty());
        assert_eq!(k.get(1, 2), -20);
        assert_eq!(k.get(3, 4), -50);
        assert_eq!(k.get(3, 9), 15);
        assert_eq!(k.get(2, 1), 0);
        assert_eq!(k.get(9, 9), 0);
    }

    #[test]
    fn subtables_add_override_or_are_skipped() {
        let k = Kern::parse(&kern_table(&[
            (1, vec![(1, 2, -20)]),
            (1, vec![(1, 2, -5), (5, 6, 7)]),
            (1 | OVERRIDE, vec![(5, 6, 1)]),
            (0, vec![(7, 7, 99)]), // vertical
            (1 | MINIMUM, vec![(8, 8, 99)]),
            (1 | CROSS_STREAM, vec![(9, 9, 99)]),
            (1 | 0x0200, vec![(10, 10, 99)]), // format 2
        ]))
        .unwrap();
        assert_eq!(k.get(1, 2), -25);
        assert_eq!(k.get(5, 6), 1);
        for g in [7, 8, 9, 10] {
            assert_eq!(k.get(g, g), 0);
        }
    }

    #[test]
    fn apple_layout() {
        let mut v = vec![0, 1, 0, 0, 0, 0, 0, 1];
        v.extend_from_slice(&(8u32 + 8 + 6).to_be_bytes());
        v.extend_from_slice(&[0, 0, 0, 0]); // coverage: horizontal format 0, tupleIndex
        v.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0]);
        v.extend_from_slice(&[0, 3, 0, 4, 0xff, 0xf0]);
        let k = Kern::parse(&v).unwrap();
        assert_eq!(k.get(3, 4), -16);
    }

    #[test]
    fn truncated_tables_do_not_panic() {
        let t = kern_table(&[(1, vec![(1, 2, -20), (3, 4, 5)])]);
        for n in 0..t.len() {
            let _ = Kern::parse(&t[..n]);
        }
        assert!(Kern::parse(&t[..3]).is_err());
        // A pair count larger than the data reads only what is there.
        let mut big = t.clone();
        big[10..12].copy_from_slice(&500u16.to_be_bytes());
        assert_eq!(Kern::parse(&big).unwrap().len(), 2);
        // A zero length stops the walk instead of looping.
        let mut zero = kern_table(&[(0, vec![]), (1, vec![(1, 1, 1)])]);
        zero[6..8].copy_from_slice(&[0, 0]);
        assert!(Kern::parse(&zero).is_ok());
    }
}
