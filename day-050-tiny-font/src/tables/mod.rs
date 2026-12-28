//! The fixed-layout tables tiny-font needs: the table directory, `head`,
//! `maxp`, `hhea` and `hmtx`, plus the `cmap` and `loca` submodules.

pub mod cmap;
pub mod kern;
pub mod loca;

use crate::error::{invalid, FontError, Result};
use crate::reader::{slice, tag_str, Reader};

/// One entry of the table directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableRecord {
    pub tag: [u8; 4],
    pub checksum: u32,
    pub offset: u32,
    pub length: u32,
}

impl TableRecord {
    /// The tag as text.
    pub fn name(&self) -> String {
        tag_str(&self.tag)
    }
}

/// The sfnt header and its list of tables.
#[derive(Debug, Clone)]
pub struct TableDirectory {
    pub sfnt_version: u32,
    pub tables: Vec<TableRecord>,
}

/// TrueType outlines (`0x00010000` or `true`).
const SFNT_TRUETYPE: u32 = 0x0001_0000;
const SFNT_TRUE: u32 = u32::from_be_bytes(*b"true");
const SFNT_OTTO: u32 = u32::from_be_bytes(*b"OTTO");
const SFNT_TTCF: u32 = u32::from_be_bytes(*b"ttcf");

impl TableDirectory {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let sfnt_version = r.u32()?;
        match sfnt_version {
            SFNT_TRUETYPE | SFNT_TRUE => {}
            SFNT_OTTO => {
                return Err(FontError::Unsupported(
                    "CFF (PostScript) outlines; only TrueType glyf outlines are supported".into(),
                ))
            }
            SFNT_TTCF => return Err(FontError::Unsupported("font collections (.ttc)".into())),
            v => return Err(invalid(format!("not a TrueType font (sfnt version 0x{v:08x})"))),
        }
        let num_tables = r.u16()?;
        r.skip(6)?; // searchRange, entrySelector, rangeShift
        let mut tables = Vec::with_capacity(num_tables as usize);
        for _ in 0..num_tables {
            let rec = TableRecord { tag: r.tag()?, checksum: r.u32()?, offset: r.u32()?, length: r.u32()? };
            let end = rec.offset as u64 + rec.length as u64;
            if end > data.len() as u64 {
                return Err(invalid(format!(
                    "table '{}' runs to byte {end} but the file is {} bytes",
                    rec.name(),
                    data.len()
                )));
            }
            tables.push(rec);
        }
        Ok(TableDirectory { sfnt_version, tables })
    }

    pub fn find(&self, tag: &[u8; 4]) -> Option<&TableRecord> {
        self.tables.iter().find(|t| &t.tag == tag)
    }
}

/// The sfnt checksum: the sum of the data as big-endian u32 words, with the
/// last word zero padded. For `head`, the checksumAdjustment field is
/// treated as zero.
pub fn table_checksum(data: &[u8], is_head: bool) -> u32 {
    let mut sum = 0u32;
    for (i, chunk) in data.chunks(4).enumerate() {
        let mut w = [0u8; 4];
        w[..chunk.len()].copy_from_slice(chunk);
        if is_head && i == 2 {
            continue;
        }
        sum = sum.wrapping_add(u32::from_be_bytes(w));
    }
    sum
}

/// The font header.
#[derive(Debug, Clone, PartialEq)]
pub struct Head {
    pub font_revision: f64,
    pub flags: u16,
    pub units_per_em: u16,
    pub x_min: i16,
    pub y_min: i16,
    pub x_max: i16,
    pub y_max: i16,
    pub mac_style: u16,
    pub lowest_rec_ppem: u16,
    /// 0 for short (u16 offsets / 2) loca, 1 for long (u32) loca.
    pub index_to_loc_format: i16,
}

impl Head {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let major = r.u16()?;
        r.skip(2)?;
        if major != 1 {
            return Err(invalid(format!("head version {major} is not 1")));
        }
        let font_revision = r.fixed()?;
        r.skip(4)?; // checksumAdjustment
        let magic = r.u32()?;
        if magic != 0x5F0F_3CF5 {
            return Err(invalid(format!("head magic number is 0x{magic:08x}, not 0x5f0f3cf5")));
        }
        let flags = r.u16()?;
        let units_per_em = r.u16()?;
        if !(16..=16384).contains(&units_per_em) {
            return Err(invalid(format!("unitsPerEm {units_per_em} is outside 16..16384")));
        }
        r.skip(16)?; // created, modified
        let x_min = r.i16()?;
        let y_min = r.i16()?;
        let x_max = r.i16()?;
        let y_max = r.i16()?;
        let mac_style = r.u16()?;
        let lowest_rec_ppem = r.u16()?;
        r.skip(2)?; // fontDirectionHint
        let index_to_loc_format = r.i16()?;
        if index_to_loc_format != 0 && index_to_loc_format != 1 {
            return Err(invalid(format!("indexToLocFormat {index_to_loc_format} is not 0 or 1")));
        }
        let glyph_data_format = r.i16()?;
        if glyph_data_format != 0 {
            return Err(invalid(format!("glyphDataFormat {glyph_data_format} is not 0")));
        }
        Ok(Head {
            font_revision,
            flags,
            units_per_em,
            x_min,
            y_min,
            x_max,
            y_max,
            mac_style,
            lowest_rec_ppem,
            index_to_loc_format,
        })
    }
}

/// Maximum profile: the glyph count, plus limits from version 1.0 tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Maxp {
    pub num_glyphs: u16,
    pub max_points: Option<u16>,
    pub max_contours: Option<u16>,
    pub max_component_depth: Option<u16>,
}

impl Maxp {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let version = r.u32()?;
        let num_glyphs = r.u16()?;
        if num_glyphs == 0 {
            return Err(invalid("maxp says the font has no glyphs"));
        }
        let (max_points, max_contours, max_component_depth) = if version == 0x0001_0000 {
            let points = r.u16()?;
            let contours = r.u16()?;
            r.skip(20)?;
            let depth = r.u16()?;
            (Some(points), Some(contours), Some(depth))
        } else if version == 0x0000_5000 {
            (None, None, None)
        } else {
            return Err(invalid(format!("maxp version 0x{version:08x}")));
        };
        Ok(Maxp { num_glyphs, max_points, max_contours, max_component_depth })
    }
}

/// Horizontal header: line metrics and the size of `hmtx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hhea {
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
    pub advance_width_max: u16,
    pub num_h_metrics: u16,
}

impl Hhea {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let major = r.u16()?;
        if major != 1 {
            return Err(invalid(format!("hhea version {major} is not 1")));
        }
        r.skip(2)?;
        let ascender = r.i16()?;
        let descender = r.i16()?;
        let line_gap = r.i16()?;
        let advance_width_max = r.u16()?;
        r.skip(20)?; // min bearings, extent, caret, 4 reserved
        let metric_data_format = r.i16()?;
        if metric_data_format != 0 {
            return Err(invalid(format!("hhea metricDataFormat {metric_data_format} is not 0")));
        }
        let num_h_metrics = r.u16()?;
        Ok(Hhea { ascender, descender, line_gap, advance_width_max, num_h_metrics })
    }

    /// Baseline to baseline distance in font units.
    pub fn line_height(&self) -> i32 {
        self.ascender as i32 - self.descender as i32 + self.line_gap as i32
    }
}

/// Horizontal metrics: an advance width and left side bearing per glyph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hmtx {
    advances: Vec<u16>,
    lsbs: Vec<i16>,
}

impl Hmtx {
    pub fn parse(data: &[u8], num_h_metrics: u16, num_glyphs: u16) -> Result<Self> {
        if num_h_metrics == 0 {
            return Err(invalid("hhea.numberOfHMetrics is 0"));
        }
        if num_h_metrics > num_glyphs {
            return Err(invalid(format!(
                "hhea.numberOfHMetrics {num_h_metrics} is more than the {num_glyphs} glyphs"
            )));
        }
        let need = num_h_metrics as usize * 4 + (num_glyphs - num_h_metrics) as usize * 2;
        let mut r = Reader::new(slice(data, 0, need)?);
        let mut advances = Vec::with_capacity(num_h_metrics as usize);
        let mut lsbs = Vec::with_capacity(num_glyphs as usize);
        for _ in 0..num_h_metrics {
            advances.push(r.u16()?);
            lsbs.push(r.i16()?);
        }
        for _ in num_h_metrics..num_glyphs {
            lsbs.push(r.i16()?);
        }
        Ok(Hmtx { advances, lsbs })
    }

    /// Advance width and left side bearing in font units. Glyphs past
    /// numberOfHMetrics share the last advance (monospaced tails).
    pub fn get(&self, gid: u16) -> (u16, i16) {
        let g = gid as usize;
        let advance = *self.advances.get(g).unwrap_or_else(|| self.advances.last().unwrap());
        let lsb = self.lsbs.get(g).copied().unwrap_or(0);
        (advance, lsb)
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Helpers to build tiny synthetic tables and fonts for tests.

    pub fn be16(v: u16) -> [u8; 2] {
        v.to_be_bytes()
    }

    /// A valid 54-byte head table.
    pub fn head(upem: u16, loca_format: i16) -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(&[0, 1, 0, 0]); // version 1.0
        h.extend_from_slice(&[0, 1, 0x80, 0]); // revision 1.5
        h.extend_from_slice(&[0, 0, 0, 0]); // checksumAdjustment
        h.extend_from_slice(&0x5F0F3CF5u32.to_be_bytes());
        h.extend_from_slice(&be16(3)); // flags
        h.extend_from_slice(&be16(upem));
        h.extend_from_slice(&[0; 16]);
        for v in [-10i16, -20, 900, 800] {
            h.extend_from_slice(&v.to_be_bytes());
        }
        h.extend_from_slice(&be16(0)); // macStyle
        h.extend_from_slice(&be16(8)); // lowestRecPPEM
        h.extend_from_slice(&be16(2)); // fontDirectionHint
        h.extend_from_slice(&loca_format.to_be_bytes());
        h.extend_from_slice(&be16(0)); // glyphDataFormat
        h
    }

    pub fn maxp(num_glyphs: u16) -> Vec<u8> {
        let mut m = vec![0, 0, 0x50, 0];
        m.extend_from_slice(&be16(num_glyphs));
        m
    }

    pub fn hhea(asc: i16, desc: i16, gap: i16, num_h_metrics: u16) -> Vec<u8> {
        let mut h = vec![0, 1, 0, 0];
        for v in [asc, desc, gap] {
            h.extend_from_slice(&v.to_be_bytes());
        }
        h.extend_from_slice(&be16(1000)); // advanceWidthMax
        h.extend_from_slice(&[0; 20]);
        h.extend_from_slice(&be16(0)); // metricDataFormat
        h.extend_from_slice(&be16(num_h_metrics));
        h
    }

    /// Assemble an sfnt from (tag, data) pairs, padding each to 4 bytes.
    pub fn sfnt(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let n = tables.len() as u16;
        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        out.extend_from_slice(&be16(n));
        out.extend_from_slice(&[0; 6]);
        let mut offset = 12 + 16 * tables.len();
        let mut body = Vec::new();
        for (tag, data) in tables {
            out.extend_from_slice(*tag);
            out.extend_from_slice(&super::table_checksum(data, *tag == b"head").to_be_bytes());
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            body.extend_from_slice(data);
            while body.len() % 4 != 0 {
                body.push(0);
            }
            offset = 12 + 16 * tables.len() + body.len();
        }
        out.extend_from_slice(&body);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    #[test]
    fn directory_finds_tables_and_checks_bounds() {
        let font = sfnt(&[(b"head", head(1000, 0)), (b"maxp", maxp(3))]);
        let dir = TableDirectory::parse(&font).unwrap();
        assert_eq!(dir.tables.len(), 2);
        let head = dir.find(b"head").unwrap();
        assert_eq!(head.name(), "head");
        assert_eq!(head.length, 54);
        assert!(dir.find(b"glyf").is_none());

        // A table that runs past the end of the file.
        let mut bad = font.clone();
        bad.truncate(font.len() - 4);
        assert!(matches!(TableDirectory::parse(&bad), Err(FontError::Invalid(_))));
        // A directory cut short.
        assert!(matches!(TableDirectory::parse(&font[..20]), Err(FontError::Truncated { .. })));
    }

    #[test]
    fn directory_rejects_other_formats() {
        assert!(matches!(TableDirectory::parse(b"OTTO\0\0"), Err(FontError::Unsupported(_))));
        assert!(matches!(TableDirectory::parse(b"ttcf\0\0"), Err(FontError::Unsupported(_))));
        assert!(matches!(TableDirectory::parse(b"wOFF\0\0"), Err(FontError::Invalid(_))));
        assert!(TableDirectory::parse(b"true\0\0\0\0\0\0\0\0").is_ok());
    }

    #[test]
    fn checksums_skip_the_head_adjustment() {
        assert_eq!(table_checksum(&[0, 0, 0, 1, 0, 0, 0, 2], false), 3);
        // Trailing bytes are zero padded.
        assert_eq!(table_checksum(&[0, 0, 0, 1, 0xff], false), 0xff00_0001);
        // Wrapping sum.
        assert_eq!(table_checksum(&[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 2], false), 1);
        let h = head(1000, 0);
        let mut h2 = h.clone();
        h2[8..12].copy_from_slice(&[9, 9, 9, 9]);
        assert_eq!(table_checksum(&h, true), table_checksum(&h2, true));
        assert_ne!(table_checksum(&h, false), table_checksum(&h2, false));
    }

    #[test]
    fn head_fields_and_validation() {
        let h = Head::parse(&head(2048, 1)).unwrap();
        assert_eq!(h.units_per_em, 2048);
        assert_eq!(h.index_to_loc_format, 1);
        assert_eq!(h.font_revision, 1.5);
        assert_eq!((h.x_min, h.y_min, h.x_max, h.y_max), (-10, -20, 900, 800));
        assert_eq!(h.flags, 3);
        assert_eq!(h.lowest_rec_ppem, 8);
        assert_eq!(h.mac_style, 0);

        let mut bad = head(1000, 0);
        bad[12] = 0;
        assert!(Head::parse(&bad).unwrap_err().to_string().contains("magic"));
        assert!(Head::parse(&head(0, 0)).unwrap_err().to_string().contains("unitsPerEm"));
        assert!(Head::parse(&head(1000, 2)).unwrap_err().to_string().contains("indexToLocFormat"));
        let mut bad = head(1000, 0);
        bad[1] = 2;
        assert!(Head::parse(&bad).is_err());
        let mut bad = head(1000, 0);
        bad[53] = 1;
        assert!(Head::parse(&bad).unwrap_err().to_string().contains("glyphDataFormat"));
        assert!(matches!(Head::parse(&head(1000, 0)[..40]), Err(FontError::Truncated { .. })));
    }

    #[test]
    fn maxp_versions() {
        let m = Maxp::parse(&maxp(7)).unwrap();
        assert_eq!(m.num_glyphs, 7);
        assert_eq!(m.max_points, None);

        let mut v1 = vec![0, 1, 0, 0];
        v1.extend_from_slice(&be16(5));
        v1.extend_from_slice(&be16(40)); // maxPoints
        v1.extend_from_slice(&be16(3)); // maxContours
        v1.extend_from_slice(&[0; 20]);
        v1.extend_from_slice(&be16(2)); // maxComponentDepth
        let m = Maxp::parse(&v1).unwrap();
        assert_eq!((m.num_glyphs, m.max_points, m.max_contours, m.max_component_depth), (5, Some(40), Some(3), Some(2)));
        assert!(Maxp::parse(&v1[..20]).is_err());
        assert!(Maxp::parse(&maxp(0)).is_err());
        let mut bad = maxp(3);
        bad[1] = 9;
        assert!(Maxp::parse(&bad).is_err());
    }

    #[test]
    fn hhea_fields() {
        let h = Hhea::parse(&hhea(800, -200, 90, 4)).unwrap();
        assert_eq!((h.ascender, h.descender, h.line_gap, h.num_h_metrics), (800, -200, 90, 4));
        assert_eq!(h.advance_width_max, 1000);
        assert_eq!(h.line_height(), 1090);
        let mut bad = hhea(800, -200, 90, 4);
        bad[33] = 1;
        assert!(Hhea::parse(&bad).is_err());
        let mut bad = hhea(800, -200, 90, 4);
        bad[1] = 0;
        assert!(Hhea::parse(&bad).is_err());
        assert!(Hhea::parse(&hhea(1, 1, 1, 1)[..30]).is_err());
        assert_eq!(hhea(1, 1, 1, 1).len(), 36);
    }

    #[test]
    fn hmtx_shares_the_last_advance() {
        // Two full metrics, then one bare lsb for glyph 2.
        let mut data = Vec::new();
        for (adv, lsb) in [(500u16, 10i16), (600, -5)] {
            data.extend_from_slice(&adv.to_be_bytes());
            data.extend_from_slice(&lsb.to_be_bytes());
        }
        data.extend_from_slice(&33i16.to_be_bytes());
        let h = Hmtx::parse(&data, 2, 3).unwrap();
        assert_eq!(h.get(0), (500, 10));
        assert_eq!(h.get(1), (600, -5));
        assert_eq!(h.get(2), (600, 33));
        // Out of range glyph ids do not panic.
        assert_eq!(h.get(99), (600, 0));
        assert!(Hmtx::parse(&data, 0, 3).is_err());
        assert!(Hmtx::parse(&data, 4, 3).is_err());
        assert!(Hmtx::parse(&data[..9], 2, 3).is_err());
    }
}
