//! A parsed font: the raw bytes plus every table tiny-font reads.

use std::path::Path;

use crate::error::{FontError, Result};
use crate::glyf::{load_glyph, Glyph};
use crate::reader::slice;
use crate::tables::cmap::{Cmap, CmapChoice};
use crate::tables::kern::Kern;
use crate::tables::loca::Loca;
use crate::tables::{table_checksum, Head, Hhea, Hmtx, Maxp, TableDirectory};

/// A TrueType font held in memory with its tables parsed.
#[derive(Debug, Clone)]
pub struct Font {
    data: Vec<u8>,
    pub directory: TableDirectory,
    pub head: Head,
    pub maxp: Maxp,
    pub hhea: Hhea,
    pub hmtx: Hmtx,
    pub cmap: Cmap,
    pub cmap_choice: CmapChoice,
    pub loca: Loca,
    /// Kerning pairs (empty if the font has no `kern` table).
    pub kern: Kern,
    glyf: (usize, usize),
}

impl Font {
    /// Read and parse a font file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|e| FontError::Io(format!("{}: {e}", path.display())))?;
        Font::from_bytes(data)
    }

    /// Parse a font from its bytes.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let directory = TableDirectory::parse(&data)?;
        let table = |tag: &'static [u8; 4]| -> Result<&[u8]> {
            let name = std::str::from_utf8(tag).unwrap_or("????");
            let rec = directory.find(tag).ok_or(FontError::MissingTable(name))?;
            slice(&data, rec.offset as usize, rec.length as usize)
        };
        let head = Head::parse(table(b"head")?)?;
        let maxp = Maxp::parse(table(b"maxp")?)?;
        let hhea = Hhea::parse(table(b"hhea")?)?;
        let hmtx = Hmtx::parse(table(b"hmtx")?, hhea.num_h_metrics, maxp.num_glyphs)?;
        let (cmap, cmap_choice) = Cmap::parse(table(b"cmap")?)?;
        let loca = Loca::parse(table(b"loca")?, head.index_to_loc_format, maxp.num_glyphs)?;
        let glyf_rec = directory.find(b"glyf").ok_or(FontError::MissingTable("glyf"))?;
        let glyf = (glyf_rec.offset as usize, glyf_rec.length as usize);
        let kern = match directory.find(b"kern") {
            Some(_) => Kern::parse(table(b"kern")?)?,
            None => Kern::default(),
        };
        Ok(Font { data, directory, head, maxp, hhea, hmtx, cmap, cmap_choice, loca, kern, glyf })
    }

    /// The raw bytes of the font file.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The bytes of a table, if the font has it.
    pub fn table(&self, tag: &[u8; 4]) -> Option<&[u8]> {
        let rec = self.directory.find(tag)?;
        slice(&self.data, rec.offset as usize, rec.length as usize).ok()
    }

    pub fn units_per_em(&self) -> u16 {
        self.head.units_per_em
    }

    pub fn num_glyphs(&self) -> u16 {
        self.maxp.num_glyphs
    }

    /// Advance width and left side bearing of a glyph, in font units.
    pub fn h_metrics(&self, gid: u16) -> (u16, i16) {
        self.hmtx.get(gid)
    }

    /// The glyph for a character, or 0 (.notdef).
    pub fn glyph_index(&self, c: char) -> u16 {
        self.cmap.glyph_index(c as u32)
    }

    /// The raw `glyf` bytes of one glyph (empty for blank glyphs).
    pub fn glyph_data(&self, gid: u16) -> Result<&[u8]> {
        let (offset, len) = self.glyf;
        let range = self.loca.range(gid, len)?;
        Ok(&self.data[offset + range.start..offset + range.end])
    }

    /// The outline of a glyph in font units.
    pub fn glyph(&self, gid: u16) -> Result<Glyph> {
        load_glyph(gid, &|g| self.glyph_data(g))
    }

    /// Tables whose stored checksum does not match their contents.
    pub fn checksum_mismatches(&self) -> Vec<String> {
        self.directory
            .tables
            .iter()
            .filter(|rec| {
                let bytes = &self.data[rec.offset as usize..(rec.offset + rec.length) as usize];
                table_checksum(bytes, &rec.tag == b"head") != rec.checksum
            })
            .map(|rec| rec.name())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::cmap::tests::{ascii_format4, cmap_table};
    use crate::tables::testutil::*;

    pub const DEJAVU: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

    fn tiny() -> Vec<u8> {
        let mut hmtx = Vec::new();
        for _ in 0..2 {
            hmtx.extend_from_slice(&[0x01, 0xf4, 0, 0]);
        }
        let cmap = cmap_table(&[(3, 1, ascii_format4())]);
        let loca = vec![0, 0, 0, 0, 0, 2];
        sfnt(&[
            (b"cmap", cmap),
            (b"glyf", vec![0; 4]),
            (b"head", head(1000, 0)),
            (b"hhea", hhea(800, -200, 0, 2)),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp(2)),
        ])
    }

    #[test]
    fn parses_a_synthetic_font() {
        let f = Font::from_bytes(tiny()).unwrap();
        assert_eq!(f.units_per_em(), 1000);
        assert_eq!(f.num_glyphs(), 2);
        assert_eq!(f.h_metrics(1), (500, 0));
        assert!(f.table(b"hmtx").is_some());
        assert!(f.table(b"kern").is_none());
        assert!(f.kern.is_empty());
        assert_eq!(f.glyph_index('a'), 1);
        assert_eq!(f.glyph_data(0).unwrap(), &[] as &[u8]);
        assert_eq!(f.glyph_data(1).unwrap(), &[0u8, 0, 0, 0]);
        assert!(f.glyph_data(2).is_err());
        assert!(f.checksum_mismatches().is_empty());
        assert!(f.data().len() > 100);
    }

    #[test]
    fn missing_tables_are_named() {
        let font = sfnt(&[(b"head", head(1000, 0))]);
        assert_eq!(Font::from_bytes(font).unwrap_err(), FontError::MissingTable("maxp"));
        let mut no_glyf = tiny();
        // Rename the glyf table so it can't be found.
        let at = no_glyf.windows(4).position(|w| w == b"glyf").unwrap();
        no_glyf[at..at + 4].copy_from_slice(b"gly_");
        assert_eq!(Font::from_bytes(no_glyf).unwrap_err(), FontError::MissingTable("glyf"));
    }

    #[test]
    fn parses_dejavu_sans() {
        let f = Font::open(DEJAVU).unwrap();
        assert_eq!(f.units_per_em(), 2048);
        assert_eq!(f.num_glyphs(), 6253);
        assert_eq!(f.head.index_to_loc_format, 1);
        assert_eq!(f.hhea.ascender, 1901);
        assert_eq!(f.hhea.descender, -483);
        assert_eq!(f.directory.tables.len(), 20);
        assert!(f.checksum_mismatches().is_empty(), "{:?}", f.checksum_mismatches());
        assert_eq!(f.cmap_choice, CmapChoice { platform: 0, encoding: 4, format: 12 });
        assert_eq!(f.glyph_index('A'), 36);
        assert_eq!(f.glyph_index(' '), 3);
        assert_eq!(f.glyph_index('\u{E9}'), 171);
        assert!(f.glyph_data(f.glyph_index(' ')).unwrap().is_empty());
        assert!(!f.glyph_data(f.glyph_index('g')).unwrap().is_empty());
        assert!(f.glyph_data(6253).is_err());
        assert_eq!(f.kern.len(), 2727);
    }

    #[test]
    fn dejavu_format4_and_format12_agree_on_the_bmp() {
        let f = Font::open(DEJAVU).unwrap();
        let data = f.table(b"cmap").unwrap();
        // The (3, 1) subtable is format 4; find it and compare every BMP code.
        let mut r = crate::reader::Reader::new(data);
        r.skip(2).unwrap();
        let n = r.u16().unwrap();
        let mut f4 = None;
        for _ in 0..n {
            let (p, e, off) = (r.u16().unwrap(), r.u16().unwrap(), r.u32().unwrap() as usize);
            if (p, e) == (3, 1) {
                f4 = Some(Cmap::parse_format4(&data[off..]).unwrap());
            }
        }
        let f4 = f4.unwrap();
        for c in 0..0xffffu32 {
            assert_eq!(f4.glyph_index(c), f.cmap.glyph_index(c), "U+{c:04X}");
        }
        // Old Italic letter A (U+10300) lives past the BMP, only in format 12
        // (FreeType maps it to glyph 5373 too).
        assert_eq!(f.cmap.glyph_index(0x10300), 5373);
        assert_eq!(f.cmap.glyph_index(0x1F643), 5920);
        assert_eq!(f4.glyph_index(0x10300), 0);
        assert!(f.cmap.mapped_count() > 5000);
    }

    #[test]
    fn open_reports_missing_files() {
        let e = Font::open("/no/such/font.ttf").unwrap_err();
        assert!(matches!(e, FontError::Io(ref m) if m.contains("/no/such/font.ttf")));
    }

    #[test]
    fn every_truncation_is_an_error_not_a_panic() {
        let data = tiny();
        let dir = TableDirectory::parse(&data).unwrap();
        let end = dir.tables.iter().map(|t| (t.offset + t.length) as usize).max().unwrap();
        for n in 0..end {
            assert!(Font::from_bytes(data[..n].to_vec()).is_err(), "length {n}");
        }
    }
}
