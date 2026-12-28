//! A parsed font: the raw bytes plus every table tiny-font reads.

use std::path::Path;

use crate::error::{FontError, Result};
use crate::reader::slice;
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
        Ok(Font { data, directory, head, maxp, hhea, hmtx })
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
    use crate::tables::testutil::*;

    pub const DEJAVU: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

    fn tiny() -> Vec<u8> {
        let mut hmtx = Vec::new();
        for _ in 0..2 {
            hmtx.extend_from_slice(&[0x01, 0xf4, 0, 0]);
        }
        sfnt(&[(b"head", head(1000, 0)), (b"hhea", hhea(800, -200, 0, 2)), (b"hmtx", hmtx), (b"maxp", maxp(2))])
    }

    #[test]
    fn parses_a_synthetic_font() {
        let f = Font::from_bytes(tiny()).unwrap();
        assert_eq!(f.units_per_em(), 1000);
        assert_eq!(f.num_glyphs(), 2);
        assert_eq!(f.h_metrics(1), (500, 0));
        assert!(f.table(b"hmtx").is_some());
        assert!(f.table(b"glyf").is_none());
        assert!(f.checksum_mismatches().is_empty());
        assert!(f.data().len() > 100);
    }

    #[test]
    fn missing_tables_are_named() {
        let font = sfnt(&[(b"head", head(1000, 0))]);
        assert_eq!(Font::from_bytes(font).unwrap_err(), FontError::MissingTable("maxp"));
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
