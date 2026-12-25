//! Zstandard dictionaries: either raw content, or the formatted kind with a
//! magic number, an ID, entropy tables, three repeat offsets and content.

use crate::decode::Entropy;
use crate::error::{Error, Result};
use crate::fse;
use crate::huffman;
use crate::tables::*;

pub const DICT_MAGIC: u32 = 0xEC30_A437;

#[derive(Clone)]
pub struct Dictionary {
    pub id: u32,
    pub content: Vec<u8>,
    pub entropy: Entropy,
    /// The encoder-side view of the same tables, when the dictionary had them.
    pub formatted: bool,
}

impl Dictionary {
    /// Parse a dictionary file. Anything without the magic is raw content.
    pub fn parse(d: &[u8]) -> Result<Dictionary> {
        if d.len() < 8 || u32::from_le_bytes(d[..4].try_into().unwrap()) != DICT_MAGIC {
            return Ok(Self::raw(d.to_vec()));
        }
        let id = u32::from_le_bytes(d[4..8].try_into().unwrap());
        let mut p = 8;
        let (huf, used) = huffman::read_tree(&d[p..])?;
        p += used;
        let mut ent = Entropy {
            huf: Some(huf),
            ..Default::default()
        };
        let (n, l, u) = fse::read_ncount(&d[p..], OF_MAX, OF_MAX_LOG)?;
        ent.of = Some(fse::build_dtable(&n, l)?);
        p += u;
        let (n, l, u) = fse::read_ncount(&d[p..], ML_MAX, ML_MAX_LOG)?;
        ent.ml = Some(fse::build_dtable(&n, l)?);
        p += u;
        let (n, l, u) = fse::read_ncount(&d[p..], LL_MAX, LL_MAX_LOG)?;
        ent.ll = Some(fse::build_dtable(&n, l)?);
        p += u;
        if d.len() < p + 12 {
            return Err(Error::Truncated("dictionary repeat offsets"));
        }
        for k in 0..3 {
            ent.reps[k] = u32::from_le_bytes(d[p + 4 * k..p + 4 * k + 4].try_into().unwrap());
        }
        p += 12;
        let content = d[p..].to_vec();
        for &r in &ent.reps {
            if r == 0 || r as usize > content.len() {
                return Err(Error::Corrupt(
                    "dictionary repeat offset outside its content",
                ));
            }
        }
        Ok(Dictionary {
            id,
            content,
            entropy: ent,
            formatted: true,
        })
    }

    pub fn raw(content: Vec<u8>) -> Dictionary {
        Dictionary {
            id: 0,
            content,
            entropy: Entropy::default(),
            formatted: false,
        }
    }
}
