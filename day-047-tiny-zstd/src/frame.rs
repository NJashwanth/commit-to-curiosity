//! Frame headers: magic numbers, the descriptor byte, window size, dictionary
//! ID and content size.

use crate::error::{Error, Result};

pub const MAGIC: u32 = 0xFD2F_B528;
pub const SKIPPABLE_MASK: u32 = 0xFFFF_FFF0;
pub const SKIPPABLE: u32 = 0x184D_2A50;
pub const MAX_BLOCK: usize = 128 * 1024;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameHeader {
    pub window_size: u64,
    pub content_size: Option<u64>,
    pub dict_id: u32,
    pub checksum: bool,
    pub single_segment: bool,
    pub header_len: usize,
}

/// Parse a frame header that starts after the 4 magic bytes.
pub fn parse_header(d: &[u8]) -> Result<FrameHeader> {
    let &desc = d.first().ok_or(Error::Truncated("frame header"))?;
    let fcs_flag = desc >> 6;
    let single = desc & 0x20 != 0;
    if desc & 0x08 != 0 {
        return Err(Error::Corrupt("reserved bit set in frame header"));
    }
    let checksum = desc & 0x04 != 0;
    let did_size = [0usize, 1, 2, 4][(desc & 3) as usize];
    let fcs_size = match fcs_flag {
        0 => usize::from(single),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let len = 1 + usize::from(!single) + did_size + fcs_size;
    if d.len() < len {
        return Err(Error::Truncated("frame header"));
    }
    let mut p = 1;
    let mut window_size = 0u64;
    if !single {
        let wd = d[p];
        p += 1;
        let exp = (wd >> 3) as u32;
        let mant = (wd & 7) as u64;
        let log = 10 + exp;
        if log > 41 {
            return Err(Error::TooLarge("window log above 41"));
        }
        let base = 1u64 << log;
        window_size = base + (base / 8) * mant;
    }
    let mut dict_id = 0u32;
    for k in 0..did_size {
        dict_id |= (d[p + k] as u32) << (8 * k);
    }
    p += did_size;
    let mut fcs = 0u64;
    for k in 0..fcs_size {
        fcs |= (d[p + k] as u64) << (8 * k);
    }
    if fcs_size == 2 {
        fcs += 256;
    }
    let content_size = if fcs_size > 0 { Some(fcs) } else { None };
    if single {
        window_size = fcs;
    }
    Ok(FrameHeader {
        window_size,
        content_size,
        dict_id,
        checksum,
        single_segment: single,
        header_len: len,
    })
}

/// Write a frame header (including the magic number).
pub fn write_header(
    out: &mut Vec<u8>,
    content_size: u64,
    window_log: u32,
    dict_id: u32,
    checksum: bool,
) {
    out.extend_from_slice(&MAGIC.to_le_bytes());
    let single = content_size <= (1u64 << window_log);
    let (fcs_flag, fcs_size) = if single && content_size < 256 {
        (0u8, 1usize)
    } else if (256..65536 + 256).contains(&content_size) {
        (1, 2)
    } else if content_size <= u32::MAX as u64 {
        (2, 4)
    } else {
        (3, 8)
    };
    let (did_flag, did_size) = match dict_id {
        0 => (0u8, 0usize),
        1..=0xFF => (1, 1),
        0x100..=0xFFFF => (2, 2),
        _ => (3, 4),
    };
    out.push((fcs_flag << 6) | (u8::from(single) << 5) | (u8::from(checksum) << 2) | did_flag);
    if !single {
        out.push(((window_log - 10) << 3) as u8);
    }
    out.extend_from_slice(&dict_id.to_le_bytes()[..did_size]);
    let v = if fcs_size == 2 {
        content_size - 256
    } else {
        content_size
    };
    out.extend_from_slice(&v.to_le_bytes()[..fcs_size]);
}
