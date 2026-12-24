//! Container-level structures: STREAMINFO, metadata blocks and frame headers.

use crate::bits::{crc8, BitReader, BitWriter};
use crate::{fmt_err, Error, Result};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StreamInfo {
    pub min_blocksize: u16,
    pub max_blocksize: u16,
    pub min_framesize: u32,
    pub max_framesize: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub total_samples: u64,
    pub md5: [u8; 16],
}

impl StreamInfo {
    pub fn parse(b: &[u8]) -> Result<Self> {
        if b.len() < 34 {
            return fmt_err("STREAMINFO shorter than 34 bytes");
        }
        let mut r = BitReader::new(b);
        let mut s = StreamInfo {
            min_blocksize: r.read(16)? as u16,
            max_blocksize: r.read(16)? as u16,
            min_framesize: r.read(24)?,
            max_framesize: r.read(24)?,
            sample_rate: r.read(20)?,
            channels: r.read(3)? + 1,
            bits_per_sample: r.read(5)? + 1,
            total_samples: r.read64(36)?,
            md5: [0; 16],
        };
        s.md5.copy_from_slice(&b[18..34]);
        if s.bits_per_sample < 4 {
            return fmt_err("bits per sample below 4");
        }
        Ok(s)
    }

    pub fn write(&self, w: &mut BitWriter) {
        w.write(self.min_blocksize as u32, 16);
        w.write(self.max_blocksize as u32, 16);
        w.write(self.min_framesize, 24);
        w.write(self.max_framesize, 24);
        w.write(self.sample_rate, 20);
        w.write(self.channels - 1, 3);
        w.write(self.bits_per_sample - 1, 5);
        w.write64(self.total_samples, 36);
        for b in self.md5 {
            w.write(b as u32, 8);
        }
    }
}

/// One metadata block, kept as its raw body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataBlock {
    pub kind: u8,
    pub body: Vec<u8>,
}

impl MetadataBlock {
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            0 => "STREAMINFO",
            1 => "PADDING",
            2 => "APPLICATION",
            3 => "SEEKTABLE",
            4 => "VORBIS_COMMENT",
            5 => "CUESHEET",
            6 => "PICTURE",
            _ => "unknown",
        }
    }
}

/// Build a VORBIS_COMMENT body.
pub fn vorbis_comment(vendor: &str, comments: &[String]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    b.extend_from_slice(vendor.as_bytes());
    b.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for c in comments {
        b.extend_from_slice(&(c.len() as u32).to_le_bytes());
        b.extend_from_slice(c.as_bytes());
    }
    b
}

/// Parse a VORBIS_COMMENT body into (vendor, comments).
pub fn parse_vorbis_comment(b: &[u8]) -> Result<(String, Vec<String>)> {
    let mut p = 0usize;
    let mut take = |n: usize| -> Result<&[u8]> {
        if p + n > b.len() {
            return Err(Error::Eof);
        }
        p += n;
        Ok(&b[p - n..p])
    };
    let len = |s: &[u8]| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize;
    let vl = len(take(4)?);
    let vendor = String::from_utf8_lossy(take(vl)?).into_owned();
    let n = len(take(4)?);
    let mut out = Vec::new();
    for _ in 0..n {
        let l = len(take(4)?);
        out.push(String::from_utf8_lossy(take(l)?).into_owned());
    }
    Ok((vendor, out))
}

/// Channel assignment of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelMode {
    Independent(u32),
    LeftSide,
    SideRight,
    MidSide,
}

impl ChannelMode {
    pub fn channels(self) -> u32 {
        match self {
            ChannelMode::Independent(n) => n,
            _ => 2,
        }
    }
    pub fn code(self) -> u32 {
        match self {
            ChannelMode::Independent(n) => n - 1,
            ChannelMode::LeftSide => 8,
            ChannelMode::SideRight => 9,
            ChannelMode::MidSide => 10,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ChannelMode::Independent(_) => "independent",
            ChannelMode::LeftSide => "left/side",
            ChannelMode::SideRight => "side/right",
            ChannelMode::MidSide => "mid/side",
        }
    }
    /// Which subframe carries the side channel (one extra bit), if any.
    pub fn side_index(self) -> Option<usize> {
        match self {
            ChannelMode::Independent(_) => None,
            ChannelMode::LeftSide | ChannelMode::MidSide => Some(1),
            ChannelMode::SideRight => Some(0),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeader {
    /// Variable block size streams number frames by first sample.
    pub variable: bool,
    pub blocksize: u32,
    pub sample_rate: u32,
    pub mode: ChannelMode,
    pub bits_per_sample: u32,
    /// Frame number (fixed block size) or first sample number (variable).
    pub number: u64,
}

impl FrameHeader {
    /// Parse a header; `si` fills in values the header defers to STREAMINFO.
    pub fn parse(r: &mut BitReader, frame: &[u8], start: usize, si: Option<&StreamInfo>) -> Result<Self> {
        let sync = r.read(15)?;
        if sync != 0x7ffc {
            return fmt_err("no frame sync");
        }
        let variable = r.read(1)? == 1;
        let bs_code = r.read(4)?;
        let sr_code = r.read(4)?;
        let ch_code = r.read(4)?;
        let ss_code = r.read(3)?;
        if r.read(1)? != 0 {
            return fmt_err("reserved bit set in frame header");
        }
        let number = r.read_utf8()?;
        let blocksize = match bs_code {
            0 => return fmt_err("reserved block size code"),
            1 => 192,
            2..=5 => 576 << (bs_code - 2),
            6 => r.read(8)? + 1,
            7 => r.read(16)? + 1,
            _ => 256 << (bs_code - 8),
        };
        let sample_rate = match sr_code {
            0 => match si {
                Some(s) => s.sample_rate,
                None => return fmt_err("sample rate deferred to STREAMINFO"),
            },
            1 => 88200,
            2 => 176400,
            3 => 192000,
            4 => 8000,
            5 => 16000,
            6 => 22050,
            7 => 24000,
            8 => 32000,
            9 => 44100,
            10 => 48000,
            11 => 96000,
            12 => r.read(8)? * 1000,
            13 => r.read(16)?,
            14 => r.read(16)? * 10,
            _ => return fmt_err("invalid sample rate code"),
        };
        let mode = match ch_code {
            0..=7 => ChannelMode::Independent(ch_code + 1),
            8 => ChannelMode::LeftSide,
            9 => ChannelMode::SideRight,
            10 => ChannelMode::MidSide,
            _ => return fmt_err("reserved channel assignment"),
        };
        let bits_per_sample = match ss_code {
            0 => match si {
                Some(s) => s.bits_per_sample,
                None => return fmt_err("sample size deferred to STREAMINFO"),
            },
            1 => 8,
            2 => 12,
            4 => 16,
            5 => 20,
            6 => 24,
            7 => 32,
            _ => return fmt_err("reserved sample size code"),
        };
        let end = r.byte_pos();
        let crc = r.read(8)? as u8;
        if crc8(&frame[start..end]) != crc {
            return Err(Error::Crc("frame header"));
        }
        Ok(FrameHeader { variable, blocksize, sample_rate, mode, bits_per_sample, number })
    }

    /// Write the header the way libFLAC does, codes and hints included.
    pub fn write(&self, w: &mut BitWriter) {
        let start = w.bytes.len();
        debug_assert!(w.is_aligned());
        w.write(0xfff8 | self.variable as u32, 16);
        let (bs_code, bs_hint) = match self.blocksize {
            192 => (1, 0),
            576 => (2, 0),
            1152 => (3, 0),
            2304 => (4, 0),
            4608 => (5, 0),
            256 => (8, 0),
            512 => (9, 0),
            1024 => (10, 0),
            2048 => (11, 0),
            4096 => (12, 0),
            8192 => (13, 0),
            16384 => (14, 0),
            32768 => (15, 0),
            b if b <= 256 => (6, 6),
            _ => (7, 7),
        };
        let sr = self.sample_rate;
        let (sr_code, sr_hint) = match sr {
            88200 => (1, 0),
            176400 => (2, 0),
            192000 => (3, 0),
            8000 => (4, 0),
            16000 => (5, 0),
            22050 => (6, 0),
            24000 => (7, 0),
            32000 => (8, 0),
            44100 => (9, 0),
            48000 => (10, 0),
            96000 => (11, 0),
            _ if sr <= 255000 && sr.is_multiple_of(1000) => (12, 12),
            _ if sr <= 655350 && sr.is_multiple_of(10) => (14, 14),
            _ if sr <= 0xffff => (13, 13),
            _ => (0, 0),
        };
        let ss_code = match self.bits_per_sample {
            8 => 1,
            12 => 2,
            16 => 4,
            20 => 5,
            24 => 6,
            32 => 7,
            _ => 0,
        };
        w.write(bs_code, 4);
        w.write(sr_code, 4);
        w.write(self.mode.code(), 4);
        w.write(ss_code, 3);
        w.write(0, 1);
        w.write_utf8(self.number);
        match bs_hint {
            6 => w.write(self.blocksize - 1, 8),
            7 => w.write(self.blocksize - 1, 16),
            _ => {}
        }
        match sr_hint {
            12 => w.write(sr / 1000, 8),
            13 => w.write(sr, 16),
            14 => w.write(sr / 10, 16),
            _ => {}
        }
        let crc = crc8(&w.bytes[start..]);
        w.write(crc as u32, 8);
    }
}

/// Assemble a complete file: marker, STREAMINFO, the given blocks, frames.
pub fn write_file(si: &StreamInfo, blocks: &[MetadataBlock], frames: &[u8]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write(u32::from_be_bytes(*b"fLaC"), 32);
    w.write(blocks.is_empty() as u32, 1);
    w.write(0, 7);
    w.write(34, 24);
    si.write(&mut w);
    for (i, b) in blocks.iter().enumerate() {
        w.write((i + 1 == blocks.len()) as u32, 1);
        w.write(b.kind as u32, 7);
        w.write(b.body.len() as u32, 24);
        for &x in &b.body {
            w.write(x as u32, 8);
        }
    }
    let mut out = w.into_bytes();
    out.extend_from_slice(frames);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_all_codes() {
        let si = StreamInfo { sample_rate: 44100, bits_per_sample: 16, ..Default::default() };
        for &bs in &[192u32, 576, 1152, 2304, 4608, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 1, 100, 256, 257, 4000, 65536] {
            for &sr in &[88200u32, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 11000, 37800, 11025, 700000] {
                for &bps in &[8u32, 12, 16, 20, 24, 32, 17] {
                    for mode in [ChannelMode::Independent(1), ChannelMode::Independent(8), ChannelMode::LeftSide, ChannelMode::SideRight, ChannelMode::MidSide] {
                        let h = FrameHeader { variable: bs == 100, blocksize: bs, sample_rate: sr, mode, bits_per_sample: bps, number: bs as u64 * 1000 };
                        let mut w = BitWriter::new();
                        h.write(&mut w);
                        let b = w.into_bytes();
                        let si2 = StreamInfo { sample_rate: sr, bits_per_sample: bps, ..si.clone() };
                        let mut r = BitReader::new(&b);
                        assert_eq!(FrameHeader::parse(&mut r, &b, 0, Some(&si2)).unwrap(), h);
                    }
                }
            }
        }
        let mut w = BitWriter::new();
        FrameHeader { variable: false, blocksize: 4096, sample_rate: 44100, mode: ChannelMode::MidSide, bits_per_sample: 16, number: 3 }.write(&mut w);
        let mut b = w.into_bytes();
        let last = b.len() - 1;
        b[last] ^= 1;
        assert_eq!(FrameHeader::parse(&mut BitReader::new(&b), &b, 0, None), Err(Error::Crc("frame header")));
    }

    #[test]
    fn bad_headers() {
        let si = StreamInfo { sample_rate: 44100, bits_per_sample: 16, ..Default::default() };
        for b in [[0xff, 0xf8, 0x00, 0x08, 0x00], [0xff, 0xf8, 0x1f, 0x08, 0x00], [0xff, 0xf8, 0x1b, 0x08, 0x00], [0xff, 0xf8, 0x19, 0xb6, 0x00], [0xff, 0xf8, 0x19, 0x0e, 0x00], [0xff, 0xf8, 0x19, 0x09, 0x00], [0xff, 0xf0, 0x19, 0x08, 0x00]] {
            assert!(FrameHeader::parse(&mut BitReader::new(&b), &b, 0, Some(&si)).is_err());
        }
        let b = [0xff, 0xf8, 0x10, 0x00, 0x00];
        assert!(FrameHeader::parse(&mut BitReader::new(&b), &b, 0, None).is_err());
        assert!(StreamInfo::parse(&[0; 20]).is_err());
        let (v, c) = parse_vorbis_comment(&vorbis_comment("x", &["A=b".into()])).unwrap();
        assert_eq!((v.as_str(), c.len()), ("x", 1));
        assert!(parse_vorbis_comment(&[9, 0, 0, 0]).is_err());
    }
}
