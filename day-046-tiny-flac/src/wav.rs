//! WAV reading and writing: 8 to 32-bit integer PCM, plain or
//! WAVE_FORMAT_EXTENSIBLE, any channel count.

use crate::{fmt_err, Audio, Error, Result};

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Parse a RIFF/WAVE file into per-channel samples.
pub fn read(data: &[u8]) -> Result<Audio> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return fmt_err("not a RIFF/WAVE file");
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16, u16)> = None; // tag, channels, rate, container bits, valid bits
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32le(data, pos + 4) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size).min(data.len());
        if id == b"fmt " {
            if size < 16 || body + 16 > data.len() {
                return fmt_err("short fmt chunk");
            }
            let mut tag = u16le(data, body);
            let channels = u16le(data, body + 2);
            let rate = u32le(data, body + 4);
            let bits = u16le(data, body + 14);
            let mut valid = bits;
            if tag == 0xfffe {
                if size < 40 || body + 40 > data.len() {
                    return fmt_err("short extensible fmt chunk");
                }
                let v = u16le(data, body + 18);
                if v != 0 {
                    valid = v;
                }
                tag = u16le(data, body + 24);
            }
            fmt = Some((tag, channels, rate, bits, valid));
        } else if id == b"data" {
            let (tag, channels, rate, bits, valid) = match fmt {
                Some(f) => f,
                None => return fmt_err("data chunk before fmt chunk"),
            };
            if tag != 1 {
                return Err(Error::Unsupported(format!("WAV format tag {tag} (only integer PCM)")));
            }
            if channels == 0 || !(8..=32).contains(&bits) || bits % 8 != 0 || valid > bits || valid < 4 {
                return Err(Error::Unsupported(format!("{channels} channels of {bits}-bit samples")));
            }
            let bytes = bits as usize / 8;
            let frame = bytes * channels as usize;
            let body = &data[body..end];
            let n = body.len() / frame;
            let mut chans = vec![Vec::with_capacity(n); channels as usize];
            let shift = bits - valid;
            for i in 0..n {
                for (c, ch) in chans.iter_mut().enumerate() {
                    let o = i * frame + c * bytes;
                    let v: i32 = match bytes {
                        1 => body[o] as i32 - 128,
                        2 => i16::from_le_bytes([body[o], body[o + 1]]) as i32,
                        3 => ((u32::from_le_bytes([0, body[o], body[o + 1], body[o + 2]])) as i32) >> 8,
                        _ => i32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]),
                    };
                    ch.push(v >> shift);
                }
            }
            return Ok(Audio { sample_rate: rate, bits_per_sample: valid as u32, channels: chans });
        }
        pos = body + size + (size & 1);
    }
    fmt_err("no data chunk")
}

/// The channel mask of a WAVE_FORMAT_EXTENSIBLE file, if it is one. flac
/// keeps it as a WAVEFORMATEXTENSIBLE_CHANNEL_MASK comment.
pub fn channel_mask(data: &[u8]) -> Option<u32> {
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let size = u32le(data, pos + 4) as usize;
        if &data[pos..pos + 4] == b"fmt " {
            let b = pos + 8;
            if size >= 40 && b + 24 <= data.len() && u16le(data, b) == 0xfffe {
                return Some(u32le(data, b + 20));
            }
            return None;
        }
        pos = pos + 8 + size + (size & 1);
    }
    None
}

/// Write audio as WAV. Like flac, it uses WAVE_FORMAT_EXTENSIBLE for more
/// than two channels or for sample sizes that are not 8 or 16 bits.
pub fn write(a: &Audio) -> Vec<u8> {
    let bps = a.bits_per_sample;
    let container = bps.div_ceil(8) * 8;
    let bytes = (container / 8) as usize;
    let nch = a.channels.len();
    let n = a.len();
    let extensible = nch > 2 || (bps != 8 && bps != 16) || container != bps;
    let data_len = n * nch * bytes;
    let fmt_len: u32 = if extensible { 40 } else { 16 };
    let mut out = Vec::with_capacity(data_len + 80);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + 8 + fmt_len + 8 + data_len as u32 + (data_len as u32 & 1)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&fmt_len.to_le_bytes());
    out.extend_from_slice(&(if extensible { 0xfffeu16 } else { 1 }).to_le_bytes());
    out.extend_from_slice(&(nch as u16).to_le_bytes());
    out.extend_from_slice(&a.sample_rate.to_le_bytes());
    out.extend_from_slice(&(a.sample_rate * (nch * bytes) as u32).to_le_bytes());
    out.extend_from_slice(&((nch * bytes) as u16).to_le_bytes());
    out.extend_from_slice(&(container as u16).to_le_bytes());
    if extensible {
        out.extend_from_slice(&22u16.to_le_bytes());
        out.extend_from_slice(&(bps as u16).to_le_bytes());
        let mask: u32 = match nch {
            1 => 0x4,
            2 => 0x3,
            3 => 0x7,
            4 => 0x33,
            5 => 0x607,
            6 => 0x60f,
            7 => 0x70f,
            8 => 0x63f,
            _ => 0,
        };
        out.extend_from_slice(&mask.to_le_bytes());
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    let shift = container - bps;
    for i in 0..n {
        for c in &a.channels {
            let v = c[i] << shift;
            match bytes {
                1 => out.push((v + 128) as u8),
                _ => out.extend_from_slice(&v.to_le_bytes()[..bytes]),
            }
        }
    }
    if data_len & 1 == 1 {
        out.push(0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_depths() {
        for (bps, nch) in [(8, 1), (16, 2), (24, 2), (32, 1), (12, 3), (20, 6)] {
            let max = (1i64 << (bps - 1)) - 1;
            let chans: Vec<Vec<i32>> = (0..nch)
                .map(|c| (0..101).map(|i| (((i * 7919 + c * 31) as i64 % (2 * max + 1)) - max) as i32).collect())
                .collect();
            let a = Audio { sample_rate: 44100, bits_per_sample: bps, channels: chans };
            let w = write(&a);
            assert_eq!(read(&w).unwrap(), a, "{bps} bits {nch} ch");
            assert_eq!(channel_mask(&w).is_some(), nch > 2 || bps != 16 && bps != 8);
        }
    }

    #[test]
    fn rejects_junk() {
        assert!(read(b"RIFX").is_err());
        assert!(read(b"RIFF\0\0\0\0WAVEdata\0\0\0\0").is_err());
        let mut w = write(&Audio { sample_rate: 8000, bits_per_sample: 16, channels: vec![vec![1, 2]] });
        w[20] = 3; // float
        assert!(read(&w).is_err());
        assert!(read(b"RIFF\0\0\0\0WAVEfmt \x04\0\0\0abcd").is_err());
        assert!(read(b"RIFF\0\0\0\0WAVE").is_err());
    }
}
