//! tiny-flac: the Free Lossless Audio Codec from scratch.
//!
//! * [`bits`]: MSB-first bit reader and writer, CRC-8 and CRC-16
//! * [`md5`]: MD5, for the STREAMINFO signature
//! * [`wav`]: a WAV reader and writer (PCM and WAVE_FORMAT_EXTENSIBLE)
//! * [`format`]: STREAMINFO, metadata blocks and frame headers
//! * [`decode`]: a decoder for every subframe type, stereo mode and bit depth
//! * [`window`], [`lpc`], [`fixed`], [`rice`]: the encoder's signal models
//! * [`encode`]: an encoder that follows libFLAC's model search
//! * [`varblock`]: a variable block size search libFLAC does not do

pub mod bits;
pub mod decode;
pub mod encode;
pub mod fixed;
pub mod format;
pub mod lpc;
pub mod md5;
pub mod rice;
pub mod varblock;
pub mod wav;
pub mod window;

/// Errors from reading or writing streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The input ended in the middle of something.
    Eof,
    /// The input is not what the format allows; the message says what.
    Format(String),
    /// A frame's CRC did not match.
    Crc(&'static str),
    /// The decoded audio does not match the MD5 in STREAMINFO.
    Md5,
    /// Something the encoder cannot represent.
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Eof => write!(f, "unexpected end of input"),
            Error::Format(m) => write!(f, "bad stream: {m}"),
            Error::Crc(w) => write!(f, "{w} CRC mismatch"),
            Error::Md5 => write!(f, "MD5 of decoded audio does not match STREAMINFO"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn fmt_err<T>(m: impl Into<String>) -> Result<T> {
    Err(Error::Format(m.into()))
}

/// PCM audio: one vector of samples per channel, all the same length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Audio {
    pub sample_rate: u32,
    pub bits_per_sample: u32,
    pub channels: Vec<Vec<i32>>,
}

impl Audio {
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, |c| c.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// MD5 of the samples interleaved little-endian in (bps+7)/8 bytes each,
    /// the way FLAC defines its signature.
    pub fn md5(&self) -> [u8; 16] {
        let bytes = self.bits_per_sample.div_ceil(8) as usize;
        let mut m = md5::Md5::new();
        let n = self.len();
        let mut buf = Vec::with_capacity(4096 * bytes * self.channels.len());
        for i in 0..n {
            for c in &self.channels {
                let v = c[i].to_le_bytes();
                buf.extend_from_slice(&v[..bytes]);
            }
            if buf.len() >= 1 << 16 {
                m.update(&buf);
                buf.clear();
            }
        }
        m.update(&buf);
        m.finish()
    }
}
