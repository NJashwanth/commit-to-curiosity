//! A FLAC decoder: metadata, frames, every subframe type and stereo mode,
//! wasted bits, both Rice codings with escapes, CRC and MD5 checks, and
//! resynchronisation after damaged frames.

use crate::bits::{crc16, BitReader};
use crate::format::{ChannelMode, FrameHeader, MetadataBlock, StreamInfo};
use crate::{fmt_err, Audio, Error, Result};

/// The model a subframe used, as read from the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubKind {
    Constant,
    Verbatim,
    Fixed(u32),
    Lpc { order: u32, precision: u32, shift: u32 },
}

impl SubKind {
    pub fn label(&self) -> String {
        match self {
            SubKind::Constant => "CONSTANT".into(),
            SubKind::Verbatim => "VERBATIM".into(),
            SubKind::Fixed(o) => format!("FIXED {o}"),
            SubKind::Lpc { order, precision, shift } => format!("LPC {order} (q{precision} >>{shift})"),
        }
    }
}

/// What was inside one subframe, for `tflac explain` and the tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubInfo {
    pub kind: SubKind,
    pub wasted: u32,
    pub bits: u64,
    /// Partition order, Rice parameters (None = escaped) and whether the
    /// 5-bit parameter coding was used.
    pub partition_order: u32,
    pub params: Vec<Option<u32>>,
    pub rice2: bool,
    /// Quantized LPC coefficients (empty for other models).
    pub coefs: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameInfo {
    pub header: FrameHeader,
    pub offset: usize,
    pub bytes: usize,
    pub subframes: Vec<SubInfo>,
}

#[derive(Debug, Clone)]
pub struct Decoded {
    pub info: StreamInfo,
    pub blocks: Vec<MetadataBlock>,
    pub audio: Audio,
    pub frames: Vec<FrameInfo>,
    /// Byte offset of the first frame.
    pub audio_offset: usize,
    /// Damaged stretches skipped (resilient mode only).
    pub errors: Vec<(usize, Error)>,
    /// Whether STREAMINFO's MD5 was checked and matched (None if it is zero).
    pub md5_ok: Option<bool>,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Skip damaged frames instead of failing; missing samples become silence.
    pub resilient: bool,
    /// Check the MD5 signature when there is one.
    pub check_md5: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { resilient: false, check_md5: true }
    }
}

/// Parse the stream marker and metadata. Returns (STREAMINFO, other blocks,
/// offset of the first frame).
pub fn read_metadata(data: &[u8]) -> Result<(StreamInfo, Vec<MetadataBlock>, usize)> {
    let mut p = 0usize;
    // Tolerate an ID3v2 tag in front, as libFLAC does.
    if data.len() >= 10 && &data[0..3] == b"ID3" {
        let sz = data[6..10].iter().fold(0usize, |a, &b| (a << 7) | (b & 0x7f) as usize);
        p = 10 + sz;
    }
    if data.len() < p + 4 || &data[p..p + 4] != b"fLaC" {
        return fmt_err("no fLaC marker");
    }
    p += 4;
    let mut info = None;
    let mut blocks = Vec::new();
    loop {
        if p + 4 > data.len() {
            return Err(Error::Eof);
        }
        let last = data[p] & 0x80 != 0;
        let kind = data[p] & 0x7f;
        let len = ((data[p + 1] as usize) << 16) | ((data[p + 2] as usize) << 8) | data[p + 3] as usize;
        p += 4;
        if p + len > data.len() {
            return Err(Error::Eof);
        }
        let body = &data[p..p + len];
        if kind == 0 {
            if info.is_some() {
                return fmt_err("second STREAMINFO");
            }
            info = Some(StreamInfo::parse(body)?);
        } else if kind == 127 {
            return fmt_err("invalid metadata block type 127");
        } else {
            if info.is_none() {
                return fmt_err("first metadata block is not STREAMINFO");
            }
            blocks.push(MetadataBlock { kind, body: body.to_vec() });
        }
        p += len;
        if last {
            break;
        }
    }
    match info {
        Some(i) => Ok((i, blocks, p)),
        None => fmt_err("no STREAMINFO"),
    }
}

fn read_residual(r: &mut BitReader, blocksize: u32, order: u32, out: &mut Vec<i64>, info: &mut SubInfo) -> Result<()> {
    let method = r.read(2)?;
    if method > 1 {
        return fmt_err("reserved residual coding method");
    }
    let (pbits, escape) = if method == 0 { (4, 15) } else { (5, 31) };
    let porder = r.read(4)?;
    let parts = 1u32 << porder;
    if !blocksize.is_multiple_of(parts) || (blocksize >> porder) < order {
        return fmt_err("partition order too high for block");
    }
    info.partition_order = porder;
    info.rice2 = method == 1;
    let per = blocksize >> porder;
    for p in 0..parts {
        let n = if p == 0 { per - order } else { per };
        let k = r.read(pbits)?;
        if k == escape {
            let raw = r.read(5)?;
            info.params.push(None);
            for _ in 0..n {
                out.push(r.read_signed(raw)?);
            }
        } else {
            info.params.push(Some(k));
            for _ in 0..n {
                out.push(r.read_rice(k)?);
            }
        }
    }
    Ok(())
}

/// Undo a fixed predictor in place: `s` holds warm-up samples then residuals.
pub fn restore_fixed(s: &mut [i64], order: usize) {
    let n = s.len();
    match order {
        0 => {}
        1 => (1..n).for_each(|i| s[i] += s[i - 1]),
        2 => (2..n).for_each(|i| s[i] += 2 * s[i - 1] - s[i - 2]),
        3 => (3..n).for_each(|i| s[i] += 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3]),
        _ => (4..n).for_each(|i| s[i] += 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4]),
    }
}

/// Undo an LPC predictor in place.
pub fn restore_lpc(s: &mut [i64], coefs: &[i64], shift: u32) {
    let order = coefs.len();
    for i in order..s.len() {
        let mut acc = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            acc += c * s[i - 1 - j];
        }
        s[i] += acc >> shift;
    }
}

fn read_subframe(r: &mut BitReader, bps: u32, blocksize: u32) -> Result<(Vec<i64>, SubInfo)> {
    let start = r.bit_pos();
    if r.read(1)? != 0 {
        return fmt_err("subframe padding bit set");
    }
    let t = r.read(6)?;
    let mut wasted = 0;
    if r.read(1)? == 1 {
        wasted = r.read_unary()? + 1;
        if wasted >= bps {
            return fmt_err("wasted bits not below sample size");
        }
    }
    let bps = bps - wasted;
    let n = blocksize as usize;
    let mut info = SubInfo { kind: SubKind::Verbatim, wasted, bits: 0, partition_order: 0, params: vec![], rice2: false, coefs: vec![] };
    let mut s = Vec::with_capacity(n);
    match t {
        0 => {
            info.kind = SubKind::Constant;
            let v = r.read_signed(bps)?;
            s.resize(n, v);
        }
        1 => {
            for _ in 0..n {
                s.push(r.read_signed(bps)?);
            }
        }
        8..=12 => {
            let order = t - 8;
            if order > blocksize {
                return fmt_err("fixed order above block size");
            }
            info.kind = SubKind::Fixed(order);
            for _ in 0..order {
                s.push(r.read_signed(bps)?);
            }
            read_residual(r, blocksize, order, &mut s, &mut info)?;
            restore_fixed(&mut s, order as usize);
        }
        32..=63 => {
            let order = t - 31;
            if order > blocksize {
                return fmt_err("LPC order above block size");
            }
            for _ in 0..order {
                s.push(r.read_signed(bps)?);
            }
            let precision = r.read(4)? + 1;
            if precision == 16 {
                return fmt_err("invalid LPC coefficient precision");
            }
            let shift = r.read_signed(5)?;
            if shift < 0 {
                return fmt_err("negative LPC shift");
            }
            let coefs: Vec<i64> = (0..order).map(|_| r.read_signed(precision)).collect::<Result<_>>()?;
            info.kind = SubKind::Lpc { order, precision, shift: shift as u32 };
            info.coefs = coefs.clone();
            read_residual(r, blocksize, order, &mut s, &mut info)?;
            restore_lpc(&mut s, &coefs, shift as u32);
        }
        _ => return fmt_err(format!("reserved subframe type {t}")),
    }
    if wasted > 0 {
        s.iter_mut().for_each(|v| *v <<= wasted);
    }
    info.bits = r.bit_pos() - start;
    Ok((s, info))
}

/// Decode one frame starting at `data[start]`. Returns the samples per
/// channel and the frame's description.
pub fn decode_frame(data: &[u8], start: usize, si: &StreamInfo) -> Result<(Vec<Vec<i64>>, FrameInfo)> {
    let mut r = BitReader::new(&data[start..]);
    let h = FrameHeader::parse(&mut r, &data[start..], 0, Some(si))?;
    let nch = h.mode.channels();
    if nch != si.channels {
        return fmt_err("channel count differs from STREAMINFO");
    }
    let mut chans = Vec::with_capacity(nch as usize);
    let mut subs = Vec::with_capacity(nch as usize);
    for c in 0..nch as usize {
        let extra = (h.mode.side_index() == Some(c)) as u32;
        let (s, info) = read_subframe(&mut r, h.bits_per_sample + extra, h.blocksize)?;
        chans.push(s);
        subs.push(info);
    }
    r.align();
    let end = r.byte_pos();
    let crc = r.read(16)? as u16;
    if crc16(&data[start..start + end]) != crc {
        return Err(Error::Crc("frame"));
    }
    match h.mode {
        ChannelMode::Independent(_) => {}
        ChannelMode::LeftSide => {
            let (a, b) = chans.split_at_mut(1);
            a[0].iter().zip(b[0].iter_mut()).for_each(|(l, s)| *s = *l - *s);
        }
        ChannelMode::SideRight => {
            let (a, b) = chans.split_at_mut(1);
            a[0].iter_mut().zip(b[0].iter()).for_each(|(s, r)| *s += *r);
        }
        ChannelMode::MidSide => {
            let (a, b) = chans.split_at_mut(1);
            for (m, s) in a[0].iter_mut().zip(b[0].iter_mut()) {
                let mid = (*m << 1) | (*s & 1);
                let side = *s;
                *m = (mid + side) >> 1;
                *s = (mid - side) >> 1;
            }
        }
    }
    let info = FrameInfo { header: h, offset: start, bytes: end + 2, subframes: subs };
    Ok((chans, info))
}

fn next_sync(data: &[u8], from: usize) -> Option<usize> {
    (from..data.len().saturating_sub(1)).find(|&i| data[i] == 0xff && data[i + 1] & 0xfe == 0xf8)
}

/// Decode a whole FLAC file.
pub fn decode(data: &[u8], opt: Options) -> Result<Decoded> {
    let (info, blocks, audio_offset) = read_metadata(data)?;
    let nch = info.channels as usize;
    let mut chans: Vec<Vec<i32>> = vec![Vec::with_capacity(info.total_samples as usize); nch];
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    let mut pos = audio_offset;
    let lo = -(1i64 << (info.bits_per_sample - 1));
    let hi = (1i64 << (info.bits_per_sample - 1)) - 1;
    while pos < data.len() {
        match decode_frame(data, pos, &info) {
            Ok((s, f)) => {
                if f.header.bits_per_sample != info.bits_per_sample || f.header.sample_rate != info.sample_rate {
                    let e = Error::Format("frame sample size or rate differs from STREAMINFO".into());
                    if !opt.resilient {
                        return Err(e);
                    }
                    errors.push((pos, e));
                    pos = next_sync(data, pos + 1).unwrap_or(data.len());
                    continue;
                }
                let first = if f.header.variable { f.header.number } else { f.header.number * info.min_blocksize as u64 };
                if opt.resilient && (first as usize) > chans[0].len() && f.header.variable == frames.last().map_or(f.header.variable, |x: &FrameInfo| x.header.variable) {
                    // Fill a gap left by skipped frames with silence.
                    let gap = first as usize - chans[0].len();
                    chans.iter_mut().for_each(|c| c.extend(std::iter::repeat_n(0, gap)));
                }
                for (c, v) in chans.iter_mut().zip(s) {
                    for x in v {
                        if x < lo || x > hi {
                            return fmt_err("decoded sample outside the sample size");
                        }
                        c.push(x as i32);
                    }
                }
                pos += f.bytes;
                frames.push(f);
            }
            Err(e) => {
                if !opt.resilient {
                    return Err(e);
                }
                errors.push((pos, e));
                pos = next_sync(data, pos + 1).unwrap_or(data.len());
            }
        }
    }
    let audio = Audio { sample_rate: info.sample_rate, bits_per_sample: info.bits_per_sample, channels: chans };
    if !opt.resilient && info.total_samples != 0 && info.total_samples != audio.len() as u64 {
        return fmt_err(format!("STREAMINFO says {} samples, frames hold {}", info.total_samples, audio.len()));
    }
    let md5_ok = if opt.check_md5 && info.md5 != [0; 16] { Some(audio.md5() == info.md5) } else { None };
    if md5_ok == Some(false) && !opt.resilient {
        return Err(Error::Md5);
    }
    Ok(Decoded { info, blocks, audio, frames, audio_offset, errors, md5_ok })
}
