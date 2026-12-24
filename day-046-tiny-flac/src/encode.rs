//! A FLAC encoder that follows libFLAC 1.4's model search step for step:
//! wasted bits, constant and verbatim baselines, the fixed-order guess,
//! windowed LPC with Levinson-Durbin, the order guess, coefficient
//! quantization, partitioned Rice estimates, and mid/side selection.
//! The `exact` options go beyond libFLAC with true bit counts and escapes.

use crate::bits::{crc16, BitWriter};
use crate::format::{vorbis_comment, write_file, ChannelMode, FrameHeader, MetadataBlock, StreamInfo};
use crate::rice::{self, Rice};
use crate::window::{self, Apodization};
use crate::{fixed, lpc, Audio, Error, Result};

pub const LIBFLAC_VENDOR: &str = "reference libFLAC 1.4.3 20230623";
pub const VENDOR: &str = "tiny-flac 0.1.0";

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub blocksize: usize,
    pub max_lpc_order: usize,
    /// Coefficient precision in bits; 0 picks libFLAC's default.
    pub qlp_precision: u32,
    pub qlp_search: bool,
    pub exhaustive: bool,
    pub min_partition: u32,
    pub max_partition: u32,
    pub mid_side: bool,
    pub loose_mid_side: bool,
    pub apodizations: Vec<Apodization>,
    /// Count Rice bits exactly and search parameters (not libFLAC).
    pub exact_rice: bool,
    /// Allow escaped (raw) partitions (with exact_rice).
    pub escapes: bool,
    pub vendor: String,
    /// VORBIS_COMMENT entries ("NAME=value").
    pub comments: Vec<String>,
    /// Bytes of PADDING to add (None for no PADDING block).
    pub padding: Option<usize>,
    /// Threads for the per-channel searches (the output is the same for any count).
    pub threads: usize,
}

impl Config {
    /// The settings flac 1.4.3 uses for -0 to -8.
    pub fn level(level: u32) -> Config {
        let (bs, lpc, ms, loose, part, apod) = match level {
            0 => (1152, 0, false, false, 3, "tukey(5e-1)"),
            1 => (1152, 0, true, true, 3, "tukey(5e-1)"),
            2 => (1152, 0, true, false, 3, "tukey(5e-1)"),
            3 => (4096, 6, false, false, 4, "tukey(5e-1)"),
            4 => (4096, 8, true, true, 4, "tukey(5e-1)"),
            5 => (4096, 8, true, false, 5, "tukey(5e-1)"),
            6 => (4096, 8, true, false, 6, "subdivide_tukey(2)"),
            7 => (4096, 12, true, false, 6, "subdivide_tukey(2)"),
            _ => (4096, 12, true, false, 6, "subdivide_tukey(3)"),
        };
        Config {
            blocksize: bs,
            max_lpc_order: lpc,
            qlp_precision: 0,
            qlp_search: false,
            exhaustive: false,
            min_partition: 0,
            max_partition: part,
            mid_side: ms,
            loose_mid_side: loose,
            apodizations: apod.split(';').filter_map(Apodization::parse).collect(),
            exact_rice: false,
            escapes: false,
            vendor: VENDOR.into(),
            comments: Vec::new(),
            padding: None,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(4),
        }
    }

    fn qlp_precision_for(&self, bps: u32, blocksize: usize) -> u32 {
        if self.qlp_precision != 0 {
            return self.qlp_precision;
        }
        if bps < 16 {
            (2 + bps / 2).max(5)
        } else if bps == 16 {
            match blocksize {
                0..=192 => 7,
                193..=384 => 8,
                385..=576 => 9,
                577..=1152 => 10,
                1153..=2304 => 11,
                2305..=4608 => 12,
                _ => 13,
            }
        } else if blocksize <= 384 {
            13
        } else if blocksize <= 1152 {
            14
        } else {
            15
        }
    }
}

/// A coded subframe, ready to write.
#[derive(Debug, Clone)]
pub enum Model {
    Constant,
    Verbatim,
    Fixed(usize),
    Lpc { coefs: Vec<i32>, precision: u32, shift: u32 },
}

#[derive(Debug, Clone)]
pub struct Subframe {
    pub model: Model,
    pub wasted: u32,
    pub bps: u32,
    /// The signal after removing wasted bits.
    pub signal: Vec<i64>,
    pub residual: Vec<i64>,
    pub rice: Option<Rice>,
    /// libFLAC's size estimate in bits (exact when exact_rice is set).
    pub bits: u64,
}

impl Subframe {
    pub fn write(&self, w: &mut BitWriter) {
        w.write(0, 1);
        let t = match &self.model {
            Model::Constant => 0,
            Model::Verbatim => 1,
            Model::Fixed(o) => 8 + *o as u32,
            Model::Lpc { coefs, .. } => 31 + coefs.len() as u32,
        };
        w.write(t, 6);
        if self.wasted > 0 {
            w.write(1, 1);
            w.write_unary(self.wasted - 1);
        } else {
            w.write(0, 1);
        }
        let n = self.signal.len();
        match &self.model {
            Model::Constant => w.write_signed(self.signal[0], self.bps),
            Model::Verbatim => self.signal.iter().for_each(|&v| w.write_signed(v, self.bps)),
            Model::Fixed(o) => {
                self.signal[..*o].iter().for_each(|&v| w.write_signed(v, self.bps));
                rice::write(w, &self.residual, n, *o, self.rice.as_ref().unwrap());
            }
            Model::Lpc { coefs, precision, shift } => {
                let o = coefs.len();
                self.signal[..o].iter().for_each(|&v| w.write_signed(v, self.bps));
                w.write(precision - 1, 4);
                w.write(*shift, 5);
                coefs.iter().for_each(|&c| w.write_signed(c as i64, *precision));
                rice::write(w, &self.residual, n, o, self.rice.as_ref().unwrap());
            }
        }
    }
}

fn wasted_bits(s: &[i64]) -> u32 {
    let x = s.iter().fold(0i64, |a, &v| a | v);
    if x == 0 { 0 } else { x.trailing_zeros() }
}

const HEADER_BITS: u64 = 1 + 6 + 1;

/// Per-encoder state that persists across frames.
pub struct Encoder {
    pub cfg: Config,
    pub bps: u32,
    pub sample_rate: u32,
    pub channels: usize,
    windows: Vec<(usize, Vec<Vec<Vec<f32>>>)>,
    loose_count: u32,
    loose_frames: u32,
    last_mode: ChannelMode,
}

impl Encoder {
    pub fn new(cfg: Config, sample_rate: u32, bps: u32, channels: usize) -> Result<Self> {
        if !(4..=32).contains(&bps) {
            return Err(Error::Unsupported(format!("{bps} bits per sample")));
        }
        if channels == 0 || channels > 8 {
            return Err(Error::Unsupported(format!("{channels} channels")));
        }
        if cfg.blocksize < 16 || cfg.blocksize > 65535 || cfg.max_lpc_order > 32 {
            return Err(Error::Unsupported("block size or LPC order out of range".into()));
        }
        let loose_frames = ((sample_rate as f64 * 0.4 / cfg.blocksize as f64 + 0.5) as u32).max(1);
        Ok(Encoder { cfg, bps, sample_rate, channels, windows: Vec::new(), loose_count: 0, loose_frames, last_mode: ChannelMode::Independent(channels as u32) })
    }

    fn windows_for(&mut self, n: usize) -> Vec<Vec<Vec<f32>>> {
        if let Some((_, w)) = self.windows.iter().find(|(l, _)| *l == n) {
            return w.clone();
        }
        let ws: Vec<Vec<Vec<f32>>> = self.cfg.apodizations.iter().map(|a| window::windows(a, n)).collect();
        self.windows.push((n, ws.clone()));
        ws
    }

    /// Autocorrelations to try, in libFLAC's order. For subdivide_tukey(n)
    /// that is the root window, then for each depth b = 2..n the b partial
    /// windows of length n/b and (from depth 3) after each one its
    /// "punchout": the root's autocorrelation minus the partial's. libFLAC
    /// subtracts only the first max_order lags, so the last lag keeps the
    /// partial window's value; we do the same.
    fn lpc_candidates(&self, s: &[i64], max_order: usize, ws: &[Vec<Vec<f32>>]) -> Vec<Vec<f64>> {
        let n = s.len();
        let apods = &self.cfg.apodizations;
        let lag = max_order + 1;
        let mut out = Vec::new();
        for (a, ap) in apods.iter().enumerate() {
            if let Apodization::SubdivideTukey { parts, .. } = ap {
                let w = &ws[a][0];
                let root = lpc::autocorrelation(&lpc::window_data(s, w), lag);
                out.push(root.clone());
                let mut prev = root.clone();
                for b in 2..=*parts as usize {
                    if n / b <= 32 {
                        // libFLAC skips one step per too-small depth
                        continue;
                    }
                    let cs: Vec<usize> = if b == 2 { vec![0, 2] } else { (0..2 * b).collect() };
                    for c in cs {
                        if c % 2 == 0 {
                            let x = lpc::window_data_partial(s, w, n, n / b / 2, (c / 2 * n) / b, n / b);
                            prev = lpc::autocorrelation(&x, lag);
                        } else {
                            for i in 0..max_order {
                                prev[i] = root[i] - prev[i];
                            }
                        }
                        out.push(prev.clone());
                    }
                }
            } else {
                for w in &ws[a] {
                    out.push(lpc::autocorrelation(&lpc::window_data(s, w), lag));
                }
            }
        }
        out
    }

    fn rice_for(&self, res: &[i64], n: usize, order: usize, limit: u32, maxp: u32) -> Rice {
        if self.cfg.exact_rice {
            rice::choose_exact(res, n, order, limit, self.cfg.min_partition, maxp, self.cfg.escapes)
        } else {
            rice::choose_libflac(res, n, order, limit, self.cfg.min_partition, maxp)
        }
    }

    /// libFLAC's process_subframe_: the smallest of verbatim, constant,
    /// fixed and LPC candidates by estimated size.
    pub fn best_subframe(&mut self, raw: &[i64], bps_in: u32, maxp: u32) -> Subframe {
        let ws = if self.cfg.max_lpc_order > 0 { self.windows_for(raw.len()) } else { Vec::new() };
        self.search(raw, bps_in, maxp, &ws)
    }

    /// The model search for one subframe, given the windows for its length.
    fn search(&self, raw: &[i64], bps_in: u32, maxp: u32, ws: &[Vec<Vec<f32>>]) -> Subframe {
        let n = raw.len();
        let mut wasted = wasted_bits(raw).min(bps_in);
        if wasted >= bps_in {
            wasted = 0;
        }
        let s: Vec<i64> = raw.iter().map(|&v| v >> wasted).collect();
        let bps = bps_in - wasted;
        let limit = if self.bps > 16 { 31 } else { 15 };
        let base = HEADER_BITS + wasted as u64;
        let mut best = Subframe { model: Model::Verbatim, wasted, bps, residual: Vec::new(), rice: None, bits: base + n as u64 * bps as u64, signal: s };
        if n <= 4 {
            return best;
        }
        let s = best.signal.clone();
        let (guess, fixed_bits) = fixed::guess_order(&s);
        if fixed_bits[1] == 0.0 && s.iter().all(|&v| v == s[0]) {
            let bits = base + bps as u64;
            if bits < best.bits {
                best = Subframe { model: Model::Constant, wasted, bps, residual: Vec::new(), rice: None, bits, signal: s };
            }
            return best;
        }
        let orders = if self.cfg.exhaustive { 0..=4usize } else { guess as usize..=guess as usize };
        for order in orders {
            if order >= n || fixed_bits[order] >= bps as f32 {
                continue;
            }
            let res = fixed::residual(&s, order);
            if res.iter().any(|&e| e < i32::MIN as i64 || e > i32::MAX as i64) {
                continue;
            }
            let r = self.rice_for(&res, n, order, limit, maxp);
            let bits = base + order as u64 * bps as u64 + r.bits;
            if bits < best.bits {
                best = Subframe { model: Model::Fixed(order), wasted, bps, residual: res, rice: Some(r), bits, signal: s.clone() };
            }
        }
        let max_lpc = self.cfg.max_lpc_order.min(n - 1);
        if max_lpc == 0 {
            return best;
        }
        let qprec = self.cfg.qlp_precision_for(self.bps, self.cfg.blocksize);
        for autoc in self.lpc_candidates(&s, max_lpc, ws) {
            if autoc[0] == 0.0 {
                continue;
            }
            let (coeffs, errors) = lpc::levinson(&autoc, max_lpc);
            let mut max_o = coeffs.len();
            let min_o = if self.cfg.exhaustive {
                1
            } else {
                let o = lpc::best_order(&errors, n, bps + if self.cfg.qlp_search { 5 } else { qprec });
                max_o = o;
                o
            };
            max_o = max_o.min(n - 1);
            for order in min_o..=max_o {
                if lpc::expected_bits(errors[order - 1], n - order) >= bps as f64 {
                    continue;
                }
                let (pmin, pmax) = if self.cfg.qlp_search {
                    let ilog = 31 - (order as u32).leading_zeros();
                    let mx = if bps <= 17 { (32 - bps as i32 - ilog as i32).min(15).max(5) as u32 } else { 15 };
                    (5, mx)
                } else {
                    (qprec, qprec)
                };
                for prec in pmin..=pmax {
                    let mut prec = prec;
                    if bps <= 17 {
                        let ilog = 31 - (order as u32).leading_zeros();
                        prec = prec.min((32 - bps - ilog).max(1));
                    }
                    let Some((q, shift)) = lpc::quantize(&coeffs[order - 1], prec) else { continue };
                    let Some(res) = lpc::residual(&s, &q, shift) else { continue };
                    let r = self.rice_for(&res, n, order, limit, maxp);
                    let bits = base + 4 + 5 + (bps as u64 + prec as u64) * order as u64 + r.bits;
                    if bits < best.bits {
                        best = Subframe { model: Model::Lpc { coefs: q, precision: prec, shift }, wasted, bps, residual: res, rice: Some(r), bits, signal: s.clone() };
                    }
                }
            }
        }
        best
    }

    /// Encode one block of samples (one slice per channel) into a frame.
    pub fn encode_frame(&mut self, block: &[&[i32]], number: u64, variable: bool) -> Vec<u8> {
        let n = block[0].len();
        let maxp = rice::max_partition_order(self.cfg.max_partition, n, 0);
        let chans: Vec<Vec<i64>> = block.iter().map(|c| c.iter().map(|&v| v as i64).collect()).collect();
        let stereo = self.channels == 2 && self.cfg.mid_side;
        let (do_ind, do_ms) = if stereo {
            if self.cfg.loose_mid_side && self.loose_count > 0 {
                let ind = matches!(self.last_mode, ChannelMode::Independent(_));
                (ind, !ind)
            } else {
                (true, true)
            }
        } else {
            (true, false)
        };
        let mut jobs: Vec<(Vec<i64>, u32)> = Vec::new();
        if do_ind {
            for c in &chans {
                jobs.push((c.clone(), self.bps));
            }
        }
        if do_ms {
            jobs.push((chans[0].iter().zip(&chans[1]).map(|(l, r)| (l + r) >> 1).collect(), self.bps));
            jobs.push((chans[0].iter().zip(&chans[1]).map(|(l, r)| l - r).collect(), self.bps + 1));
        }
        let ws = if self.cfg.max_lpc_order > 0 { self.windows_for(n) } else { Vec::new() };
        let mut results: Vec<Subframe> = jobs.iter().map(|(sig, b)| self.search(sig, *b, maxp, &ws)).collect();
        let ms: Vec<Subframe> = if do_ms { results.split_off(results.len() - 2) } else { Vec::new() };
        let ind = results;
        let mode = if do_ms {
            if self.cfg.loose_mid_side && self.loose_count > 0 {
                if matches!(self.last_mode, ChannelMode::Independent(_)) { ChannelMode::Independent(2) } else { ChannelMode::MidSide }
            } else {
                let bits = [ind[0].bits + ind[1].bits, ind[0].bits + ms[1].bits, ind[1].bits + ms[1].bits, ms[0].bits + ms[1].bits];
                let modes = [ChannelMode::Independent(2), ChannelMode::LeftSide, ChannelMode::SideRight, ChannelMode::MidSide];
                let mut best = 0;
                let step = if self.cfg.loose_mid_side { 3 } else { 1 };
                let mut ca = step;
                while ca <= 3 {
                    if bits[ca] < bits[best] {
                        best = ca;
                    }
                    ca += step;
                }
                modes[best]
            }
        } else {
            ChannelMode::Independent(self.channels as u32)
        };
        let subs: Vec<&Subframe> = match mode {
            ChannelMode::Independent(_) => ind.iter().collect(),
            ChannelMode::LeftSide => vec![&ind[0], &ms[1]],
            ChannelMode::SideRight => vec![&ms[1], &ind[1]],
            ChannelMode::MidSide => vec![&ms[0], &ms[1]],
        };
        let h = FrameHeader { variable, blocksize: n as u32, sample_rate: self.sample_rate, mode, bits_per_sample: self.bps, number };
        let mut w = BitWriter::new();
        h.write(&mut w);
        for s in subs {
            s.write(&mut w);
        }
        w.align();
        let crc = crc16(&w.bytes);
        w.write(crc as u32, 16);
        self.last_mode = mode;
        if self.cfg.loose_mid_side {
            self.loose_count += 1;
            if self.loose_count >= self.loose_frames {
                self.loose_count = 0;
            }
        }
        w.into_bytes()
    }
}

/// Encoded output plus the frame boundaries, for tests and studies.
pub struct Encoded {
    pub file: Vec<u8>,
    pub frame_offsets: Vec<usize>,
}

fn finish(a: &Audio, cfg: &Config, frames: Vec<Vec<u8>>, min_bs: usize, max_bs: usize) -> Encoded {
    let si = StreamInfo {
        min_blocksize: min_bs as u16,
        max_blocksize: max_bs as u16,
        min_framesize: frames.iter().map(|f| f.len()).min().unwrap_or(0) as u32,
        max_framesize: frames.iter().map(|f| f.len()).max().unwrap_or(0) as u32,
        sample_rate: a.sample_rate,
        channels: a.channels.len() as u32,
        bits_per_sample: a.bits_per_sample,
        total_samples: a.len() as u64,
        md5: a.md5(),
    };
    let mut blocks = vec![MetadataBlock { kind: 4, body: vorbis_comment(&cfg.vendor, &cfg.comments) }];
    if let Some(p) = cfg.padding {
        blocks.push(MetadataBlock { kind: 1, body: vec![0; p] });
    }
    let head = write_file(&si, &blocks, &[]);
    let mut file = head;
    let mut offs = Vec::with_capacity(frames.len());
    for f in frames {
        offs.push(file.len());
        file.extend_from_slice(&f);
    }
    Encoded { file, frame_offsets: offs }
}

/// Encode audio with fixed-size blocks, as libFLAC does. Frames are
/// independent unless loose mid/side is on, so they are spread over
/// `cfg.threads` threads; the output is the same for any thread count.
pub fn encode(a: &Audio, cfg: &Config) -> Result<Encoded> {
    let enc = Encoder::new(cfg.clone(), a.sample_rate, a.bits_per_sample, a.channels.len())?;
    let n = a.len();
    let bs = cfg.blocksize;
    let count = n.div_ceil(bs);
    let block = |i: usize| -> Vec<&[i32]> { a.channels.iter().map(|c| &c[i * bs..((i + 1) * bs).min(n)]).collect() };
    let threads = if cfg.loose_mid_side { 1 } else { cfg.threads.clamp(1, count.max(1)) };
    let frames: Vec<Vec<u8>> = if threads == 1 {
        let mut enc = enc;
        (0..count).map(|i| enc.encode_frame(&block(i), i as u64, false)).collect()
    } else {
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); count];
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let cfg = cfg.clone();
                    let block = &block;
                    sc.spawn(move || {
                        let mut e = Encoder::new(cfg, a.sample_rate, a.bits_per_sample, a.channels.len()).unwrap();
                        (t..count).step_by(threads).map(|i| (i, e.encode_frame(&block(i), i as u64, false))).collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in hs {
                for (i, f) in h.join().unwrap() {
                    out[i] = f;
                }
            }
        });
        out
    };
    Ok(finish(a, cfg, frames, bs, bs))
}

/// Encode with given block lengths (a variable block size stream).
pub fn encode_variable(a: &Audio, cfg: &Config, sizes: &[usize]) -> Result<Encoded> {
    let mut enc = Encoder::new(cfg.clone(), a.sample_rate, a.bits_per_sample, a.channels.len())?;
    let mut frames = Vec::new();
    let mut start = 0usize;
    for &sz in sizes {
        let block: Vec<&[i32]> = a.channels.iter().map(|c| &c[start..start + sz]).collect();
        frames.push(enc.encode_frame(&block, start as u64, true));
        start += sz;
    }
    if start != a.len() {
        return Err(Error::Unsupported("block sizes do not add up to the audio length".into()));
    }
    let body = if sizes.len() > 1 { &sizes[..sizes.len() - 1] } else { sizes };
    let min = body.iter().copied().min().unwrap_or(16);
    let max = sizes.iter().copied().max().unwrap_or(16);
    Ok(finish(a, cfg, frames, min, max))
}
