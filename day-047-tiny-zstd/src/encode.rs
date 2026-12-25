//! The encoder: blocks of up to 128 KiB, literals as raw, RLE, Huffman or
//! treeless Huffman, and sequences with each of the three codes coded by
//! whichever of predefined, RLE, a new FSE table or the previous table is
//! cheapest. Blocks that do not shrink are stored raw.

use crate::bits::BitWriter;
use crate::dict::Dictionary;
use crate::frame::{self, MAX_BLOCK};
use crate::fse::{self, CState, CTable};
use crate::huffman::{self, HufCTable};
use crate::matcher::{level_params, offset_value, Matcher, Params, Seq};
use crate::tables::*;
use crate::xxhash::xxh64;

#[derive(Clone, Debug)]
pub struct Options {
    pub level: i32,
    pub checksum: bool,
    /// Override the level's window log (10..=27).
    pub window_log: Option<u32>,
    /// Write the dictionary ID into the frame header.
    pub dict_id: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            level: 3,
            checksum: true,
            window_log: None,
            dict_id: true,
        }
    }
}

/// Entropy state the decoder will hold after each compressed block.
#[derive(Clone, Default)]
struct EncEntropy {
    huf: Option<HufCTable>,
    ll: Option<CTable>,
    of: Option<CTable>,
    ml: Option<CTable>,
    reps: [u32; 3],
}

/// Counters for `tzstd compress -v`.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub blocks: [usize; 3],
    pub sequences: usize,
    pub literals: usize,
    pub lit_modes: [usize; 4],
    pub seq_modes: [[usize; 4]; 3],
}

pub fn compress(data: &[u8], level: i32) -> Vec<u8> {
    compress_with(
        data,
        &Options {
            level,
            ..Default::default()
        },
        None,
    )
    .0
}

pub fn compress_with(data: &[u8], opts: &Options, dict: Option<&Dictionary>) -> (Vec<u8>, Stats) {
    let mut params: Params = level_params(opts.level);
    if let Some(w) = opts.window_log {
        params.window_log = w.clamp(10, 27);
    }
    // never use a window much larger than the input
    while params.window_log > 10 && (1usize << (params.window_log - 1)) >= data.len() {
        params.window_log -= 1;
    }
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    let dict_id = dict
        .map(|d| if opts.dict_id { d.id } else { 0 })
        .unwrap_or(0);
    frame::write_header(
        &mut out,
        data.len() as u64,
        params.window_log,
        dict_id,
        opts.checksum,
    );

    let dlen = dict.map(|d| d.content.len()).unwrap_or(0);
    let mut buf = Vec::with_capacity(dlen + data.len());
    if let Some(d) = dict {
        buf.extend_from_slice(&d.content);
    }
    buf.extend_from_slice(data);

    let mut ent = EncEntropy {
        reps: [1, 4, 8],
        ..Default::default()
    };
    if let Some(d) = dict {
        ent.reps = d.entropy.reps;
        if d.formatted {
            ent.huf = d
                .entropy
                .huf
                .as_ref()
                .map(|h| HufCTable::from_weights(&h.weights));
            ent.ll = d
                .entropy
                .ll
                .as_ref()
                .and_then(|t| fse::build_ctable(&t.norm, t.log).ok());
            ent.of = d
                .entropy
                .of
                .as_ref()
                .and_then(|t| fse::build_ctable(&t.norm, t.log).ok());
            ent.ml = d
                .entropy
                .ml
                .as_ref()
                .and_then(|t| fse::build_ctable(&t.norm, t.log).ok());
        }
    }
    // matches may reach into the dictionary whatever the frame's window says
    // (decoders bound offsets by the dictionary plus the frame so far)
    let mut mparams = params;
    if dlen > 0 {
        while (1usize << mparams.window_log) < buf.len() && mparams.window_log < 27 {
            mparams.window_log += 1;
        }
    }
    let mut m = Matcher::new(mparams, buf.len());
    m.insert_upto(&buf, dlen);
    let mut stats = Stats::default();
    let (mut seqs, mut lits) = (Vec::new(), Vec::new());
    let mut pos = dlen;
    if data.is_empty() {
        write_block_header(&mut out, true, 0, 0);
    }
    while pos < buf.len() {
        let end = (pos + MAX_BLOCK).min(buf.len());
        let last = end == buf.len();
        let raw = &buf[pos..end];
        if raw.iter().all(|&c| c == raw[0]) && raw.len() > 1 {
            write_block_header(&mut out, last, 1, raw.len());
            out.push(raw[0]);
            stats.blocks[1] += 1;
            m.insert_upto(&buf, end);
        } else {
            m.reps = ent.reps;
            m.block(&buf, pos, end, &mut seqs, &mut lits);
            let mut trial = ent.clone();
            let mut st = Stats::default();
            let body = encode_block(&lits, &seqs, &mut trial, &mut st);
            if body.len() < raw.len() {
                write_block_header(&mut out, last, 2, body.len());
                out.extend_from_slice(&body);
                ent = trial;
                stats.blocks[2] += 1;
                stats.sequences += st.sequences;
                stats.literals += st.literals;
                for k in 0..4 {
                    stats.lit_modes[k] += st.lit_modes[k];
                    for t in 0..3 {
                        stats.seq_modes[t][k] += st.seq_modes[t][k];
                    }
                }
            } else {
                write_block_header(&mut out, last, 0, raw.len());
                out.extend_from_slice(raw);
                stats.blocks[0] += 1;
            }
        }
        pos = end;
    }
    if opts.checksum {
        out.extend_from_slice(&(xxh64(data, 0) as u32).to_le_bytes());
    }
    (out, stats)
}

fn write_block_header(out: &mut Vec<u8>, last: bool, btype: u32, size: usize) {
    let h = u32::from(last) | (btype << 1) | ((size as u32) << 3);
    out.extend_from_slice(&h.to_le_bytes()[..3]);
}

fn raw_literals_header(out: &mut Vec<u8>, ltype: u8, n: usize) {
    if n < 32 {
        out.push(ltype | ((n as u8) << 3));
    } else if n < 4096 {
        out.push(ltype | (1 << 2) | ((n as u8 & 15) << 4));
        out.push((n >> 4) as u8);
    } else {
        out.push(ltype | (3 << 2) | ((n as u8 & 15) << 4));
        out.push((n >> 4) as u8);
        out.push((n >> 12) as u8);
    }
}

/// Huffman-coded literals with a header; None if the layout does not fit.
fn huffman_literals(lits: &[u8], t: &HufCTable, tree: Option<&[u8]>) -> Option<Vec<u8>> {
    let n = lits.len();
    let single = n < 256;
    let streams = if single {
        t.encode_stream(lits)
    } else {
        t.encode_four(lits)?
    };
    let csize = streams.len() + tree.map_or(0, |x| x.len());
    let big = n.max(csize);
    let (sf, hl, bits) = if single {
        if big >= 1024 {
            return None;
        }
        (0u64, 3, 10)
    } else if big < 1024 {
        (1, 3, 10)
    } else if big < 16384 {
        (2, 4, 14)
    } else if big < 262144 {
        (3, 5, 18)
    } else {
        return None;
    };
    let ltype: u64 = if tree.is_some() { 2 } else { 3 };
    let v = ltype | (sf << 2) | ((n as u64) << 4) | ((csize as u64) << (4 + bits));
    let mut out = v.to_le_bytes()[..hl].to_vec();
    if let Some(tr) = tree {
        out.extend_from_slice(tr);
    }
    out.extend_from_slice(&streams);
    Some(out)
}

fn encode_literals(lits: &[u8], ent: &mut EncEntropy, st: &mut Stats) -> Vec<u8> {
    let n = lits.len();
    let mut best = Vec::with_capacity(n + 3);
    raw_literals_header(&mut best, 0, n);
    best.extend_from_slice(lits);
    let mut mode = 0;
    if n > 0 && lits.iter().all(|&c| c == lits[0]) {
        let mut v = Vec::new();
        raw_literals_header(&mut v, 1, n);
        v.push(lits[0]);
        st.lit_modes[1] += 1;
        return v;
    }
    let mut new_table = None;
    if n >= 32 {
        let mut counts = vec![0u32; 256];
        for &c in lits {
            counts[c as usize] += 1;
        }
        let t = HufCTable::from_lengths(&huffman::code_lengths(&counts, huffman::MAX_BITS));
        let tree = t.write_tree();
        if let Some(v) = huffman_literals(lits, &t, Some(&tree)) {
            if v.len() < best.len() {
                best = v;
                mode = 2;
                new_table = Some(t);
            }
        }
        if let Some(prev) = &ent.huf {
            if prev.covers(&counts) {
                if let Some(v) = huffman_literals(lits, prev, None) {
                    if v.len() <= best.len() {
                        best = v;
                        mode = 3;
                        new_table = None;
                    }
                }
            }
        }
    }
    if let Some(t) = new_table {
        ent.huf = Some(t);
    }
    st.lit_modes[mode] += 1;
    best
}

/// Choose a mode for one code stream. Returns (mode, table, header bytes).
fn choose_table(
    counts: &[u32],
    prev: &Option<CTable>,
    default: (&[i16], u32),
    max_log: u32,
    nseq: usize,
) -> (u8, CTable, Vec<u8>) {
    let present: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    if present.len() == 1 && nseq > 2 {
        let s = present[0];
        let mut norm = vec![0i16; s + 1];
        norm[s] = 1;
        let t = CTable {
            log: 0,
            states: vec![0],
            tt: vec![Default::default(); s + 1],
            norm,
        };
        return (1, t, vec![s as u8]);
    }
    let mut best: (f64, u8, Option<CTable>, Vec<u8>) = (f64::INFINITY, 0, None, Vec::new());
    if let Some(c) = fse::cost_bits(counts, default.0, default.1) {
        best = (c, 0, None, Vec::new());
    }
    if let Some(p) = prev {
        if let Some(c) = fse::cost_bits(counts, &p.norm, p.log) {
            if c < best.0 {
                best = (c, 3, Some(p.clone()), Vec::new());
            }
        }
    }
    let lo = (usize::BITS - present.len().leading_zeros()).max(5);
    let hi = max_log.min((usize::BITS - nseq.leading_zeros()).max(5) + 1);
    for log in lo..=hi.max(lo) {
        if log > max_log {
            break;
        }
        let norm = fse::normalize(counts, log);
        let header = fse::write_ncount(&norm, log);
        let c = fse::cost_bits(counts, &norm, log).unwrap() + 8.0 * header.len() as f64;
        if c < best.0 {
            let t = fse::build_ctable(&norm, log).unwrap();
            best = (c, 2, Some(t), header);
        }
    }
    let t = match best.2 {
        Some(t) => t,
        None => fse::build_ctable(default.0, default.1).unwrap(),
    };
    (best.1, t, best.3)
}

fn encode_block(lits: &[u8], seqs: &[Seq], ent: &mut EncEntropy, st: &mut Stats) -> Vec<u8> {
    let mut out = encode_literals(lits, ent, st);
    st.literals += lits.len();
    st.sequences += seqs.len();
    let n = seqs.len();
    if n < 128 {
        out.push(n as u8);
    } else if n < 0x7F00 {
        out.push(((n >> 8) + 128) as u8);
        out.push(n as u8);
    } else {
        out.push(255);
        out.extend_from_slice(&((n - 0x7F00) as u16).to_le_bytes());
    }
    if n == 0 {
        return out;
    }
    let mut llc = Vec::with_capacity(n);
    let mut mlc = Vec::with_capacity(n);
    let mut ofc = Vec::with_capacity(n);
    let mut ofv = Vec::with_capacity(n);
    let (mut llh, mut mlh, mut ofh) = (vec![0u32; 36], vec![0u32; 53], vec![0u32; 32]);
    for s in seqs {
        let v = offset_value(s.off, s.ll, &mut ent.reps);
        let (a, b, c) = (ll_code(s.ll), ml_code(s.ml), of_code(v));
        llh[a] += 1;
        mlh[b] += 1;
        ofh[c] += 1;
        llc.push(a as u8);
        mlc.push(b as u8);
        ofc.push(c as u8);
        ofv.push(v);
    }
    let (llm, llt, llhdr) =
        choose_table(&llh, &ent.ll, (&LL_DEFAULT, LL_DEFAULT_LOG), LL_MAX_LOG, n);
    let (ofm, oft, ofhdr) =
        choose_table(&ofh, &ent.of, (&OF_DEFAULT, OF_DEFAULT_LOG), OF_MAX_LOG, n);
    let (mlm, mlt, mlhdr) =
        choose_table(&mlh, &ent.ml, (&ML_DEFAULT, ML_DEFAULT_LOG), ML_MAX_LOG, n);
    st.seq_modes[0][llm as usize] += 1;
    st.seq_modes[1][ofm as usize] += 1;
    st.seq_modes[2][mlm as usize] += 1;
    out.push((llm << 6) | (ofm << 4) | (mlm << 2));
    out.extend_from_slice(&llhdr);
    out.extend_from_slice(&ofhdr);
    out.extend_from_slice(&mlhdr);

    let mut w = BitWriter::with_capacity(n * 4);
    let last = n - 1;
    let mut sml = CState::init(&mlt, mlc[last]);
    let mut sof = CState::init(&oft, ofc[last]);
    let mut sll = CState::init(&llt, llc[last]);
    let extras = |w: &mut BitWriter, i: usize| {
        let s = &seqs[i];
        w.add(
            (s.ll - LL_CODES[llc[i] as usize].0) as u64,
            LL_CODES[llc[i] as usize].1 as u32,
        );
        w.add(
            (s.ml - ML_CODES[mlc[i] as usize].0) as u64,
            ML_CODES[mlc[i] as usize].1 as u32,
        );
        w.add((ofv[i] - (1 << ofc[i])) as u64, ofc[i] as u32);
    };
    extras(&mut w, last);
    for i in (0..last).rev() {
        sof.encode(&oft, &mut w, ofc[i]);
        sml.encode(&mlt, &mut w, mlc[i]);
        sll.encode(&llt, &mut w, llc[i]);
        extras(&mut w, i);
    }
    sml.flush(&mlt, &mut w);
    sof.flush(&oft, &mut w);
    sll.flush(&llt, &mut w);
    out.extend_from_slice(&w.close());
    ent.ll = Some(llt);
    ent.of = Some(oft);
    ent.ml = Some(mlt);
    out
}
