//! The decoder: frames, blocks, literals, sequences and dictionaries.

use crate::bits::BackReader;
use crate::dict::Dictionary;
use crate::error::{Error, Result};
use crate::frame::{self, FrameHeader, MAX_BLOCK};
use crate::fse::{self, DState, DTable};
use crate::huffman::{self, HufDTable};
use crate::tables::*;
use crate::xxhash::xxh64;

/// What one block looked like, for `tzstd explain`.
#[derive(Clone, Debug, Default)]
pub struct BlockInfo {
    pub kind: &'static str,
    pub compressed_size: usize,
    pub regenerated: usize,
    pub literals_mode: &'static str,
    pub literals: usize,
    pub literal_bytes: usize,
    pub streams: usize,
    pub huffman_bits: u32,
    pub sequences: usize,
    pub modes: [&'static str; 3],
    pub logs: [u32; 3],
    pub repeat_offsets_used: usize,
    pub matched: usize,
}

#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    pub header: FrameHeader,
    pub offset: usize,
    pub size: usize,
    pub skippable: bool,
    pub blocks: Vec<BlockInfo>,
}

/// Tables and offsets that carry from block to block within a frame.
#[derive(Clone)]
pub struct Entropy {
    pub huf: Option<HufDTable>,
    pub ll: Option<DTable>,
    pub of: Option<DTable>,
    pub ml: Option<DTable>,
    pub reps: [u32; 3],
}

impl Default for Entropy {
    fn default() -> Self {
        Entropy {
            huf: None,
            ll: None,
            of: None,
            ml: None,
            reps: [1, 4, 8],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub max_window: u64,
    pub max_output: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_window: 1 << 31,
            max_output: 1 << 40,
        }
    }
}

/// Decompress every frame in `src` (skippable frames are skipped).
pub fn decompress(src: &[u8], dict: Option<&Dictionary>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    decompress_into(src, dict, Limits::default(), &mut out, None)?;
    Ok(out)
}

/// Decompress and report the structure of each frame and block.
pub fn explain(src: &[u8], dict: Option<&Dictionary>) -> Result<(Vec<u8>, Vec<FrameInfo>)> {
    let mut out = Vec::new();
    let mut info = Vec::new();
    decompress_into(src, dict, Limits::default(), &mut out, Some(&mut info))?;
    Ok((out, info))
}

pub fn decompress_into(
    src: &[u8],
    dict: Option<&Dictionary>,
    limits: Limits,
    out: &mut Vec<u8>,
    mut info: Option<&mut Vec<FrameInfo>>,
) -> Result<()> {
    let mut p = 0;
    if src.is_empty() {
        return Err(Error::Truncated("no frame"));
    }
    while p < src.len() {
        if src.len() - p < 4 {
            return Err(Error::Truncated("frame magic"));
        }
        let magic = u32::from_le_bytes(src[p..p + 4].try_into().unwrap());
        if magic & frame::SKIPPABLE_MASK == frame::SKIPPABLE {
            if src.len() - p < 8 {
                return Err(Error::Truncated("skippable frame"));
            }
            let len = u32::from_le_bytes(src[p + 4..p + 8].try_into().unwrap()) as usize;
            if src.len() - p - 8 < len {
                return Err(Error::Truncated("skippable frame"));
            }
            if let Some(i) = info.as_deref_mut() {
                i.push(FrameInfo {
                    offset: p,
                    size: 8 + len,
                    skippable: true,
                    ..Default::default()
                });
            }
            p += 8 + len;
            continue;
        }
        if magic != frame::MAGIC {
            return Err(Error::Corrupt("not a Zstandard frame"));
        }
        let start = p;
        let mut blocks = info.as_ref().map(|_| Vec::new());
        let (used, header) = decode_frame(&src[p + 4..], dict, limits, out, blocks.as_mut())?;
        p += 4 + used;
        if let Some(i) = info.as_deref_mut() {
            i.push(FrameInfo {
                header,
                offset: start,
                size: p - start,
                skippable: false,
                blocks: blocks.unwrap(),
            });
        }
    }
    Ok(())
}

/// Decode one frame (after its magic). Returns bytes consumed and the header.
pub fn decode_frame(
    src: &[u8],
    dict: Option<&Dictionary>,
    limits: Limits,
    out: &mut Vec<u8>,
    mut trace: Option<&mut Vec<BlockInfo>>,
) -> Result<(usize, FrameHeader)> {
    let h = frame::parse_header(src)?;
    if h.window_size > limits.max_window && !h.single_segment {
        return Err(Error::TooLarge("window size above the limit"));
    }
    if let Some(cs) = h.content_size {
        if cs > limits.max_output {
            return Err(Error::TooLarge("content size above the limit"));
        }
    }
    let mut ent = Entropy::default();
    let mut history: &[u8] = &[];
    if h.dict_id != 0 {
        match dict {
            Some(d) if d.id == h.dict_id => {}
            Some(_) => return Err(Error::Dictionary("frame names another dictionary")),
            None => return Err(Error::Dictionary("frame needs a dictionary")),
        }
    }
    if let Some(d) = dict {
        if h.dict_id == d.id || d.id == 0 || h.dict_id == 0 {
            ent = d.entropy.clone();
            history = &d.content;
        }
    }
    let frame_start = out.len();
    if let Some(cs) = h.content_size {
        out.reserve(cs.min(1 << 28) as usize);
    }
    let block_max = (h.window_size.min(MAX_BLOCK as u64)) as usize;
    let mut p = h.header_len;
    let mut lit_buf: Vec<u8> = Vec::new();
    loop {
        if src.len() - p < 3 {
            return Err(Error::Truncated("block header"));
        }
        let bh = src[p] as u32 | (src[p + 1] as u32) << 8 | (src[p + 2] as u32) << 16;
        p += 3;
        let last = bh & 1 != 0;
        let btype = (bh >> 1) & 3;
        let bsize = (bh >> 3) as usize;
        let mut bi = BlockInfo::default();
        match btype {
            0 => {
                if src.len() - p < bsize {
                    return Err(Error::Truncated("raw block"));
                }
                if bsize > block_max {
                    return Err(Error::Corrupt("raw block larger than the block limit"));
                }
                out.extend_from_slice(&src[p..p + bsize]);
                p += bsize;
                bi.kind = "raw";
                bi.compressed_size = bsize;
                bi.regenerated = bsize;
            }
            1 => {
                if src.len() - p < 1 {
                    return Err(Error::Truncated("RLE block"));
                }
                if bsize > block_max {
                    return Err(Error::Corrupt("RLE block larger than the block limit"));
                }
                out.resize(out.len() + bsize, src[p]);
                p += 1;
                bi.kind = "rle";
                bi.compressed_size = 1;
                bi.regenerated = bsize;
            }
            2 => {
                if src.len() - p < bsize {
                    return Err(Error::Truncated("compressed block"));
                }
                if bsize > block_max {
                    return Err(Error::Corrupt(
                        "compressed block larger than the block limit",
                    ));
                }
                let before = out.len();
                bi.kind = "compressed";
                bi.compressed_size = bsize;
                decode_block(
                    &src[p..p + bsize],
                    &mut ent,
                    out,
                    frame_start,
                    history,
                    &mut lit_buf,
                    &mut bi,
                )?;
                bi.regenerated = out.len() - before;
                if bi.regenerated > MAX_BLOCK {
                    return Err(Error::Corrupt("block regenerates more than 128 KiB"));
                }
                p += bsize;
            }
            _ => return Err(Error::Corrupt("reserved block type")),
        }
        if (out.len() - frame_start) as u64 > limits.max_output {
            return Err(Error::TooLarge("output above the limit"));
        }
        if let Some(t) = trace.as_deref_mut() {
            t.push(bi);
        }
        if last {
            break;
        }
    }
    let produced = (out.len() - frame_start) as u64;
    if let Some(cs) = h.content_size {
        if cs != produced {
            return Err(Error::Corrupt(
                "content size does not match the frame header",
            ));
        }
    }
    if h.checksum {
        if src.len() - p < 4 {
            return Err(Error::Truncated("content checksum"));
        }
        let expected = u32::from_le_bytes(src[p..p + 4].try_into().unwrap());
        let actual = xxh64(&out[frame_start..], 0) as u32;
        if expected != actual {
            return Err(Error::Checksum { expected, actual });
        }
        p += 4;
    }
    Ok((p, h))
}

fn lit_mode_name(t: u8) -> &'static str {
    ["raw", "rle", "huffman", "treeless"][t as usize]
}

/// Parse the literals section; literals go to `lits`. Returns bytes used.
pub fn decode_literals(
    b: &[u8],
    ent: &mut Entropy,
    lits: &mut Vec<u8>,
    bi: &mut BlockInfo,
) -> Result<usize> {
    lits.clear();
    let &b0 = b.first().ok_or(Error::Truncated("literals header"))?;
    let ltype = b0 & 3;
    let sf = (b0 >> 2) & 3;
    bi.literals_mode = lit_mode_name(ltype);
    let need = |n: usize| {
        if b.len() < n {
            Err(Error::Truncated("literals header"))
        } else {
            Ok(())
        }
    };
    match ltype {
        0 | 1 => {
            let (hl, size) = match sf {
                0 | 2 => (1, (b0 >> 3) as usize),
                1 => {
                    need(2)?;
                    (2, (b0 >> 4) as usize | (b[1] as usize) << 4)
                }
                _ => {
                    need(3)?;
                    (
                        3,
                        (b0 >> 4) as usize | (b[1] as usize) << 4 | (b[2] as usize) << 12,
                    )
                }
            };
            if size > MAX_BLOCK {
                return Err(Error::Corrupt("literals larger than a block"));
            }
            bi.literals = size;
            if ltype == 0 {
                need(hl + size)?;
                lits.extend_from_slice(&b[hl..hl + size]);
                bi.literal_bytes = size;
                Ok(hl + size)
            } else {
                need(hl + 1)?;
                lits.resize(size, b[hl]);
                bi.literal_bytes = 1;
                Ok(hl + 1)
            }
        }
        _ => {
            let (hl, bits) = match sf {
                0 | 1 => (3, 10),
                2 => (4, 14),
                _ => (5, 18),
            };
            need(hl)?;
            let mut v = 0u64;
            for k in 0..hl {
                v |= (b[k] as u64) << (8 * k);
            }
            let regen = ((v >> 4) & ((1 << bits) - 1)) as usize;
            let csize = ((v >> (4 + bits)) & ((1 << bits) - 1)) as usize;
            if regen > MAX_BLOCK {
                return Err(Error::Corrupt("literals larger than a block"));
            }
            need(hl + csize)?;
            let mut body = &b[hl..hl + csize];
            if ltype == 2 {
                let (t, used) = huffman::read_tree(body)?;
                body = &body[used..];
                ent.huf = Some(t);
            }
            let t = ent
                .huf
                .as_ref()
                .ok_or(Error::Corrupt("treeless literals with no previous table"))?;
            bi.huffman_bits = t.max_bits;
            if sf == 0 {
                bi.streams = 1;
                huffman::decode_stream(t, body, regen, lits)?;
            } else {
                bi.streams = 4;
                huffman::decode_four(t, body, regen, lits)?;
            }
            bi.literals = regen;
            bi.literal_bytes = csize;
            Ok(hl + csize)
        }
    }
}

fn mode_name(m: u8) -> &'static str {
    ["predefined", "rle", "fse", "repeat"][m as usize]
}

fn read_table(
    mode: u8,
    b: &[u8],
    prev: &mut Option<DTable>,
    default: (&[i16], u32),
    max_sym: usize,
    max_log: u32,
) -> Result<usize> {
    match mode {
        0 => {
            *prev = Some(fse::build_dtable(default.0, default.1)?);
            Ok(0)
        }
        1 => {
            let &s = b.first().ok_or(Error::Truncated("RLE sequence symbol"))?;
            if s as usize > max_sym {
                return Err(Error::Corrupt("RLE sequence symbol out of range"));
            }
            *prev = Some(fse::rle_dtable(s));
            Ok(1)
        }
        2 => {
            let (norm, log, used) = fse::read_ncount(b, max_sym, max_log)?;
            *prev = Some(fse::build_dtable(&norm, log)?);
            Ok(used)
        }
        _ => {
            if prev.is_none() {
                return Err(Error::Corrupt("repeat mode with no previous table"));
            }
            Ok(0)
        }
    }
}

#[inline]
fn copy_match(out: &mut Vec<u8>, offset: usize, len: usize) {
    let start = out.len() - offset;
    if offset >= len {
        out.extend_from_within(start..start + len);
    } else {
        // overlapping: the run repeats with period `offset`
        let mut left = len;
        while left > 0 {
            let chunk = left.min(out.len() - start);
            out.extend_from_within(start..start + chunk);
            left -= chunk;
        }
    }
}

/// Decode one compressed block, appending to `out`.
pub fn decode_block(
    b: &[u8],
    ent: &mut Entropy,
    out: &mut Vec<u8>,
    frame_start: usize,
    history: &[u8],
    lits: &mut Vec<u8>,
    bi: &mut BlockInfo,
) -> Result<()> {
    let mut p = decode_literals(b, ent, lits, bi)?;
    if p >= b.len() {
        return Err(Error::Truncated("sequences section"));
    }
    let b0 = b[p] as usize;
    let nseq = if b0 < 128 {
        p += 1;
        b0
    } else if b0 < 255 {
        if p + 2 > b.len() {
            return Err(Error::Truncated("sequence count"));
        }
        let n = ((b0 - 128) << 8) + b[p + 1] as usize;
        p += 2;
        n
    } else {
        if p + 3 > b.len() {
            return Err(Error::Truncated("sequence count"));
        }
        let n = b[p + 1] as usize + ((b[p + 2] as usize) << 8) + 0x7F00;
        p += 3;
        n
    };
    bi.sequences = nseq;
    if nseq == 0 {
        if p != b.len() {
            return Err(Error::Corrupt("data after an empty sequences section"));
        }
        out.extend_from_slice(lits);
        return Ok(());
    }
    if p >= b.len() {
        return Err(Error::Truncated("sequence modes"));
    }
    let modes = b[p];
    p += 1;
    if modes & 3 != 0 {
        return Err(Error::Corrupt("reserved bits in sequence modes"));
    }
    let (llm, ofm, mlm) = (modes >> 6, (modes >> 4) & 3, (modes >> 2) & 3);
    p += read_table(
        llm,
        &b[p..],
        &mut ent.ll,
        (&LL_DEFAULT, LL_DEFAULT_LOG),
        LL_MAX,
        LL_MAX_LOG,
    )?;
    p += read_table(
        ofm,
        &b[p..],
        &mut ent.of,
        (&OF_DEFAULT, OF_DEFAULT_LOG),
        OF_MAX,
        OF_MAX_LOG,
    )?;
    p += read_table(
        mlm,
        &b[p..],
        &mut ent.ml,
        (&ML_DEFAULT, ML_DEFAULT_LOG),
        ML_MAX,
        ML_MAX_LOG,
    )?;
    bi.modes = [mode_name(llm), mode_name(ofm), mode_name(mlm)];
    let (llt, oft, mlt) = (
        ent.ll.as_ref().unwrap(),
        ent.of.as_ref().unwrap(),
        ent.ml.as_ref().unwrap(),
    );
    bi.logs = [llt.log, oft.log, mlt.log];
    if p >= b.len() {
        return Err(Error::Truncated("sequence bit stream"));
    }
    let mut r = BackReader::new(&b[p..])?;
    let mut lls = DState::init(llt, &mut r);
    let mut ofs = DState::init(oft, &mut r);
    let mut mls = DState::init(mlt, &mut r);
    let reps = &mut ent.reps;
    let mut lit_pos = 0usize;
    let block_start = out.len();
    for i in 0..nseq {
        let llc = lls.symbol(llt) as usize;
        let mlc = mls.symbol(mlt) as usize;
        let ofc = ofs.symbol(oft) as u32;
        if ofc > 31 {
            return Err(Error::Corrupt("offset code above 31"));
        }
        let of_value = (1u64 << ofc) as u32 + r.read(ofc) as u32;
        let (mlb, mlx) = ML_CODES[mlc];
        let ml = mlb as usize + r.read(mlx as u32) as usize;
        let (llb, llx) = LL_CODES[llc];
        let ll = llb as usize + r.read(llx as u32) as usize;
        let offset = if of_value > 3 {
            let o = of_value - 3;
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = o;
            o
        } else {
            bi.repeat_offsets_used += 1;
            let idx = (of_value - 1) as usize + usize::from(ll == 0);
            let o = if idx == 3 {
                reps[0].wrapping_sub(1)
            } else {
                reps[idx]
            };
            let o = if o == 0 {
                return Err(Error::Corrupt("repeat offset of zero"));
            } else {
                o
            };
            if idx != 0 {
                if idx != 1 {
                    reps[2] = reps[1];
                }
                reps[1] = reps[0];
                reps[0] = o;
            }
            o
        } as usize;
        if i + 1 < nseq {
            lls.update(llt, &mut r);
            mls.update(mlt, &mut r);
            ofs.update(oft, &mut r);
        }
        if lit_pos + ll > lits.len() {
            return Err(Error::Corrupt(
                "sequence takes more literals than the block has",
            ));
        }
        out.extend_from_slice(&lits[lit_pos..lit_pos + ll]);
        lit_pos += ll;
        let have = out.len() - frame_start;
        if offset > have {
            let from_dict = offset - have;
            if from_dict > history.len() {
                return Err(Error::Corrupt("offset reaches before the start of data"));
            }
            let hs = history.len() - from_dict;
            let n = ml.min(from_dict);
            out.extend_from_slice(&history[hs..hs + n]);
            if ml > n {
                // the rest continues at the start of the frame
                let rest = ml - n;
                let s = frame_start;
                for k in 0..rest {
                    let c = out[s + k];
                    out.push(c);
                }
            }
        } else {
            copy_match(out, offset, ml);
        }
        bi.matched += ml;
        if out.len() - block_start > MAX_BLOCK {
            return Err(Error::Corrupt("block regenerates more than 128 KiB"));
        }
    }
    if r.remaining() != 0 {
        return Err(Error::Corrupt("sequence bit stream not consumed exactly"));
    }
    out.extend_from_slice(&lits[lit_pos..]);
    Ok(())
}

/// The content size a frame declares, if it does (for `tzstd info`).
pub fn frame_content_size(src: &[u8]) -> Result<Option<u64>> {
    if src.len() < 4 || u32::from_le_bytes(src[..4].try_into().unwrap()) != frame::MAGIC {
        return Err(Error::Corrupt("not a Zstandard frame"));
    }
    Ok(frame::parse_header(&src[4..])?.content_size)
}
