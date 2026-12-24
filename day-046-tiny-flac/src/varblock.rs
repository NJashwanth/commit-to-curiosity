//! Variable block sizes: libFLAC always uses one block size, but the format
//! lets every frame have its own. This splits each superblock in a binary
//! tree, keeping a split only where the two halves cost fewer bytes.

use crate::encode::{encode_variable, Config, Encoded, Encoder};
use crate::{Audio, Result};

/// Choose block sizes: superblocks of `top` samples, split down to `min`.
pub fn choose_sizes(a: &Audio, cfg: &Config, top: usize, min: usize) -> Result<Vec<usize>> {
    let mut sizes = Vec::new();
    let n = a.len();
    let mut start = 0;
    while start < n {
        let len = top.min(n - start);
        let mut enc = Encoder::new(cfg.clone(), a.sample_rate, a.bits_per_sample, a.channels.len())?;
        split(a, &mut enc, start, len, min, &mut sizes);
        start += len;
    }
    Ok(sizes)
}

fn cost(a: &Audio, enc: &mut Encoder, start: usize, len: usize) -> usize {
    let block: Vec<&[i32]> = a.channels.iter().map(|c| &c[start..start + len]).collect();
    enc.encode_frame(&block, start as u64, true).len()
}

fn split(a: &Audio, enc: &mut Encoder, start: usize, len: usize, min: usize, out: &mut Vec<usize>) -> usize {
    let whole = cost(a, enc, start, len);
    if len < 2 * min || !len.is_multiple_of(2) {
        out.push(len);
        return whole;
    }
    let mut sub = Vec::new();
    let half = len / 2;
    let c = split(a, enc, start, half, min, &mut sub) + split(a, enc, start + half, half, min, &mut sub);
    if c < whole {
        out.extend(sub);
        c
    } else {
        out.push(len);
        whole
    }
}

/// Encode with chosen variable block sizes.
pub fn encode(a: &Audio, cfg: &Config, top: usize, min: usize) -> Result<Encoded> {
    let sizes = choose_sizes(a, cfg, top, min)?;
    encode_variable(a, cfg, &sizes)
}
