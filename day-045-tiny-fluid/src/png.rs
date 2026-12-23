//! A PNG writer with its own zlib stream: LZ77 over a hash chain and the fixed
//! Huffman code (RFC 1951 block type 1), CRC-32 and Adler-32.

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn put(&mut self, v: u32, bits: u32) {
        self.acc |= (v as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// Huffman codes go most significant bit first.
    fn put_rev(&mut self, code: u32, bits: u32) {
        let mut r = 0;
        for k in 0..bits {
            r |= ((code >> k) & 1) << (bits - 1 - k);
        }
        self.put(r, bits);
    }
    fn lit(&mut self, v: u32) {
        match v {
            0..=143 => self.put_rev(0x30 + v, 8),
            144..=255 => self.put_rev(0x190 + v - 144, 9),
            256..=279 => self.put_rev(v - 256, 7),
            _ => self.put_rev(0xC0 + v - 280, 8),
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Raw DEFLATE with one fixed-Huffman block.
pub fn deflate(data: &[u8]) -> Vec<u8> {
    const WINDOW: usize = 32768;
    const HBITS: usize = 15;
    let mut b = Bits { out: Vec::with_capacity(data.len() / 2), acc: 0, n: 0 };
    b.put(1, 1); // final
    b.put(1, 2); // fixed
    let mut head = vec![usize::MAX; 1 << HBITS];
    let mut prev = vec![usize::MAX; data.len()];
    let hash = |k: usize| -> usize {
        let v = (data[k] as u32) << 16 | (data[k + 1] as u32) << 8 | data[k + 2] as u32;
        (v.wrapping_mul(2654435761) >> (32 - HBITS)) as usize
    };
    let mut i = 0;
    while i < data.len() {
        let mut best_len = 0;
        let mut best_dist = 0;
        if i + 2 < data.len() {
            let h = hash(i);
            let mut cand = head[h];
            let mut chain = 0;
            while cand != usize::MAX && i - cand <= WINDOW && chain < 32 {
                let max = (data.len() - i).min(258);
                let mut l = 0;
                while l < max && data[cand + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - cand;
                    if l == max {
                        break;
                    }
                }
                cand = prev[cand];
                chain += 1;
            }
            prev[i] = head[h];
            head[h] = i;
        }
        if best_len >= 3 {
            let li = LEN_BASE.iter().rposition(|&x| x as usize <= best_len).unwrap();
            b.lit(257 + li as u32);
            b.put((best_len - LEN_BASE[li] as usize) as u32, LEN_EXTRA[li] as u32);
            let di = DIST_BASE.iter().rposition(|&x| x as usize <= best_dist).unwrap();
            b.put_rev(di as u32, 5);
            b.put((best_dist - DIST_BASE[di] as usize) as u32, DIST_EXTRA[di] as u32);
            // index the skipped positions too
            for k in i + 1..i + best_len {
                if k + 2 < data.len() {
                    let h = hash(k);
                    prev[k] = head[h];
                    head[h] = k;
                }
            }
            i += best_len;
        } else {
            b.lit(data[i] as u32);
            i += 1;
        }
    }
    b.lit(256);
    b.finish()
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &x in data {
        c = table[((c ^ x as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

pub fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    out.extend(deflate(data));
    out.extend(adler32(data).to_be_bytes());
    out
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend((body.len() as u32).to_be_bytes());
    let mut c = kind.to_vec();
    c.extend_from_slice(body);
    out.extend_from_slice(&c);
    out.extend(crc32(&c).to_be_bytes());
}

/// Encode 8-bit RGB pixels (row major, top row first).
pub fn encode_rgb(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3);
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        // filter 1 (Sub) suits smooth colour maps
        raw.push(1);
        let row = &rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w * 3 {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
        }
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = vec![];
    ihdr.extend((w as u32).to_be_bytes());
    ihdr.extend((h as u32).to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums() {
        assert_eq!(crc32(b"123456789"), 0xCBF43926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E60398);
        assert_eq!(adler32(&vec![255u8; 100_000]), {
            let (mut a, mut b) = (1u64, 0u64);
            for _ in 0..100_000 {
                a = (a + 255) % 65521;
                b = (b + a) % 65521;
            }
            ((b << 16) | a) as u32
        });
    }

    /// Decode our own fixed-Huffman stream to check it round-trips.
    fn inflate_fixed(d: &[u8]) -> Vec<u8> {
        let mut pos = 0usize;
        let bit = |pos: &mut usize| -> u32 {
            let b = (d[*pos / 8] >> (*pos % 8)) & 1;
            *pos += 1;
            b as u32
        };
        let bits = |pos: &mut usize, n: u32| -> u32 {
            let mut v = 0;
            for k in 0..n {
                v |= bit(pos) << k;
            }
            v
        };
        assert_eq!(bits(&mut pos, 3), 0b011);
        let mut out: Vec<u8> = vec![];
        loop {
            // read a fixed literal/length code MSB first
            let mut code = 0u32;
            for _ in 0..7 {
                code = (code << 1) | bit(&mut pos);
            }
            let sym = if code <= 0x17 {
                code + 256
            } else {
                code = (code << 1) | bit(&mut pos);
                if (0x30..=0xBF).contains(&code) {
                    code - 0x30
                } else if (0xC0..=0xC7).contains(&code) {
                    code - 0xC0 + 280
                } else {
                    code = (code << 1) | bit(&mut pos);
                    code - 0x190 + 144
                }
            };
            if sym < 256 {
                out.push(sym as u8);
            } else if sym == 256 {
                break;
            } else {
                let li = (sym - 257) as usize;
                let len = LEN_BASE[li] as usize + bits(&mut pos, LEN_EXTRA[li] as u32) as usize;
                let mut dc = 0;
                for _ in 0..5 {
                    dc = (dc << 1) | bit(&mut pos);
                }
                let dist = DIST_BASE[dc as usize] as usize + bits(&mut pos, DIST_EXTRA[dc as usize] as u32) as usize;
                for _ in 0..len {
                    out.push(out[out.len() - dist]);
                }
            }
        }
        out
    }

    #[test]
    fn deflate_round_trips() {
        let mut data = b"abcabcabcabc hello hello hello".to_vec();
        let mut x = 12345u32;
        for k in 0..70_000 {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            data.push(if k % 3 == 0 { (x >> 24) as u8 } else { (k / 500) as u8 });
        }
        data.extend(vec![7u8; 1000]);
        let z = deflate(&data);
        assert!(z.len() < data.len());
        assert_eq!(inflate_fixed(&z), data);
        assert_eq!(inflate_fixed(&deflate(b"")), b"");
        assert_eq!(inflate_fixed(&deflate(b"xy")), b"xy");
    }

    #[test]
    fn png_structure() {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|k| (k * 7) as u8).collect();
        let p = encode_rgb(4, 3, &rgb);
        assert_eq!(&p[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        assert_eq!(&p[12..16], b"IHDR");
        assert_eq!(&p[p.len() - 8..p.len() - 4], b"IEND");
        // the zlib payload inflates back to the filtered rows
        let ilen = u32::from_be_bytes([p[33], p[34], p[35], p[36]]) as usize;
        assert_eq!(&p[37..41], b"IDAT");
        let z = &p[41..41 + ilen];
        let raw = inflate_fixed(&z[2..z.len() - 4]);
        assert_eq!(raw.len(), (4 * 3 + 1) * 3);
        assert_eq!(raw[0], 1);
    }
}
