//! Writing bitmaps as PGM and PNG, from scratch.
//!
//! The PNG writer emits one 8-bit grayscale IHDR, one IDAT holding a zlib
//! stream made of stored (uncompressed) deflate blocks, and IEND. Each
//! chunk carries a CRC-32, and the zlib stream ends with an Adler-32 of the
//! raw scanlines. Stored blocks keep the encoder tiny; the files are only
//! a little larger than the raw pixels.

use std::path::Path;

use crate::error::{invalid, FontError, Result};
use crate::raster::Bitmap;

/// Binary PGM (P5) with a maxval of 255.
pub fn encode_pgm(b: &Bitmap) -> Vec<u8> {
    let mut out = format!("P5\n{} {}\n255\n", b.width, b.height).into_bytes();
    out.extend_from_slice(&b.pixels);
    out
}

/// Read a binary PGM with maxval 255 (comments allowed in the header).
pub fn decode_pgm(data: &[u8]) -> Result<Bitmap> {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while i < data.len() && data[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < data.len() && data[i] == b'#' {
            while i < data.len() && data[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < data.len() && !data[i].is_ascii_whitespace() {
            i += 1;
        }
        if start == i {
            return Err(invalid("PGM header is cut short"));
        }
        fields.push(std::str::from_utf8(&data[start..i]).unwrap_or("").to_string());
    }
    i += 1; // the single whitespace byte after maxval
    if fields[0] != "P5" {
        return Err(invalid(format!("PGM magic is {:?}, not P5", fields[0])));
    }
    let num = |s: &str| s.parse::<usize>().map_err(|_| invalid(format!("bad PGM number {s:?}")));
    let (w, h, max) = (num(&fields[1])?, num(&fields[2])?, num(&fields[3])?);
    if max != 255 {
        return Err(FontError::Unsupported(format!("PGM maxval {max}")));
    }
    let mut b = Bitmap::new(w, h)?;
    let need = w * h;
    if data.len() < i + need {
        return Err(FontError::Truncated { offset: i, need, len: data.len() });
    }
    b.pixels.copy_from_slice(&data[i..i + need]);
    Ok(b)
}

/// The CRC-32 used by PNG (and zip, gzip): reflected polynomial 0xEDB88320.
pub fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (n, slot) in t.iter_mut().enumerate() {
            let mut c = n as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *slot = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

/// Adler-32, zlib's checksum: two sums modulo 65521.
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // 5552 bytes is the most that can be summed before b can overflow.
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

/// A zlib stream of stored deflate blocks (at most 65,535 bytes each).
pub fn zlib_stored(data: &[u8]) -> Vec<u8> {
    // CMF 0x78: deflate with a 32K window; FLG 0x01 makes the header a
    // multiple of 31 and says "fastest" (no compression).
    let mut out = vec![0x78, 0x01];
    let mut chunks = data.chunks(65535).peekable();
    if chunks.peek().is_none() {
        out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        out.push(last as u8); // BFINAL, BTYPE = 00 (stored)
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// An 8-bit grayscale PNG.
pub fn encode_png(b: &Bitmap) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(b.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(b.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // depth 8, grayscale, deflate, filter 0, no interlace
    chunk(&mut out, b"IHDR", &ihdr);
    let mut raw = Vec::with_capacity((b.width + 1) * b.height);
    for row in b.pixels.chunks(b.width.max(1)).take(b.height) {
        raw.push(0); // filter type None
        raw.extend_from_slice(row);
    }
    chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Save as PGM or PNG, chosen by the file extension.
pub fn save(b: &Bitmap, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    if b.width == 0 || b.height == 0 {
        return Err(invalid(format!("nothing to write to {}: the image is empty", path.display())));
    }
    let bytes = match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()) {
        Some(e) if e == "pgm" => encode_pgm(b),
        Some(e) if e == "png" => encode_png(b),
        _ => return Err(FontError::Usage(format!("{}: output must end in .pgm or .png", path.display()))),
    };
    std::fs::write(path, bytes).map_err(|e| FontError::Io(format!("{}: {e}", path.display())))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A minimal inflater for stored blocks only, to check our own output.
    pub fn inflate_stored(z: &[u8]) -> Vec<u8> {
        assert_eq!((z[0] as u16 * 256 + z[1] as u16) % 31, 0, "zlib header check");
        let mut i = 2;
        let mut out = Vec::new();
        loop {
            let header = z[i];
            assert_eq!(header & 0b110, 0, "stored block");
            let len = u16::from_le_bytes([z[i + 1], z[i + 2]]);
            let nlen = u16::from_le_bytes([z[i + 3], z[i + 4]]);
            assert_eq!(len, !nlen);
            out.extend_from_slice(&z[i + 5..i + 5 + len as usize]);
            i += 5 + len as usize;
            if header & 1 == 1 {
                break;
            }
        }
        assert_eq!(u32::from_be_bytes(z[i..i + 4].try_into().unwrap()), adler32(&out));
        assert_eq!(i + 4, z.len());
        out
    }

    #[test]
    fn crc32_known_values() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        // Every PNG ends with this IEND chunk CRC.
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn adler32_known_values() {
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        // Long input exercises the modulo between chunks.
        let big = vec![0xffu8; 100_000];
        let (mut a, mut b) = (1u64, 0u64);
        for &x in &big {
            a = (a + x as u64) % 65521;
            b = (b + a) % 65521;
        }
        assert_eq!(adler32(&big), ((b << 16) | a) as u32);
    }

    #[test]
    fn zlib_stored_round_trips() {
        for n in [0usize, 1, 100, 65535, 65536, 200_000] {
            let data: Vec<u8> = (0..n).map(|i| (i * 7 % 251) as u8).collect();
            let z = zlib_stored(&data);
            assert_eq!(inflate_stored(&z), data, "{n} bytes");
            let blocks = n.div_ceil(65535).max(1);
            assert_eq!(z.len(), 2 + n + 5 * blocks + 4);
        }
    }

    #[test]
    fn png_structure() {
        let b = Bitmap { width: 3, height: 2, pixels: vec![0, 128, 255, 10, 20, 30] };
        let png = encode_png(&b);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        // Walk the chunks and check every CRC.
        let mut i = 8;
        let mut kinds = Vec::new();
        let mut idat = Vec::new();
        while i < png.len() {
            let len = u32::from_be_bytes(png[i..i + 4].try_into().unwrap()) as usize;
            let kind = &png[i + 4..i + 8];
            let crc = u32::from_be_bytes(png[i + 8 + len..i + 12 + len].try_into().unwrap());
            assert_eq!(crc, crc32(&png[i + 4..i + 8 + len]));
            if kind == b"IHDR" {
                assert_eq!(&png[i + 8..i + 8 + len], &[0, 0, 0, 3, 0, 0, 0, 2, 8, 0, 0, 0, 0]);
            }
            if kind == b"IDAT" {
                idat = png[i + 8..i + 8 + len].to_vec();
            }
            kinds.push(String::from_utf8(kind.to_vec()).unwrap());
            i += 12 + len;
        }
        assert_eq!(kinds, ["IHDR", "IDAT", "IEND"]);
        assert_eq!(inflate_stored(&idat), vec![0, 0, 128, 255, 0, 10, 20, 30]);
        assert_eq!(&png[png.len() - 4..], &0xAE42_6082u32.to_be_bytes());
    }

    #[test]
    fn pgm_round_trips() {
        let b = Bitmap { width: 2, height: 2, pixels: vec![1, 2, 3, 4] };
        let pgm = encode_pgm(&b);
        assert_eq!(&pgm[..11], b"P5\n2 2\n255\n");
        assert_eq!(decode_pgm(&pgm).unwrap(), b);
        let commented = b"P5\n# made by FreeType\n2 1\n255\n\x07\x08";
        assert_eq!(decode_pgm(commented).unwrap().pixels, vec![7, 8]);
        assert!(decode_pgm(b"P2\n2 1\n255\n12").is_err());
        assert!(decode_pgm(b"P5\n2 1\n15\n12").is_err());
        assert!(decode_pgm(b"P5\n2 x\n255\n12").is_err());
        assert!(decode_pgm(b"P5\n2 2\n255\n12").is_err());
        assert!(decode_pgm(b"P5\n2").is_err());
    }

    #[test]
    fn save_picks_the_format_from_the_extension() {
        let dir = std::env::temp_dir().join(format!("tiny-font-image-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b = Bitmap { width: 2, height: 1, pixels: vec![9, 99] };
        save(&b, dir.join("a.PGM")).unwrap();
        save(&b, dir.join("a.png")).unwrap();
        assert_eq!(std::fs::read(dir.join("a.PGM")).unwrap(), encode_pgm(&b));
        assert_eq!(&std::fs::read(dir.join("a.png")).unwrap()[1..4], b"PNG");
        assert!(matches!(save(&b, dir.join("a.bmp")), Err(FontError::Usage(_))));
        assert!(matches!(save(&b, dir.join("no/such/dir/a.png")), Err(FontError::Io(_))));
        assert!(save(&Bitmap::new(0, 3).unwrap(), dir.join("e.png")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
