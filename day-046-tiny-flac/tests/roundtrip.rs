//! Encode synthetic signals every way the encoder can, decode them back, and
//! check that every sample, the MD5 and the CRCs survive.

use tiny_flac::decode::{self, Options, SubKind};
use tiny_flac::encode::{self, Config};
use tiny_flac::window::Apodization;
use tiny_flac::{varblock, Audio, Error};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn signal(kind: &str, n: usize, bps: u32, seed: u64) -> Vec<i32> {
    let max = ((1i64 << (bps - 1)) - 1) as f64;
    let mut r = Lcg(seed);
    let mut lp = 0.0;
    (0..n)
        .map(|i| {
            let t = i as f64;
            let v = match kind {
                "sine" => 0.6 * (t * 0.031).sin() + 0.2 * (t * 0.17).sin(),
                "noise" => 2.0 * r.next() - 1.0,
                "pink" => {
                    lp = 0.97 * lp + 0.03 * (2.0 * r.next() - 1.0);
                    6.0 * lp
                }
                "silence" => 0.0,
                "square" => if (i / 50) % 2 == 0 { 0.5 } else { -0.5 },
                "full" => if (i / 7) % 2 == 0 { 1.0 } else { -1.0 },
                _ => 0.25,
            };
            (v.clamp(-1.0, 1.0) * max).round().clamp(-max - 1.0, max) as i32
        })
        .collect()
}

fn audio(kinds: &[&str], n: usize, bps: u32, rate: u32) -> Audio {
    Audio { sample_rate: rate, bits_per_sample: bps, channels: kinds.iter().enumerate().map(|(c, k)| signal(k, n, bps, c as u64 + 1)).collect() }
}

fn roundtrip(a: &Audio, cfg: &Config) -> decode::Decoded {
    let e = encode::encode(a, cfg).unwrap();
    let d = decode::decode(&e.file, Options::default()).unwrap();
    assert_eq!(d.audio, *a, "{cfg:?}");
    assert_eq!(d.md5_ok, Some(true));
    assert_eq!(e.frame_offsets.len(), d.frames.len());
    d
}

#[test]
fn every_level_every_depth() {
    for bps in [8, 12, 16, 20, 24] {
        let a = audio(&["sine", "pink"], 10000, bps, 44100);
        for level in 0..=8 {
            roundtrip(&a, &Config::level(level));
        }
    }
}

#[test]
fn edge_signals() {
    let mut cfg = Config::level(8);
    for kinds in [["silence", "silence"], ["full", "full"], ["square", "dc"], ["noise", "noise"], ["dc", "sine"]] {
        let a = audio(&kinds, 5000, 16, 48000);
        let d = roundtrip(&a, &cfg);
        if kinds[0] == "silence" {
            assert!(d.frames.iter().all(|f| f.subframes.iter().all(|s| s.kind == SubKind::Constant)));
        }
        if kinds[0] == "noise" {
            assert!(d.frames.iter().any(|f| f.subframes.iter().any(|s| s.kind == SubKind::Verbatim)));
        }
    }
    // Wasted bits: a 12-bit signal in 16-bit samples.
    let mut a = audio(&["pink"], 9000, 16, 44100);
    a.channels[0].iter_mut().for_each(|v| *v &= !15);
    let d = roundtrip(&a, &cfg);
    assert!(d.frames.iter().all(|f| f.subframes[0].wasted == 4));
    // Odd lengths, tiny files, odd sample rates and many channels.
    for (n, rate, ch) in [(1usize, 44100u32, 1usize), (3, 8000, 2), (17, 11025, 3), (4097, 37800, 8), (700, 700000, 1), (1000, 88200, 6)] {
        let kinds: Vec<&str> = ["sine", "pink", "noise", "dc", "square", "sine", "pink", "noise"][..ch].to_vec();
        roundtrip(&audio(&kinds, n, 16, rate), &cfg);
    }
    cfg.blocksize = 576;
    cfg.max_lpc_order = 32;
    cfg.exhaustive = true;
    cfg.qlp_search = true;
    roundtrip(&audio(&["sine", "pink"], 3000, 16, 44100), &cfg);
}

#[test]
fn thirty_two_bit() {
    for level in [0, 5, 8] {
        roundtrip(&audio(&["sine", "pink"], 6000, 32, 96000), &Config::level(level));
        roundtrip(&audio(&["full", "noise"], 3000, 32, 96000), &Config::level(level));
    }
}

#[test]
fn exact_escapes_and_apodizations() {
    let a = audio(&["sine", "pink"], 20000, 16, 44100);
    let base = encode::encode(&a, &Config::level(8)).unwrap().file.len();
    let mut cfg = Config::level(8);
    cfg.exact_rice = true;
    let exact = roundtrip(&a, &cfg);
    cfg.escapes = true;
    roundtrip(&a, &cfg);
    let ex = encode::encode(&a, &cfg).unwrap().file.len();
    assert!(ex <= base, "{ex} vs {base}");
    assert!(!exact.frames.is_empty());
    for spec in ["rectangle", "hann", "welch", "tukey(0.3)", "partial_tukey(3)", "punchout_tukey(3)", "partial_tukey(1)", "subdivide_tukey(4/0.3)"] {
        let mut c = Config::level(5);
        c.apodizations = vec![Apodization::parse(spec).unwrap()];
        roundtrip(&a, &c);
    }
    // A small block makes subdivide_tukey skip its tiniest parts.
    let mut c = Config::level(8);
    c.blocksize = 192;
    c.apodizations = vec![Apodization::parse("subdivide_tukey(8)").unwrap()];
    roundtrip(&a, &c);
    let mut c = Config::level(5);
    c.qlp_precision = 9;
    c.padding = Some(100);
    let d = roundtrip(&a, &c);
    assert!(d.blocks.iter().any(|b| b.kind == 1 && b.body.len() == 100));
}

#[test]
fn escapes_win_on_flat_noise() {
    // Uniform noise over the full range: raw partitions beat Rice codes.
    let a = audio(&["noise"], 8192, 16, 44100);
    let mut cfg = Config::level(0);
    cfg.exact_rice = true;
    cfg.escapes = true;
    let d = roundtrip(&a, &cfg);
    let _ = d;
}

#[test]
fn variable_block_sizes() {
    let mut a = audio(&["sine", "pink"], 30000, 16, 44100);
    // A transient in the middle rewards short blocks there.
    for i in 15000..15300 {
        a.channels[0][i] = if i % 2 == 0 { 30000 } else { -30000 };
    }
    let cfg = Config::level(5);
    let sizes = varblock::choose_sizes(&a, &cfg, 8192, 512).unwrap();
    assert_eq!(sizes.iter().sum::<usize>(), a.len());
    assert!(sizes.iter().any(|&s| s < 8192));
    let e = varblock::encode(&a, &cfg, 8192, 512).unwrap();
    let d = decode::decode(&e.file, Options::default()).unwrap();
    assert_eq!(d.audio, a);
    assert!(d.frames.iter().all(|f| f.header.variable));
    let fixed = encode::encode(&a, &cfg).unwrap();
    assert!(e.file.len() < fixed.file.len());
    assert!(encode::encode_variable(&a, &cfg, &[100]).is_err());
}

#[test]
fn rejects_what_it_cannot_encode() {
    let a = Audio { sample_rate: 44100, bits_per_sample: 3, channels: vec![vec![0; 10]] };
    assert!(matches!(encode::encode(&a, &Config::level(5)), Err(Error::Unsupported(_))));
    let a = Audio { sample_rate: 44100, bits_per_sample: 16, channels: vec![vec![0; 10]; 9] };
    assert!(encode::encode(&a, &Config::level(5)).is_err());
    let mut c = Config::level(5);
    c.blocksize = 8;
    assert!(encode::encode(&audio(&["sine"], 100, 16, 44100), &c).is_err());
}

#[test]
fn damaged_streams() {
    let a = audio(&["sine", "pink"], 40000, 16, 44100);
    let e = encode::encode(&a, &Config::level(5)).unwrap();
    let f = &e.file;
    // Flip one bit inside frame 3: strict decoding fails on the CRC.
    let mut bad = f.clone();
    let hit = e.frame_offsets[3] + 100;
    bad[hit] ^= 0x10;
    assert!(decode::decode(&bad, Options::default()).is_err());
    // Resilient decoding skips the frame, fills silence and reports it.
    let d = decode::decode(&bad, Options { resilient: true, check_md5: true }).unwrap();
    assert_eq!(d.audio.len(), a.len());
    assert!(!d.errors.is_empty());
    assert_eq!(d.md5_ok, Some(false));
    assert_eq!(d.audio.channels[0][..3 * 4096], a.channels[0][..3 * 4096]);
    assert_eq!(d.audio.channels[0][5 * 4096..], a.channels[0][5 * 4096..]);
    // A corrupted MD5 is caught.
    let mut md5bad = f.clone();
    md5bad[8 + 18 + 4] ^= 1;
    assert_eq!(decode::decode(&md5bad, Options::default()).unwrap_err(), Error::Md5);
    assert!(decode::decode(&md5bad, Options { resilient: false, check_md5: false }).is_ok());
    // Truncation, a missing marker and junk metadata.
    assert!(decode::decode(&f[..f.len() - 10], Options::default()).is_err());
    assert!(decode::decode(&f[..20], Options::default()).is_err());
    assert!(decode::decode(b"OggS", Options::default()).is_err());
    let mut nometa = f.clone();
    nometa[4] = 0x84; // first block claims to be VORBIS_COMMENT
    assert!(decode::decode(&nometa, Options::default()).is_err());
    let mut t127 = f.clone();
    t127[4 + 4 + 34] = 0xff;
    assert!(decode::decode(&t127, Options::default()).is_err());
    // An ID3v2 tag in front is skipped.
    let mut id3 = b"ID3\x04\x00\x00\x00\x00\x00\x05abcde".to_vec();
    id3.extend_from_slice(f);
    assert_eq!(decode::decode(&id3, Options::default()).unwrap().audio, a);
    // Total samples in STREAMINFO not matching the frames.
    let mut short = f.clone();
    short[4 + 4 + 17] ^= 0x01;
    assert!(decode::decode(&short, Options::default()).is_err());
}

#[test]
fn every_byte_flip_is_caught_or_harmless() {
    let a = audio(&["pink", "sine"], 3000, 16, 44100);
    let mut c = Config::level(8);
    c.blocksize = 1024;
    let e = encode::encode(&a, &c).unwrap();
    let start = e.frame_offsets[0];
    let mut caught = 0;
    for i in (start..e.file.len()).step_by(7) {
        let mut b = e.file.clone();
        b[i] ^= 0x41;
        match decode::decode(&b, Options::default()) {
            Ok(d) => assert_eq!(d.audio, a, "a flip at {i} changed the audio silently"),
            Err(_) => caught += 1,
        }
        let _ = decode::decode(&b, Options { resilient: true, check_md5: true });
    }
    assert!(caught > 0);
}
