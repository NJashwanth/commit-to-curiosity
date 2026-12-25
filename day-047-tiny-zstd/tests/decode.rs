//! The decoder against frames written by libzstd (see scripts/make_fixtures.py).

use tiny_zstd::decode::{self, Limits};
use tiny_zstd::{decompress, Dictionary, Error};

fn data(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn reads_libzstd_frames_at_every_kind_of_level() {
    let text = data("text.txt");
    for l in ["-5", "1", "3", "9", "19"] {
        assert_eq!(
            decompress(&data(&format!("text.l{l}.zst")), None).unwrap(),
            text,
            "level {l}"
        );
    }
    let bin = data("binary.bin");
    assert_eq!(decompress(&data("binary.l6.zst"), None).unwrap(), bin);
    assert_eq!(decompress(&data("binary.l22.zst"), None).unwrap(), bin);
    // a streamed frame: no content size, window descriptor
    let (out, info) = decode::explain(&data("text.nosize.zst"), None).unwrap();
    assert_eq!(out, text);
    assert_eq!(info[0].header.content_size, None);
    assert!(!info[0].header.single_segment);
}

#[test]
fn explains_the_structure() {
    let (_, info) = decode::explain(&data("text.l19.zst"), None).unwrap();
    let f = &info[0];
    assert_eq!(f.header.content_size, Some(160_000));
    assert!(f.header.checksum);
    assert!(f.blocks.len() >= 2);
    assert_eq!(
        f.blocks.iter().map(|b| b.regenerated).sum::<usize>(),
        160_000
    );
    let b = &f.blocks[0];
    assert_eq!(b.kind, "compressed");
    assert_eq!(b.streams, 4);
    assert!(b.sequences > 1000);
    assert!(b.repeat_offsets_used > 0);
    assert_eq!(b.literals + b.matched, b.regenerated);
    // the second block can reuse tables
    let (_, info) = decode::explain(&data("zeros.zst"), None).unwrap();
    assert!(info[0].blocks.iter().all(|b| b.kind != "raw"));
}

#[test]
fn reads_dictionary_frames() {
    let small = data("small.txt");
    let d = Dictionary::parse(&data("http.dict")).unwrap();
    assert!(d.formatted && d.id != 0);
    assert_eq!(
        decompress(&data("small.dict.zst"), Some(&d)).unwrap(),
        small
    );
    assert!(matches!(
        decompress(&data("small.dict.zst"), None),
        Err(Error::Dictionary(_))
    ));
    let other = Dictionary::parse(&{
        let mut v = data("http.dict");
        v[4] ^= 1;
        v
    })
    .unwrap();
    assert!(matches!(
        decompress(&data("small.dict.zst"), Some(&other)),
        Err(Error::Dictionary(_))
    ));
    let raw = Dictionary::parse(&data("raw.dict")).unwrap();
    assert!(!raw.formatted);
    assert_eq!(
        decompress(&data("small.rawdict.zst"), Some(&raw)).unwrap(),
        small
    );
    // without its dictionary a raw-dict frame reaches before the start
    assert!(decompress(&data("small.rawdict.zst"), None).is_err());
}

#[test]
fn reads_edge_cases() {
    assert_eq!(decompress(&data("empty.zst"), None).unwrap(), b"");
    assert_eq!(
        decompress(&data("zeros.zst"), None).unwrap(),
        vec![0u8; 300_000]
    );
    let mut want = b"first frame ".to_vec();
    want.extend_from_slice(&b"second frame ".repeat(400));
    let (out, info) = decode::explain(&data("multi.zst"), None).unwrap();
    assert_eq!(out, want);
    assert_eq!(info.len(), 3);
    assert!(info[1].skippable);
    assert_eq!(
        decode::frame_content_size(&data("zeros.zst")).unwrap(),
        Some(300_000)
    );
    assert!(decode::frame_content_size(b"nope").is_err());
}

#[test]
fn rejects_bad_input_without_panicking() {
    assert!(decompress(b"", None).is_err());
    assert!(decompress(b"\x28\xb5\x2f", None).is_err());
    assert!(matches!(
        decompress(b"PK\x03\x04", None),
        Err(Error::Corrupt(_))
    ));
    let good = data("text.l3.zst");
    // the checksum catches a wrong byte that still decodes
    let mut c = good.clone();
    let n = c.len();
    c[n - 1] ^= 0x40;
    assert!(matches!(decompress(&c, None), Err(Error::Checksum { .. })));
    // truncations
    for cut in [5, 9, 100, good.len() / 2, good.len() - 5] {
        assert!(decompress(&good[..cut], None).is_err(), "cut {cut}");
    }
    // limits
    let lim = Limits {
        max_window: 1 << 31,
        max_output: 1000,
    };
    let mut out = Vec::new();
    assert!(matches!(
        decode::decompress_into(&good, None, lim, &mut out, None),
        Err(Error::TooLarge(_))
    ));
    let mut out = Vec::new();
    let lim = Limits {
        max_window: 1 << 10,
        max_output: 1 << 40,
    };
    assert!(decode::decompress_into(&data("text.nosize.zst"), None, lim, &mut out, None).is_err());
    // every error formats
    for e in [
        Error::Truncated("x"),
        Error::Corrupt("x"),
        Error::Dictionary("x"),
        Error::Checksum {
            expected: 1,
            actual: 2,
        },
        Error::TooLarge("x"),
    ] {
        assert!(!e.to_string().is_empty());
    }
}

#[test]
fn survives_random_damage() {
    // flip, zero and shuffle bytes all over libzstd frames: never a panic,
    // and anything that decodes without error and has a checksum is right
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let frames = [
        "text.l1.zst",
        "text.l19.zst",
        "binary.l22.zst",
        "small.dict.zst",
        "multi.zst",
        "text.nosize.zst",
    ];
    let d = Dictionary::parse(&data("http.dict")).unwrap();
    let mut errors = 0;
    for f in frames {
        let good = data(f);
        let (want, info) = decode::explain(&good, Some(&d)).unwrap();
        let checked = info.iter().all(|i| i.skippable || i.header.checksum);
        for _ in 0..250 {
            let mut c = good.clone();
            for _ in 0..1 + rnd() % 3 {
                let i = (rnd() as usize) % c.len();
                match rnd() % 3 {
                    0 => c[i] ^= 1 << (rnd() % 8),
                    1 => c[i] = 0,
                    _ => c[i] = rnd() as u8,
                }
            }
            match decompress(&c, Some(&d)) {
                Ok(out) => {
                    if checked {
                        assert_eq!(out, want, "{f}: checksummed frame decoded wrongly");
                    }
                }
                Err(_) => errors += 1,
            }
        }
    }
    assert!(errors > 1000, "only {errors} damaged frames were rejected");
}
