//! Round trips through the encoder at every level, on text, binary, runs,
//! noise, tiny inputs and dictionaries.

use tiny_zstd::decode::{self};
use tiny_zstd::matcher::{offset_value, Seq};
use tiny_zstd::{compress, compress_with, decompress, Dictionary, Options};

fn data(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn noise(n: usize, mut seed: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        })
        .collect()
}

#[test]
fn every_level_round_trips_text_and_binary() {
    let text = data("text.txt");
    let bin = data("binary.bin");
    let mut last = usize::MAX;
    for level in [
        -7, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    ] {
        let c = compress(&text, level);
        assert_eq!(decompress(&c, None).unwrap(), text, "text level {level}");
        let b = compress(&bin, level);
        assert_eq!(decompress(&b, None).unwrap(), bin, "binary level {level}");
        if level >= 3 && level % 4 == 3 {
            // stronger levels do not get worse on text by more than noise
            assert!(
                c.len() <= last + last / 50,
                "level {level}: {} after {last}",
                c.len()
            );
            last = c.len();
        }
    }
    assert!(compress(&text, 19).len() < compress(&text, 1).len() * 85 / 100);
}

#[test]
fn edge_inputs_round_trip() {
    for n in [
        0usize, 1, 2, 3, 4, 7, 8, 9, 31, 32, 33, 100, 255, 256, 257, 1023, 1024, 4095, 4096, 70_000,
    ] {
        for input in [
            noise(n, n as u64 + 1),
            vec![b'a'; n],
            (0..n).map(|i| (i % 7) as u8).collect::<Vec<u8>>(),
        ] {
            for level in [1, 5, 16] {
                let c = compress(&input, level);
                assert_eq!(decompress(&c, None).unwrap(), input, "n {n} level {level}");
            }
        }
    }
    // runs: whole blocks become RLE blocks
    let zeros = vec![0u8; 400_000];
    let c = compress(&zeros, 3);
    assert!(c.len() < 40, "{}", c.len());
    let (_, info) = decode::explain(&c, None).unwrap();
    assert!(info[0].blocks.iter().all(|b| b.kind == "rle"));
    // noise stays raw
    let n = noise(300_000, 9);
    let c = compress(&n, 19);
    assert!(c.len() <= n.len() + 40);
    let (_, info) = decode::explain(&c, None).unwrap();
    assert!(info[0].blocks.iter().all(|b| b.kind == "raw"));
}

#[test]
fn options_and_large_inputs() {
    let text = data("text.txt");
    let mut big = Vec::new();
    for k in 0..12 {
        big.extend_from_slice(&text[(k * 9_000) % 100_000..]);
    }
    let opts = Options {
        level: 6,
        checksum: false,
        window_log: Some(17),
        dict_id: true,
    };
    let (c, st) = compress_with(&big, &opts, None);
    assert_eq!(decompress(&c, None).unwrap(), big);
    let (_, info) = decode::explain(&c, None).unwrap();
    assert!(!info[0].header.checksum);
    assert_eq!(info[0].header.window_size, 1 << 17);
    assert!(!info[0].header.single_segment);
    assert!(st.blocks[2] > 10 && st.sequences > 1000);
    // tables get reused between blocks
    assert!(st.lit_modes[3] + st.seq_modes.iter().map(|m| m[3]).sum::<usize>() > 0);
    // a big window finds the repeats
    let (c2, _) = compress_with(
        &big,
        &Options {
            window_log: Some(22),
            ..opts.clone()
        },
        None,
    );
    assert!(c2.len() < c.len());
    assert_eq!(decompress(&c2, None).unwrap(), big);
}

#[test]
fn dictionaries_help_small_inputs() {
    let small = data("small.txt");
    let d = Dictionary::parse(&data("http.dict")).unwrap();
    let plain = compress(&small, 9);
    for level in [1, 3, 9, 19] {
        let (c, _) = compress_with(
            &small,
            &Options {
                level,
                ..Default::default()
            },
            Some(&d),
        );
        assert_eq!(decompress(&c, Some(&d)).unwrap(), small, "level {level}");
        assert!(
            c.len() < plain.len(),
            "level {level}: {} vs {}",
            c.len(),
            plain.len()
        );
        let (_, info) = decode::explain(&c, Some(&d)).unwrap();
        assert_eq!(info[0].header.dict_id, d.id);
    }
    // the ID can be left out; the decoder then takes the dictionary on trust
    let (c, _) = compress_with(
        &small,
        &Options {
            dict_id: false,
            ..Default::default()
        },
        Some(&d),
    );
    assert_eq!(decompress(&c, Some(&d)).unwrap(), small);
    let raw = Dictionary::parse(&data("raw.dict")).unwrap();
    let (c, _) = compress_with(&small, &Options::default(), Some(&raw));
    assert_eq!(decompress(&c, Some(&raw)).unwrap(), small);
}

#[test]
fn repeat_offsets_follow_the_decoder_rules() {
    let mut reps = [1, 4, 8];
    assert_eq!(offset_value(4, 5, &mut reps), 2);
    assert_eq!(reps, [4, 1, 8]);
    assert_eq!(offset_value(4, 5, &mut reps), 1);
    assert_eq!(reps, [4, 1, 8]);
    // with no literals, code 1 means the second offset, 3 means first minus one
    assert_eq!(offset_value(1, 0, &mut reps), 1);
    assert_eq!(reps, [1, 4, 8]);
    let mut r = [10, 20, 30];
    assert_eq!(offset_value(9, 0, &mut r), 3);
    assert_eq!(r, [9, 10, 20]);
    assert_eq!(offset_value(20, 0, &mut r), 2);
    assert_eq!(r, [20, 9, 10]);
    assert_eq!(offset_value(77, 3, &mut r), 80);
    assert_eq!(r, [77, 20, 9]);
    let s = Seq {
        ll: 1,
        ml: 4,
        off: 2,
    };
    assert_eq!(s, s.clone());
}
