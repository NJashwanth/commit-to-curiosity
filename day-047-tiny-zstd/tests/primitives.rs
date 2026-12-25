use tiny_zstd::bits::{BackReader, BitWriter, ForwardReader};
use tiny_zstd::fse;
use tiny_zstd::huffman::{self, HufCTable};
use tiny_zstd::tables::*;
use tiny_zstd::xxhash::{xxh64, Xxh64};

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

#[test]
fn xxh64_matches_reference_vectors() {
    // values from the python xxhash package (the reference C library)
    let mut long: Vec<u8> = (0..=255u8).cycle().take(768).collect();
    long.extend_from_slice(b"tail!");
    let mut s33 = b"0123456789abcdef0123456789abcdef".to_vec();
    s33.push(b'x');
    let cases: [(&[u8], u64, u64); 5] = [
        (b"", 0xef46db3751d8e999, 0x95584af7701f808d),
        (b"a", 0xd24ec4f1a98c6e5b, 0x747b860523d69ab6),
        (b"abc", 0x44bc2cf5ad770999, 0x1700e64f6f23509),
        (&s33, 0x3903d2645ffea35f, 0x3541c0c88d8e476a),
        (&long, 0x26bbff34e506daff, 0x972631b43989e150),
    ];
    for (data, h0, h1) in cases {
        assert_eq!(xxh64(data, 0), h0);
        assert_eq!(xxh64(data, 12345), h1);
        // streaming in odd pieces gives the same digest
        let mut s = Xxh64::new(12345);
        for c in data.chunks(7) {
            s.update(c);
        }
        assert_eq!(s.digest(), h1);
    }
}

#[test]
fn bit_streams_round_trip_both_ways() {
    let mut seed = 7;
    let items: Vec<(u64, u32)> = (0..5000)
        .map(|_| {
            let nb = (lcg(&mut seed) % 25) as u32;
            (lcg(&mut seed) & ((1 << nb) - 1), nb)
        })
        .collect();
    let mut w = BitWriter::new();
    for &(v, nb) in &items {
        w.add(v, nb);
    }
    let fwd = w.finish();
    let mut r = ForwardReader::new(&fwd);
    for &(v, nb) in &items {
        assert_eq!(r.read(nb), v);
    }
    // backward: written in order, read in reverse
    let mut w = BitWriter::new();
    for &(v, nb) in &items {
        w.add(v, nb);
    }
    let back = w.close();
    let mut r = BackReader::new(&back).unwrap();
    for &(v, nb) in items.iter().rev() {
        assert_eq!(r.read(nb), v);
    }
    assert_eq!(r.remaining(), 0);
    assert!(!r.overflowed());
    r.read(3);
    assert!(r.overflowed());
    assert!(BackReader::new(&[]).is_err());
    assert!(BackReader::new(&[1, 0]).is_err());
}

#[test]
fn code_tables_are_inverse() {
    for ll in 0..=131_071u32 {
        let c = ll_code(ll);
        let (base, bits) = LL_CODES[c];
        assert!(ll >= base && ll - base < (1 << bits), "ll {ll}");
    }
    for ml in 3..=131_074u32 {
        let c = ml_code(ml);
        let (base, bits) = ML_CODES[c];
        assert!(ml >= base && ml - base < (1 << bits), "ml {ml}");
    }
    assert_eq!(of_code(1), 0);
    assert_eq!(of_code(4), 2);
    assert_eq!(of_code((1 << 20) + 7), 20);
    // the predefined distributions fill their tables
    for (norm, log) in [
        (&LL_DEFAULT[..], LL_DEFAULT_LOG),
        (&ML_DEFAULT[..], ML_DEFAULT_LOG),
        (&OF_DEFAULT[..], OF_DEFAULT_LOG),
    ] {
        let s: i32 = norm.iter().map(|&c| (c as i32).abs()).sum();
        assert_eq!(s, 1 << log);
        fse::build_dtable(norm, log).unwrap();
    }
}

#[test]
fn fse_headers_round_trip() {
    let mut seed = 99;
    for (norm, log) in [
        (&LL_DEFAULT[..], LL_DEFAULT_LOG),
        (&ML_DEFAULT[..], ML_DEFAULT_LOG),
        (&OF_DEFAULT[..], OF_DEFAULT_LOG),
    ] {
        let h = fse::write_ncount(norm, log);
        let (back, l2, used) = fse::read_ncount(&h, 60, 9).unwrap();
        assert_eq!((back.as_slice(), l2, used), (norm, log, h.len()));
    }
    for _ in 0..500 {
        let nsym = 2 + (lcg(&mut seed) % 50) as usize;
        let counts: Vec<u32> = (0..nsym)
            .map(|_| {
                if lcg(&mut seed) % 4 == 0 {
                    0
                } else {
                    (lcg(&mut seed) % 1000) as u32
                }
            })
            .collect();
        if counts.iter().filter(|&&c| c > 0).count() < 2 {
            continue;
        }
        let log = 6 + (lcg(&mut seed) % 4) as u32;
        let norm = fse::normalize(&counts, log);
        let s: i32 = norm.iter().map(|&c| c as i32).sum();
        assert_eq!(s, 1 << log);
        let h = fse::write_ncount(&norm, log);
        let (back, l2, used) = fse::read_ncount(&h, 255, 9).unwrap();
        assert_eq!(back, norm);
        assert_eq!(l2, log);
        assert_eq!(used, h.len());
    }
    assert!(fse::read_ncount(&[], 35, 9).is_err());
    assert!(fse::read_ncount(&[0x0f], 35, 9).is_err()); // log 20
}

#[test]
fn fse_encodes_and_decodes_sequences_of_symbols() {
    let mut seed = 5;
    for round in 0..200 {
        let nsym = 2 + round % 30;
        let msg: Vec<u8> = (0..1 + lcg(&mut seed) as usize % 3000)
            .map(|_| {
                let r = lcg(&mut seed) % 1000;
                ((r * r) % (nsym as u64 * nsym as u64) / nsym as u64) as u8
            })
            .collect();
        let mut counts = vec![0u32; nsym];
        for &s in &msg {
            counts[s as usize] += 1;
        }
        if counts.iter().filter(|&&c| c > 0).count() < 2 {
            continue;
        }
        let log = 5 + (round % 5) as u32;
        let mut norm = fse::normalize(&counts, log);
        // sprinkle in a -1 cell for an unused rare symbol to exercise it
        if round % 3 == 0 {
            if let Some(i) = norm.iter().position(|&c| c > 2) {
                norm[i] -= 1;
                norm.push(-1);
            }
        }
        let ct = fse::build_ctable(&norm, log).unwrap();
        let dt = fse::build_dtable(&norm, log).unwrap();
        let mut w = BitWriter::new();
        let mut st = fse::CState::init(&ct, *msg.last().unwrap());
        for &s in msg[..msg.len() - 1].iter().rev() {
            st.encode(&ct, &mut w, s);
        }
        st.flush(&ct, &mut w);
        let bits = w.bit_len() as f64;
        let stream = w.close();
        let mut r = BackReader::new(&stream).unwrap();
        let mut ds = fse::DState::init(&dt, &mut r);
        for (i, &s) in msg.iter().enumerate() {
            assert_eq!(ds.symbol(&dt), s);
            if i + 1 < msg.len() {
                ds.update(&dt, &mut r);
            }
        }
        assert_eq!(r.remaining(), 0);
        let est = fse::cost_bits(&counts, &norm, log).unwrap();
        assert!(
            bits < est + log as f64 + 2.0 + msg.len() as f64 * 0.05,
            "{bits} vs {est}"
        );
    }
    let rle = fse::rle_dtable(7);
    assert_eq!(rle.entries[0].sym, 7);
    assert!(fse::build_dtable(&[3, 3], 3).is_err());
}

#[test]
fn package_merge_limits_lengths_and_stays_complete() {
    // Fibonacci counts force a deep tree
    let mut fib = vec![1u32, 1];
    while fib.len() < 30 {
        let n = fib[fib.len() - 1] + fib[fib.len() - 2];
        fib.push(n);
    }
    for limit in [8, 11] {
        let lens = huffman::code_lengths(&fib, limit);
        assert!(lens.iter().all(|&l| l >= 1 && l as u32 <= limit));
        let kraft: f64 = lens.iter().map(|&l| 0.5f64.powi(l as i32)).sum();
        assert!((kraft - 1.0).abs() < 1e-12);
    }
    // unlimited on a small alphabet equals the Huffman cost
    let counts = [45u32, 13, 12, 16, 9, 5];
    let lens = huffman::code_lengths(&counts, 11);
    let cost: u32 = counts.iter().zip(&lens).map(|(&c, &l)| c * l as u32).sum();
    assert_eq!(cost, 224);
    assert_eq!(huffman::code_lengths(&[0, 5, 0], 11), vec![0, 1, 0]);
}

#[test]
fn huffman_trees_and_streams_round_trip() {
    let mut seed = 11;
    for round in 0..120 {
        let alphabet = 2 + (round * 7) % 255;
        let n = 1 + (lcg(&mut seed) % 5000) as usize;
        let syms: Vec<u8> = (0..n)
            .map(|_| {
                let r = lcg(&mut seed) % 10_000;
                ((r * r / 10_000) * alphabet as u64 / 10_000) as u8
            })
            .collect();
        let mut counts = vec![0u32; 256];
        for &s in &syms {
            counts[s as usize] += 1;
        }
        if counts.iter().filter(|&&c| c > 0).count() < 2 {
            continue;
        }
        let ct = HufCTable::from_lengths(&huffman::code_lengths(&counts, 11));
        let tree = ct.write_tree();
        let (dt, used) = huffman::read_tree(&tree).unwrap();
        assert_eq!(used, tree.len());
        let mut out = Vec::new();
        huffman::decode_stream(&dt, &ct.encode_stream(&syms), n, &mut out).unwrap();
        assert_eq!(out, syms);
        if n >= 16 {
            let mut out = Vec::new();
            huffman::decode_four(&dt, &ct.encode_four(&syms).unwrap(), n, &mut out).unwrap();
            assert_eq!(out, syms);
        }
    }
}

#[test]
fn huffman_spec_example_codes() {
    // RFC 8878 section 4.2.1: weights 4 3 2 0 1 1 give A=1 B=01 C=001 E=0000 F=0001
    let t = HufCTable::from_weights(&[4, 3, 2, 0, 1, 1]);
    assert_eq!(t.codes[0], (1, 1));
    assert_eq!(t.codes[1], (1, 2));
    assert_eq!(t.codes[2], (1, 3));
    assert_eq!(t.codes[3].1, 0);
    assert_eq!(t.codes[4], (0, 4));
    assert_eq!(t.codes[5], (1, 4));
    let d = huffman::dtable_from_weights(&[4, 3, 2, 0, 1, 1]).unwrap();
    assert_eq!(d.max_bits, 4);
    assert!(huffman::dtable_from_weights(&[1, 1, 1]).is_err());
    assert!(huffman::read_tree(&[]).is_err());
    assert!(huffman::read_tree(&[200]).is_err());
}
