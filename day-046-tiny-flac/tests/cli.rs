//! The tflac command line: encode, decode, test, explain and diff.

use std::process::Command;
use tiny_flac::{wav, Audio};

fn tflac(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_tflac")).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
}

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("tflac-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().into_owned()
}

fn sample_wav(path: &str, channels: usize, bps: u32) -> Audio {
    let n = 12000;
    let a = Audio {
        sample_rate: 44100,
        bits_per_sample: bps,
        channels: (0..channels)
            .map(|c| (0..n).map(|i| ((i as f64 * (0.01 + c as f64 * 0.003)).sin() * ((1i64 << (bps - 2)) as f64)) as i32 + (i % 5)).collect())
            .collect(),
    };
    std::fs::write(path, wav::write(&a)).unwrap();
    a
}

#[test]
fn encode_decode_test_explain_diff() {
    let w = tmp("a.wav");
    let a = sample_wav(&w, 2, 16);
    let f = tmp("a.flac");
    for opts in [
        vec!["-0"],
        vec!["-8", "--libflac-vendor"],
        vec!["-5", "-b", "1024", "-l", "4", "-r", "1,4", "-q", "10", "-m"],
        vec!["-3", "-M", "-e", "-p", "-A", "tukey(0.4);partial_tukey(2)"],
        vec!["--no-mid-side", "--exact", "--padding", "64", "--vendor", "test"],
        vec!["--escapes", "--varblock"],
        vec!["--varblock", "4096/1024"],
    ] {
        let mut args = vec!["encode", &w, "-o", &f];
        args.extend(opts.iter());
        let (ok, _, err) = tflac(&args);
        assert!(ok, "{opts:?}: {err}");
        assert!(err.contains("of PCM"));
        let back = tmp("back.wav");
        let (ok, _, err) = tflac(&["decode", &f, "-o", &back]);
        assert!(ok, "{err}");
        assert_eq!(wav::read(&std::fs::read(&back).unwrap()).unwrap(), a);
        let (ok, out, _) = tflac(&["test", &f]);
        assert!(ok && out.contains("MD5 matches"));
    }
    let (ok, out, _) = tflac(&["explain", &f, "--frames", "2"]);
    assert!(ok && out.contains("STREAMINFO") && out.contains("subframe models") && out.contains("frame 1"));
    let g = tmp("b.flac");
    tflac(&["encode", &w, "-o", &g, "-8"]);
    let (ok, out, _) = tflac(&["diff", &f, &f]);
    assert!(ok && out.contains("identical"));
    let (ok, out, _) = tflac(&["diff", &f, &g]);
    assert!(ok && out.contains("audio identical"), "{out}");
    let h = tmp("c.flac");
    tflac(&["encode", &w, "-o", &h, "-0"]);
    let (_, out, _) = tflac(&["diff", &g, &h]);
    assert!(out.contains("first difference"), "{out}");
}

#[test]
fn channel_mask_comment_and_damage() {
    let w = tmp("m.wav");
    sample_wav(&w, 6, 24);
    let f = tmp("m.flac");
    assert!(tflac(&["encode", &w, "-o", &f, "-5"]).0);
    let (_, out, _) = tflac(&["explain", &f, "--frames", "0"]);
    assert!(out.contains("1 comments"), "{out}");
    let mut b = std::fs::read(&f).unwrap();
    let n = b.len();
    b[n / 2] ^= 0x20;
    let bad = tmp("bad.flac");
    std::fs::write(&bad, &b).unwrap();
    let (ok, out, _) = tflac(&["test", &bad]);
    assert!(!ok && out.contains("ERROR"));
    let (ok, _, err) = tflac(&["decode", "--resilient", &bad, "-o", &tmp("bad.wav")]);
    assert!(ok && err.contains("skipped damaged data"), "{err}");
}

#[test]
fn usage_and_errors() {
    assert!(!tflac(&[]).0);
    assert!(!tflac(&["frobnicate"]).0);
    assert!(!tflac(&["encode"]).0);
    assert!(!tflac(&["encode", "/nonexistent.wav"]).0);
    assert!(!tflac(&["encode", "x.wav", "--bogus"]).0);
    assert!(!tflac(&["encode", "x.wav", "-b"]).0);
    assert!(!tflac(&["encode", "x.wav", "-b", "abc"]).0);
    let w = tmp("u.wav");
    sample_wav(&w, 1, 16);
    assert!(!tflac(&["encode", &w, "-A", "kaiser"]).0);
    assert!(!tflac(&["decode"]).0);
    assert!(!tflac(&["decode", "--bogus"]).0);
    assert!(!tflac(&["decode", &w]).0);
    assert!(!tflac(&["explain"]).0);
    assert!(!tflac(&["diff", &w]).0);
    assert!(!tflac(&["diff", &w, &w, &w]).0);
    let (ok, out, _) = tflac(&["test", &w]);
    assert!(!ok && out.contains("ERROR"));
    // The default output name swaps the extension.
    assert!(tflac(&["encode", &w]).0);
    let f = w.replace(".wav", ".flac");
    assert!(std::path::Path::new(&f).exists());
    std::fs::remove_file(&w).unwrap();
    assert!(tflac(&["decode", &f]).0);
    assert!(std::path::Path::new(&w).exists());
}
