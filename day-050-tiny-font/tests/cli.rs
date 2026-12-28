//! The command line, end to end, through cli::run and the built binary.

use std::path::PathBuf;
use std::process::Command;

use tiny_font::cli::run;
use tiny_font::image::decode_pgm;
use tiny_font::FontError;

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

fn run_args(args: &[&str]) -> Result<String, FontError> {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    run(&args, &mut out)?;
    Ok(String::from_utf8(out).unwrap())
}

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tiny-font-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn info_summarizes_the_font() {
    let s = run_args(&["info", FONT]).unwrap();
    assert!(s.contains("units/em    2048"), "{s}");
    assert!(s.contains("glyphs      6253 (2607 compound"), "{s}");
    assert!(s.contains("all checksums match"));
    assert!(s.contains("format 12"));
    assert!(s.contains("kern        2727 pairs"));
    assert!(s.contains("long (32-bit)"));
    assert!(s.contains("2 components"));
}

#[test]
fn glyph_as_text_and_as_files() {
    let s = run_args(&["glyph", FONT, "o", "--size", "16"]).unwrap();
    assert!(s.starts_with("glyph 82: "), "{s}");
    assert!(s.contains('@'));
    let pgm = tmp("g.pgm");
    let s = run_args(&["glyph", FONT, "g", "--size", "64", "--out", pgm.to_str().unwrap()]).unwrap();
    assert!(s.contains("wrote"));
    let b = decode_pgm(&std::fs::read(&pgm).unwrap()).unwrap();
    assert!(b.width > 20 && b.height > 40);
    // Dark ink on white by default, coverage with --raw.
    assert_eq!(b.pixels[0], 255);
    run_args(&["glyph", FONT, "U+0067", "--size", "64", "--out", pgm.to_str().unwrap(), "--raw"]).unwrap();
    let raw = decode_pgm(&std::fs::read(&pgm).unwrap()).unwrap();
    assert_eq!(raw.pixels.iter().map(|&p| 255 - p).collect::<Vec<_>>(), b.pixels);
    assert!(run_args(&["glyph", FONT, "gid:74", "--size", "8"]).unwrap().starts_with("glyph 74:"));
}

#[test]
fn render_and_sheet_write_pngs() {
    let png = tmp("hello.png");
    let s = run_args(&["render", FONT, "Hello, curiosity!", "--size", "32", "--out", png.to_str().unwrap()]).unwrap();
    assert!(s.contains("wrote"), "{s}");
    let data = std::fs::read(&png).unwrap();
    assert_eq!(&data[1..4], b"PNG");
    let sheet = tmp("sheet.pgm");
    run_args(&["sheet", FONT, "--size", "12", "--out", sheet.to_str().unwrap()]).unwrap();
    let b = decode_pgm(&std::fs::read(&sheet).unwrap()).unwrap();
    assert!(b.height > 7 * 12);
    let two = tmp("two.pgm");
    run_args(&["render", FONT, "AV\\nVA", "--no-kern", "--padding", "0", "--out", two.to_str().unwrap()]).unwrap();
    assert!(decode_pgm(&std::fs::read(&two).unwrap()).unwrap().height > 60);
}

#[test]
fn errors_are_clear() {
    let usage = |r: Result<String, FontError>| matches!(r, Err(FontError::Usage(_)));
    assert!(usage(run_args(&[])));
    assert!(usage(run_args(&["frobnicate"])));
    assert!(usage(run_args(&["info"])));
    assert!(usage(run_args(&["glyph", FONT, "ab"])));
    assert!(usage(run_args(&["glyph", FONT, "U+ZZ"])));
    assert!(usage(run_args(&["glyph", FONT, "gid:99999"])));
    assert!(usage(run_args(&["glyph", FONT, "gid:x"])));
    assert!(usage(run_args(&["render", FONT, "x", "--out", "x.gif"])));
    assert!(run_args(&["help"]).unwrap().contains("usage:"));
    let e = run_args(&["info", "/no/such.ttf"]).unwrap_err();
    assert!(e.to_string().contains("/no/such.ttf"));
    assert!(run_args(&["glyph", FONT, "a", "--size", "0"]).is_err());
}

#[test]
fn malformed_fonts_fail_cleanly() {
    let data = std::fs::read(FONT).unwrap();
    let cut = tmp("cut.ttf");
    for len in [0, 11, 100, 400, 50_000, 614_160, 700_000] {
        std::fs::write(&cut, &data[..len]).unwrap();
        assert!(run_args(&["info", cut.to_str().unwrap()]).is_err(), "length {len}");
    }
    // Scribble over the glyf table: every glyph either loads or errors.
    let mut bad = data.clone();
    let mut seed = 7u32;
    for b in &mut bad[56_648..56_648 + 557_508] {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        if seed >> 28 == 0 {
            *b = (seed >> 16) as u8;
        }
    }
    let font = tiny_font::Font::from_bytes(bad).unwrap();
    let mut errors = 0;
    for gid in 0..font.num_glyphs() {
        match font.glyph(gid) {
            Ok(g) => {
                let _ = tiny_font::raster::rasterize_glyph(&g, font.units_per_em(), 12.0);
            }
            Err(_) => errors += 1,
        }
    }
    assert!(errors > 0);
}

#[test]
fn the_binary_reports_errors_with_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_tiny-font");
    let ok = Command::new(bin).args(["info", FONT]).output().unwrap();
    assert!(ok.status.success());
    assert!(String::from_utf8_lossy(&ok.stdout).contains("units/em"));
    let bad = Command::new(bin).args(["info", "/no/such.ttf"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad.stderr).starts_with("tiny-font: "));
    let usage = Command::new(bin).output().unwrap();
    assert_eq!(usage.status.code(), Some(2));
}
