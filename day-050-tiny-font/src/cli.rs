//! The `tiny-font` command line.

use std::io::Write;

use crate::compare::{compare, report};
use crate::error::{FontError, Result};
use crate::font::Font;
use crate::image::save;
use crate::layout::{render_text, LayoutOptions};
use crate::raster::{rasterize_glyph, Bitmap};
use crate::reader::tag_str;

pub const USAGE: &str = "\
usage:
  tiny-font info FONT
  tiny-font glyph FONT CHAR [--size PX] [--out FILE.pgm|.png] [--raw]
  tiny-font render FONT TEXT [--size PX] [--out FILE.png|.pgm] [--padding PX] [--no-kern] [--raw]
  tiny-font sheet FONT [--size PX] [--out FILE.png|.pgm] [--raw]
  tiny-font compare FONT [--size PX] [--refs DIR] [--glyphs]

CHAR is a character, U+XXXX or gid:N. Images are dark ink on white unless
--raw, which writes coverage (255 = fully inside the glyph). Without --out,
glyph prints the bitmap as text. compare reads FreeType reference bitmaps from
DIR/size-PX (default reference/) and reports pixel errors; --glyphs lists
every glyph.";

/// Parsed flags shared by the commands.
#[derive(Debug, Default)]
struct Opts {
    positional: Vec<String>,
    size: Option<f64>,
    out: Option<String>,
    padding: Option<usize>,
    no_kern: bool,
    raw: bool,
    refs: Option<String>,
    glyphs: bool,
}

fn usage(msg: impl std::fmt::Display) -> FontError {
    FontError::Usage(format!("{msg}\n\n{USAGE}"))
}

fn parse_opts(args: &[String]) -> Result<Opts> {
    let mut o = Opts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| usage(format!("{name} needs a value")));
        match a.as_str() {
            "--size" => {
                let v = value("--size")?;
                o.size = Some(v.parse().map_err(|_| usage(format!("--size {v:?} is not a number")))?);
            }
            "--out" => o.out = Some(value("--out")?),
            "--padding" => {
                let v = value("--padding")?;
                o.padding = Some(v.parse().map_err(|_| usage(format!("--padding {v:?} is not a whole number")))?);
            }
            "--refs" => o.refs = Some(value("--refs")?),
            "--glyphs" => o.glyphs = true,
            "--no-kern" => o.no_kern = true,
            "--raw" => o.raw = true,
            s if s.starts_with("--") => return Err(usage(format!("unknown option {s}"))),
            _ => o.positional.push(a.clone()),
        }
    }
    Ok(o)
}

/// Run a command line (without the program name), writing text to `out`.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<()> {
    let Some((cmd, rest)) = args.split_first() else { return Err(usage("no command given")) };
    let opts = parse_opts(rest)?;
    let need = |n: usize| -> Result<()> {
        if opts.positional.len() == n {
            Ok(())
        } else {
            Err(usage(format!("{cmd} takes {n} argument{}", if n == 1 { "" } else { "s" })))
        }
    };
    let w = |e: std::io::Error| FontError::Io(e.to_string());
    match cmd.as_str() {
        "info" => {
            need(1)?;
            let font = Font::open(&opts.positional[0])?;
            write!(out, "{}", info(&font, &opts.positional[0])?).map_err(w)
        }
        "glyph" => {
            need(2)?;
            let font = Font::open(&opts.positional[0])?;
            let gid = parse_char(&font, &opts.positional[1])?;
            let size = opts.size.unwrap_or(64.0);
            let g = rasterize_glyph(&font.glyph(gid)?, font.units_per_em(), size)?;
            let (adv, lsb) = font.h_metrics(gid);
            writeln!(
                out,
                "glyph {gid}: {}x{} px at {size} px/em, left {} top {}, advance {adv} lsb {lsb} (font units)",
                g.bitmap.width, g.bitmap.height, g.left, g.top
            )
            .map_err(w)?;
            match &opts.out {
                Some(path) => {
                    save(&finish(&g.bitmap, opts.raw), path)?;
                    writeln!(out, "wrote {path}").map_err(w)
                }
                None => write!(out, "{}", ascii_art(&g.bitmap)).map_err(w),
            }
        }
        "render" | "sheet" => {
            let (text, size) = if cmd == "render" {
                need(2)?;
                (opts.positional[1].replace("\\n", "\n"), opts.size.unwrap_or(32.0))
            } else {
                need(1)?;
                (glyph_sheet_text(), opts.size.unwrap_or(24.0))
            };
            let font = Font::open(&opts.positional[0])?;
            let b = render_text(&font, &text, size, opts.padding.unwrap_or(8), LayoutOptions { kerning: !opts.no_kern })?;
            let path = opts.out.clone().unwrap_or_else(|| format!("{cmd}.png"));
            save(&finish(&b, opts.raw), &path)?;
            writeln!(out, "wrote {path} ({}x{} px, {size} px/em)", b.width, b.height).map_err(w)
        }
        "compare" => {
            need(1)?;
            let font = Font::open(&opts.positional[0])?;
            let size = opts.size.unwrap_or(24.0);
            let dir = std::path::Path::new(opts.refs.as_deref().unwrap_or("reference")).join(format!("size-{size}"));
            let results = compare(&font, &dir, size)?;
            write!(out, "{}", report(&results, size, opts.glyphs)).map_err(w)
        }
        "help" | "--help" | "-h" => writeln!(out, "{USAGE}").map_err(w),
        other => Err(usage(format!("unknown command {other:?}"))),
    }
}

fn finish(b: &Bitmap, raw: bool) -> Bitmap {
    if raw {
        b.clone()
    } else {
        b.inverted()
    }
}

/// Printable ASCII and some accented letters, 16 to a row.
pub fn glyph_sheet_text() -> String {
    let chars: Vec<char> = (0x21u8..0x7f).map(|c| c as char).chain("éüÅßøçñäöÆœ€".chars()).collect();
    chars.chunks(16).map(|row| row.iter().collect::<String>()).collect::<Vec<_>>().join("\n")
}

/// Parse a character argument: the character itself, U+XXXX or gid:N.
pub fn parse_char(font: &Font, s: &str) -> Result<u16> {
    if let Some(n) = s.strip_prefix("gid:") {
        let gid: u16 = n.parse().map_err(|_| usage(format!("{s:?} is not a glyph id")))?;
        if gid >= font.num_glyphs() {
            return Err(usage(format!("glyph {gid} is past the font's {} glyphs", font.num_glyphs())));
        }
        return Ok(gid);
    }
    let c = if let Some(hex) = s.strip_prefix("U+").or_else(|| s.strip_prefix("u+")) {
        u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).ok_or_else(|| usage(format!("{s:?} is not a code point")))?
    } else {
        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) => c,
            _ => return Err(usage(format!("{s:?} is not one character (use U+XXXX or gid:N)"))),
        }
    };
    Ok(font.glyph_index(c))
}

/// A summary of the font's tables and metrics.
pub fn info(font: &Font, path: &str) -> Result<String> {
    let mut s = String::new();
    let tags: Vec<String> = font.directory.tables.iter().map(|t| tag_str(&t.tag)).collect();
    let bad = font.checksum_mismatches();
    let checks = if bad.is_empty() { "all checksums match".to_string() } else { format!("checksum mismatch: {}", bad.join(" ")) };
    let mut compound = 0;
    let mut empty = 0;
    for gid in 0..font.num_glyphs() {
        let g = font.glyph(gid)?;
        if g.components > 0 {
            compound += 1;
        } else if g.is_empty() {
            empty += 1;
        }
    }
    let h = &font.head;
    let c = &font.cmap_choice;
    s += &format!("{path}\n");
    s += &format!("  tables      {} ({checks})\n               {}\n", tags.len(), tags.join(" "));
    s += &format!("  units/em    {}\n", h.units_per_em);
    s += &format!("  glyphs      {} ({compound} compound, {empty} blank)\n", font.num_glyphs());
    s += &format!("  bbox        x {}..{}, y {}..{}\n", h.x_min, h.x_max, h.y_min, h.y_max);
    s += &format!("  loca        {}\n", if h.index_to_loc_format == 0 { "short (offset / 2)" } else { "long (32-bit)" });
    s += &format!(
        "  cmap        platform {} encoding {} format {}, {} code points\n",
        c.platform,
        c.encoding,
        c.format,
        font.cmap.mapped_count()
    );
    let hh = &font.hhea;
    s += &format!(
        "  hhea        ascender {}, descender {}, line gap {}, line height {}, {} h-metrics\n",
        hh.ascender,
        hh.descender,
        hh.line_gap,
        hh.line_height(),
        hh.num_h_metrics
    );
    s += &format!("  kern        {} pairs\n", font.kern.len());
    for ch in ['A', 'g', '\u{e9}'] {
        let gid = font.glyph_index(ch);
        let (adv, lsb) = font.h_metrics(gid);
        let g = font.glyph(gid)?;
        s += &format!(
            "  '{ch}'         glyph {gid}: advance {adv}, lsb {lsb}, {} contours, {} points{}\n",
            g.contours.len(),
            g.num_points(),
            if g.components > 0 { format!(", {} components", g.components) } else { String::new() }
        );
    }
    Ok(s)
}

/// The bitmap as text, darker characters for more coverage.
pub fn ascii_art(b: &Bitmap) -> String {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let mut s = String::new();
    for y in 0..b.height {
        for x in 0..b.width {
            let v = b.get(x, y) as usize;
            s.push(RAMP[(v * (RAMP.len() - 1) + 127) / 255] as char);
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_art_ramp() {
        let b = Bitmap { width: 3, height: 1, pixels: vec![0, 128, 255] };
        assert_eq!(ascii_art(&b), " +@\n");
    }

    #[test]
    fn sheet_text_rows() {
        let t = glyph_sheet_text();
        assert_eq!(t.lines().count(), 7);
        assert!(t.lines().all(|l| l.chars().count() <= 16));
        assert!(t.starts_with("!\"#$"));
    }

    #[test]
    fn option_errors() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(parse_opts(&args(&["--size"])).is_err());
        assert!(parse_opts(&args(&["--size", "big"])).is_err());
        assert!(parse_opts(&args(&["--padding", "-1"])).is_err());
        assert!(parse_opts(&args(&["--wat"])).is_err());
        let o = parse_opts(&args(&["a", "--size", "12.5", "--no-kern", "--raw", "--padding", "3", "--out", "x.png"])).unwrap();
        assert_eq!((o.size, o.padding, o.no_kern, o.raw), (Some(12.5), Some(3), true, true));
        assert_eq!(o.out.as_deref(), Some("x.png"));
        assert_eq!(o.positional, vec!["a"]);
    }
}
