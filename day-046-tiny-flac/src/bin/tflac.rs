//! tflac: encode, decode, test, explain and diff FLAC files.

use std::time::Instant;
use tiny_flac::decode::{self, Options};
use tiny_flac::encode::{self, Config, LIBFLAC_VENDOR};
use tiny_flac::window::Apodization;
use tiny_flac::{md5, varblock, wav};

const USAGE: &str = "usage:
  tflac encode IN.wav -o OUT.flac [-0..-8] [-b N] [-l N] [-r [MIN,]MAX] [-m|-M|--no-mid-side]
               [-e] [-p] [-q N] [-A FUNCS] [--exact] [--escapes] [--varblock [TOP/MIN]]
               [--libflac-vendor] [--vendor S] [--padding N] [--threads N]
  tflac decode IN.flac -o OUT.wav [--resilient]
  tflac test IN.flac...
  tflac explain IN.flac [--frames N]
  tflac diff A.flac B.flac";

fn read(p: &str) -> Result<Vec<u8>, String> {
    std::fs::read(p).map_err(|e| format!("{p}: {e}"))
}

fn write(p: &str, d: &[u8]) -> Result<(), String> {
    std::fs::write(p, d).map_err(|e| format!("{p}: {e}"))
}

fn take<'a>(args: &'a [String], i: &mut usize, what: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i).map(|s| s.as_str()).ok_or_else(|| format!("{what} needs a value"))
}

fn num<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("not a number: {s}"))
}

fn cmd_encode(args: &[String]) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut cfg = Config::level(5);
    let mut tweaks: Vec<(usize, String)> = Vec::new();
    let mut varblock: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" => output = Some(take(args, &mut i, "-o")?.to_string()),
            "-0" | "-1" | "-2" | "-3" | "-4" | "-5" | "-6" | "-7" | "-8" => {
                let keep = (cfg.exact_rice, cfg.escapes, cfg.vendor.clone(), cfg.padding, cfg.threads);
                cfg = Config::level(num(&a[1..])?);
                (cfg.exact_rice, cfg.escapes, cfg.vendor, cfg.padding, cfg.threads) = keep;
            }
            "-b" | "-l" | "-r" | "-q" | "-A" => tweaks.push((0, format!("{a} {}", take(args, &mut i, a)?))),
            "-m" | "-M" | "--no-mid-side" | "-e" | "-p" => tweaks.push((0, a.to_string())),
            "--exact" => cfg.exact_rice = true,
            "--escapes" => {
                cfg.exact_rice = true;
                cfg.escapes = true;
            }
            "--varblock" => {
                let next = args.get(i + 1).filter(|s| s.contains('/'));
                varblock = Some(match next {
                    Some(s) => {
                        i += 1;
                        let (t, m) = s.split_once('/').unwrap();
                        (num(t)?, num(m)?)
                    }
                    None => (8192, 512),
                });
            }
            "--libflac-vendor" => cfg.vendor = LIBFLAC_VENDOR.into(),
            "--vendor" => cfg.vendor = take(args, &mut i, a)?.to_string(),
            "--padding" => cfg.padding = Some(num(take(args, &mut i, a)?)?),
            "--threads" => cfg.threads = num::<usize>(take(args, &mut i, a)?)?.max(1),
            _ if a.starts_with('-') => return Err(format!("unknown option {a}")),
            _ => input = Some(a.to_string()),
        }
        i += 1;
    }
    // Apply flag tweaks after the level, the way flac's options override -N.
    for (_, t) in tweaks {
        let mut it = t.splitn(2, ' ');
        let f = it.next().unwrap();
        let v = it.next().unwrap_or("");
        match f {
            "-b" => cfg.blocksize = num(v)?,
            "-l" => cfg.max_lpc_order = num(v)?,
            "-q" => cfg.qlp_precision = num(v)?,
            "-r" => match v.split_once(',') {
                Some((a, b)) => {
                    cfg.min_partition = num(a)?;
                    cfg.max_partition = num(b)?;
                }
                None => cfg.max_partition = num(v)?,
            },
            "-A" => {
                cfg.apodizations = v.split(';').map(|s| Apodization::parse(s).ok_or(format!("bad apodization {s}"))).collect::<Result<_, _>>()?
            }
            "-m" => (cfg.mid_side, cfg.loose_mid_side) = (true, false),
            "-M" => (cfg.mid_side, cfg.loose_mid_side) = (true, true),
            "--no-mid-side" => (cfg.mid_side, cfg.loose_mid_side) = (false, false),
            "-e" => cfg.exhaustive = true,
            "-p" => cfg.qlp_search = true,
            _ => unreachable!(),
        }
    }
    let input = input.ok_or("encode needs an input WAV")?;
    let output = output.unwrap_or_else(|| input.trim_end_matches(".wav").to_string() + ".flac");
    let wavdata = read(&input)?;
    let audio = wav::read(&wavdata).map_err(|e| e.to_string())?;
    if let Some(mask) = wav::channel_mask(&wavdata) {
        // flac keeps the speaker layout of WAVE_FORMAT_EXTENSIBLE input.
        cfg.comments.push(format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{mask:04X}"));
    }
    let t = Instant::now();
    let enc = match varblock {
        Some((top, min)) => varblock::encode(&audio, &cfg, top, min),
        None => encode::encode(&audio, &cfg),
    }
    .map_err(|e| e.to_string())?;
    let secs = t.elapsed().as_secs_f64();
    write(&output, &enc.file)?;
    let raw = audio.len() * audio.channels.len() * audio.bits_per_sample.div_ceil(8) as usize;
    eprintln!(
        "{input}: {} samples x {} ch, {} bit -> {} bytes ({:.2}% of PCM), {} frames, {:.1}x real time",
        audio.len(),
        audio.channels.len(),
        audio.bits_per_sample,
        enc.file.len(),
        100.0 * enc.file.len() as f64 / raw.max(1) as f64,
        enc.frame_offsets.len(),
        audio.len() as f64 / audio.sample_rate as f64 / secs.max(1e-9)
    );
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut opt = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => output = Some(take(args, &mut i, "-o")?.to_string()),
            "--resilient" => opt.resilient = true,
            a if a.starts_with('-') => return Err(format!("unknown option {a}")),
            a => input = Some(a.to_string()),
        }
        i += 1;
    }
    let input = input.ok_or("decode needs an input FLAC")?;
    let output = output.unwrap_or_else(|| input.trim_end_matches(".flac").to_string() + ".wav");
    let d = decode::decode(&read(&input)?, opt).map_err(|e| e.to_string())?;
    for (pos, e) in &d.errors {
        eprintln!("{input}: skipped damaged data at byte {pos}: {e}");
    }
    if d.md5_ok == Some(false) {
        eprintln!("{input}: MD5 mismatch (damaged frames were replaced by silence)");
    }
    write(&output, &wav::write(&d.audio))
}

fn cmd_test(args: &[String]) -> Result<(), String> {
    let mut bad = 0;
    for p in args {
        match decode::decode(&read(p)?, Options::default()) {
            Ok(d) => println!(
                "{p}: ok, {} frames, {} samples, MD5 {}",
                d.frames.len(),
                d.audio.len(),
                match d.md5_ok {
                    Some(true) => "matches",
                    _ => "not set",
                }
            ),
            Err(e) => {
                println!("{p}: ERROR {e}");
                bad += 1;
            }
        }
    }
    if bad > 0 {
        Err(format!("{bad} file(s) failed"))
    } else {
        Ok(())
    }
}

fn cmd_explain(args: &[String]) -> Result<(), String> {
    let mut input = None;
    let mut max_frames = 8usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => max_frames = num(take(args, &mut i, "--frames")?)?,
            a => input = Some(a.to_string()),
        }
        i += 1;
    }
    let input = input.ok_or("explain needs a FLAC file")?;
    let data = read(&input)?;
    let d = decode::decode(&data, Options::default()).map_err(|e| e.to_string())?;
    let si = &d.info;
    println!("STREAMINFO: {} Hz, {} ch, {} bit, {} samples, blocks {}..{}, frames {}..{} bytes, MD5 {}",
        si.sample_rate, si.channels, si.bits_per_sample, si.total_samples, si.min_blocksize, si.max_blocksize,
        si.min_framesize, si.max_framesize, md5::hex(&si.md5));
    for b in &d.blocks {
        let extra = if b.kind == 4 {
            tiny_flac::format::parse_vorbis_comment(&b.body).map(|(v, c)| format!(" vendor \"{v}\", {} comments", c.len())).unwrap_or_default()
        } else {
            String::new()
        };
        println!("{}: {} bytes{extra}", b.kind_name(), b.body.len());
    }
    let mut kinds = std::collections::BTreeMap::<String, (usize, u64)>::new();
    let mut modes = std::collections::BTreeMap::<&str, usize>::new();
    for (fi, f) in d.frames.iter().enumerate() {
        *modes.entry(f.header.mode.name()).or_default() += 1;
        if fi < max_frames {
            println!("frame {fi} @{}: {} samples, {} bytes, {}", f.offset, f.header.blocksize, f.bytes, f.header.mode.name());
        }
        for (c, s) in f.subframes.iter().enumerate() {
            let k = s.kind.label();
            let key = k.split(' ').next().unwrap().to_string()
                + &match &s.kind {
                    decode::SubKind::Fixed(o) => format!(" {o}"),
                    decode::SubKind::Lpc { order, .. } => format!(" {order}"),
                    _ => String::new(),
                };
            let e = kinds.entry(key).or_default();
            e.0 += 1;
            e.1 += s.bits;
            if fi < max_frames {
                let params: Vec<String> = s.params.iter().map(|p| p.map_or("esc".into(), |k| k.to_string())).collect();
                println!("  sub {c}: {k}{}, {} bits, partition order {}{}, rice [{}]",
                    if s.wasted > 0 { format!(", {} wasted bits", s.wasted) } else { String::new() },
                    s.bits, s.partition_order, if s.rice2 { " (5-bit params)" } else { "" }, params.join(" "));
            }
        }
    }
    let total_bits: u64 = kinds.values().map(|v| v.1).sum();
    println!("{} frames; stereo modes: {:?}", d.frames.len(), modes);
    println!("subframe models (count, share of subframe bits):");
    for (k, (c, b)) in &kinds {
        println!("  {k:<10} {c:>7}  {:>6.2}%", 100.0 * *b as f64 / total_bits.max(1) as f64);
    }
    Ok(())
}

fn cmd_diff(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("diff needs two files".into());
    }
    let a = read(&args[0])?;
    let b = read(&args[1])?;
    if a == b {
        println!("identical ({} bytes)", a.len());
        return Ok(());
    }
    let da = decode::decode(&a, Options::default()).map_err(|e| format!("{}: {e}", args[0]))?;
    let db = decode::decode(&b, Options::default()).map_err(|e| format!("{}: {e}", args[1]))?;
    println!("sizes {} vs {} bytes; audio {}", a.len(), b.len(), if da.audio == db.audio { "identical" } else { "DIFFERENT" });
    if a[..da.audio_offset] != b[..db.audio_offset] {
        println!("metadata differs");
    }
    let mut same = 0;
    let mut first = None;
    for (i, (fa, fb)) in da.frames.iter().zip(&db.frames).enumerate() {
        if a[fa.offset..fa.offset + fa.bytes] == b[fb.offset..fb.offset + fb.bytes] {
            same += 1;
        } else if first.is_none() {
            first = Some(i);
        }
    }
    println!("{same} of {} frames identical", da.frames.len().max(db.frames.len()));
    if let Some(i) = first {
        let (fa, fb) = (&da.frames[i], &db.frames[i]);
        println!("first difference in frame {i}: {} vs {}", fa.header.mode.name(), fb.header.mode.name());
        for (c, (sa, sb)) in fa.subframes.iter().zip(&fb.subframes).enumerate() {
            println!("  sub {c}: {} [{} bits, order {}, {:?}]  vs  {} [{} bits, order {}, {:?}]",
                sa.kind.label(), sa.bits, sa.partition_order, sa.params, sb.kind.label(), sb.bits, sb.partition_order, sb.params);
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(|s| s.as_str()) {
        Some("encode") => cmd_encode(&args[1..]),
        Some("decode") => cmd_decode(&args[1..]),
        Some("test") => cmd_test(&args[1..]),
        Some("explain") => cmd_explain(&args[1..]),
        Some("diff") => cmd_diff(&args[1..]),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
