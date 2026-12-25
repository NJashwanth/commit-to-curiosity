//! tzstd: compress, decompress, test, explain and benchmark Zstandard frames.

use std::io::{Read, Write};
use std::process::exit;
use std::time::Instant;
use tiny_zstd::decode::{self, FrameInfo};
use tiny_zstd::{compress_with, Dictionary, Options};

const USAGE: &str = "usage:
  tzstd compress   [-1..-22 | --fast=N] [-o OUT] [-D DICT] [--no-check] [--no-dict-id] [--window LOG] [-v] IN
  tzstd decompress [-o OUT] [-D DICT] IN
  tzstd test       [-D DICT] IN...
  tzstd explain    [-D DICT] [--blocks N] IN
  tzstd bench      [-L FIRST-LAST] IN
IN or OUT may be - for stdin or stdout.";

fn die(msg: &str) -> ! {
    eprintln!("tzstd: {msg}");
    exit(1)
}

fn read_input(p: &str) -> Vec<u8> {
    let mut v = Vec::new();
    if p == "-" {
        std::io::stdin()
            .read_to_end(&mut v)
            .unwrap_or_else(|e| die(&e.to_string()));
    } else {
        v = std::fs::read(p).unwrap_or_else(|e| die(&format!("{p}: {e}")));
    }
    v
}

fn write_output(p: Option<&str>, data: &[u8]) {
    match p {
        None | Some("-") => std::io::stdout()
            .write_all(data)
            .unwrap_or_else(|e| die(&e.to_string())),
        Some(p) => std::fs::write(p, data).unwrap_or_else(|e| die(&format!("{p}: {e}"))),
    }
}

struct Args {
    level: i32,
    out: Option<String>,
    dict: Option<Dictionary>,
    check: bool,
    dict_id: bool,
    window: Option<u32>,
    verbose: bool,
    blocks: usize,
    range: (i32, i32),
    files: Vec<String>,
}

fn parse(argv: &[String]) -> Args {
    let mut a = Args {
        level: 3,
        out: None,
        dict: None,
        check: true,
        dict_id: true,
        window: None,
        verbose: false,
        blocks: 8,
        range: (1, 19),
        files: Vec::new(),
    };
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        argv.get(*i)
            .cloned()
            .unwrap_or_else(|| die("missing value after an option"))
    };
    while i < argv.len() {
        let s = argv[i].as_str();
        match s {
            "-o" => a.out = Some(next(&mut i)),
            "-D" => {
                let p = next(&mut i);
                a.dict = Some(
                    Dictionary::parse(&read_input(&p))
                        .unwrap_or_else(|e| die(&format!("{p}: {e}"))),
                );
            }
            "--no-check" => a.check = false,
            "--no-dict-id" => a.dict_id = false,
            "--window" => {
                a.window = Some(
                    next(&mut i)
                        .parse()
                        .unwrap_or_else(|_| die("bad window log")),
                )
            }
            "--blocks" => {
                a.blocks = next(&mut i)
                    .parse()
                    .unwrap_or_else(|_| die("bad block count"))
            }
            "-v" => a.verbose = true,
            "-L" => {
                let v = next(&mut i);
                let (x, y) = v.split_once('-').unwrap_or((&v, &v));
                a.range = (x.parse().unwrap_or(1), y.parse().unwrap_or(19));
            }
            _ if s.starts_with("--fast=") => {
                a.level = -s[7..].parse::<i32>().unwrap_or_else(|_| die("bad level"))
            }
            _ if s.starts_with('-')
                && s.len() > 1
                && s[1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                a.level = s[1..].parse().unwrap()
            }
            _ => a.files.push(s.to_string()),
        }
        i += 1;
    }
    a
}

fn one_file(a: &Args) -> &str {
    if a.files.len() != 1 {
        die("expected one input file");
    }
    &a.files[0]
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        println!("{USAGE}");
        exit(2)
    };
    let a = parse(&argv[1..]);
    match cmd.as_str() {
        "compress" | "c" => {
            let data = read_input(one_file(&a));
            let opts = Options {
                level: a.level,
                checksum: a.check,
                window_log: a.window,
                dict_id: a.dict_id,
            };
            let t = Instant::now();
            let (out, st) = compress_with(&data, &opts, a.dict.as_ref());
            let secs = t.elapsed().as_secs_f64();
            if a.verbose {
                eprintln!(
                    "{} -> {} bytes ({:.3}x) in {:.3} s, {:.1} MB/s; blocks raw {} rle {} compressed {}; {} sequences, {} literals",
                    data.len(),
                    out.len(),
                    data.len() as f64 / out.len() as f64,
                    secs,
                    data.len() as f64 / secs / 1e6,
                    st.blocks[0],
                    st.blocks[1],
                    st.blocks[2],
                    st.sequences,
                    st.literals
                );
                eprintln!(
                    "literals: raw {} rle {} huffman {} treeless {}",
                    st.lit_modes[0], st.lit_modes[1], st.lit_modes[2], st.lit_modes[3]
                );
                for (k, name) in ["LL", "OF", "ML"].iter().enumerate() {
                    let m = st.seq_modes[k];
                    eprintln!(
                        "{name}: predefined {} rle {} fse {} repeat {}",
                        m[0], m[1], m[2], m[3]
                    );
                }
            }
            write_output(a.out.as_deref(), &out);
        }
        "decompress" | "d" => {
            let src = read_input(one_file(&a));
            let out =
                decode::decompress(&src, a.dict.as_ref()).unwrap_or_else(|e| die(&e.to_string()));
            write_output(a.out.as_deref(), &out);
        }
        "test" | "t" => {
            let mut bad = 0;
            for f in &a.files {
                match decode::decompress(&read_input(f), a.dict.as_ref()) {
                    Ok(o) => println!("{f}: OK ({} bytes)", o.len()),
                    Err(e) => {
                        println!("{f}: {e}");
                        bad += 1;
                    }
                }
            }
            exit(i32::from(bad > 0));
        }
        "explain" | "x" => {
            let src = read_input(one_file(&a));
            let (out, info) =
                decode::explain(&src, a.dict.as_ref()).unwrap_or_else(|e| die(&e.to_string()));
            explain(&info, out.len(), src.len(), a.blocks);
        }
        "bench" | "b" => {
            let data = read_input(one_file(&a));
            println!("level      size   ratio  compress MB/s  decompress MB/s");
            for level in a.range.0..=a.range.1 {
                let opts = Options {
                    level,
                    ..Default::default()
                };
                let t = Instant::now();
                let (c, _) = compress_with(&data, &opts, a.dict.as_ref());
                let ct = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let back = decode::decompress(&c, a.dict.as_ref()).unwrap();
                let dt = t.elapsed().as_secs_f64();
                assert!(back == data, "round trip failed at level {level}");
                let mb = data.len() as f64 / 1e6;
                println!(
                    "{level:>5} {:>9} {:>7.3} {:>14.1} {:>16.1}",
                    c.len(),
                    data.len() as f64 / c.len() as f64,
                    mb / ct,
                    mb / dt
                );
            }
        }
        _ => {
            println!("{USAGE}");
            exit(2)
        }
    }
}

fn explain(info: &[FrameInfo], content: usize, total: usize, max_blocks: usize) {
    println!(
        "{} bytes in, {} bytes out, {} frame(s)",
        total,
        content,
        info.len()
    );
    for (k, f) in info.iter().enumerate() {
        if f.skippable {
            println!("frame {k} @{}: skippable, {} bytes", f.offset, f.size);
            continue;
        }
        let h = &f.header;
        println!(
            "frame {k} @{}: {} bytes, window {}, content size {}, dict id {}, checksum {}, {} blocks",
            f.offset,
            f.size,
            h.window_size,
            h.content_size.map_or("unknown".into(), |c| c.to_string()),
            h.dict_id,
            if h.checksum { "yes" } else { "no" },
            f.blocks.len()
        );
        let mut kinds = [0usize; 3];
        let (mut seqs, mut reps, mut lit, mut matched) = (0, 0, 0, 0);
        for (i, b) in f.blocks.iter().enumerate() {
            match b.kind {
                "raw" => kinds[0] += 1,
                "rle" => kinds[1] += 1,
                _ => kinds[2] += 1,
            }
            seqs += b.sequences;
            reps += b.repeat_offsets_used;
            lit += b.literals;
            matched += b.matched;
            if i < max_blocks {
                if b.kind == "compressed" {
                    println!(
                        "  block {i}: compressed {} -> {}, literals {} {} -> {} bytes{}, {} sequences{}",
                        b.compressed_size,
                        b.regenerated,
                        b.literals_mode,
                        b.literals,
                        b.literal_bytes,
                        if b.streams > 0 { format!(" ({} stream(s), {}-bit codes)", b.streams, b.huffman_bits) } else { String::new() },
                        b.sequences,
                        if b.sequences > 0 {
                            format!(
                                " (LL {}/{} OF {}/{} ML {}/{}, {} repeat offsets)",
                                b.modes[0], b.logs[0], b.modes[1], b.logs[1], b.modes[2], b.logs[2], b.repeat_offsets_used
                            )
                        } else {
                            String::new()
                        }
                    );
                } else {
                    println!("  block {i}: {} {} bytes", b.kind, b.regenerated);
                }
            } else if i == max_blocks {
                println!("  ...");
            }
        }
        println!(
            "  totals: {} raw, {} rle, {} compressed blocks; {} sequences ({} on repeat offsets); {} literal bytes, {} matched bytes",
            kinds[0], kinds[1], kinds[2], seqs, reps, lit, matched
        );
    }
}
