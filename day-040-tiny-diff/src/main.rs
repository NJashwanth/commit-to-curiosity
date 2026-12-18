//! tdiff: the command line.

use std::process::ExitCode;
use tiny_diff::diff::{Algorithm, Options, diff};
use tiny_diff::lines::Whitespace;
use tiny_diff::merge::{self, Level, MergeOptions, Style};
use tiny_diff::patch::{self, ApplyOptions};
use tiny_diff::unified;

const USAGE: &str = "usage:
  tdiff [diff] [options] <old> <new>     unified diff (exit 1 when files differ)
      --algorithm=myers|minimal|patience|histogram|exact, --minimal, --patience, --histogram
                                exact is a truly minimal diff (git's --minimal is not always)
      -U<n> / --unified=<n>     context lines (3)
      -w  -b  --ignore-space-at-eol
      --no-indent-heuristic     plain sliding, as git before 2.14
      --hunks                   print only the hunks, from the first @@
      --stat                    one line of counts
      --color                   red and green
  tdiff apply [-R] [--fuzz=<n>] <file> <patch>
      apply a unified diff, print the result; offsets and fuzz go to stderr
  tdiff merge [--diff3] [--level=minimal|eager|zealous|alnum] [--algorithm=..]
              [-L ours -L base -L theirs] <ours> <base> <theirs>
      three-way merge like git merge-file -p; exit status is the conflict count
  tdiff bench [-w|-b] [--runs=<n>] <old> <new>
      every algorithm in turn: lines changed, hunks and best time of n runs (5)";

fn read(path: &str) -> Result<Vec<u8>, String> {
    if path == "-" {
        let mut v = Vec::new();
        std::io::Read::read_to_end(&mut std::io::stdin(), &mut v).map_err(|e| e.to_string())?;
        return Ok(v);
    }
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

struct DiffArgs {
    opts: Options,
    hunks_only: bool,
    stat: bool,
    color: bool,
    files: Vec<String>,
}

fn parse_diff_args(args: &[String]) -> Result<DiffArgs, String> {
    let mut d = DiffArgs { opts: Options::default(), hunks_only: false, stat: false, color: false, files: Vec::new() };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--minimal" => d.opts.algorithm = Algorithm::Minimal,
            "--patience" => d.opts.algorithm = Algorithm::Patience,
            "--histogram" => d.opts.algorithm = Algorithm::Histogram,
            "-w" | "--ignore-all-space" => d.opts.whitespace = Whitespace::IgnoreAll,
            "-b" | "--ignore-space-change" => d.opts.whitespace = Whitespace::IgnoreChange,
            "--ignore-space-at-eol" => d.opts.whitespace = Whitespace::IgnoreAtEol,
            "--no-indent-heuristic" => d.opts.indent_heuristic = false,
            "--indent-heuristic" => d.opts.indent_heuristic = true,
            "--hunks" => d.hunks_only = true,
            "--stat" => d.stat = true,
            "--color" => d.color = true,
            "-U" => {
                i += 1;
                d.opts.context = args.get(i).and_then(|s| s.parse().ok()).ok_or("-U needs a number")?;
            }
            _ if a.starts_with("--algorithm=") || a.starts_with("--diff-algorithm=") => {
                let v = a.split_once('=').unwrap().1;
                d.opts.algorithm = Algorithm::parse(v).ok_or(format!("unknown algorithm {v}"))?;
            }
            _ if a.starts_with("--unified=") => {
                d.opts.context = a[10..].parse().map_err(|_| "bad --unified")?;
            }
            _ if a.starts_with("-U") => {
                d.opts.context = a[2..].parse().map_err(|_| "bad -U")?;
            }
            _ if a.starts_with('-') && a != "-" => return Err(format!("unknown option {a}")),
            _ => d.files.push(a.to_string()),
        }
        i += 1;
    }
    if d.files.len() != 2 {
        return Err("need two files".into());
    }
    Ok(d)
}

fn colorize(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for line in text.split_inclusive(|&c| c == b'\n') {
        let code: &[u8] = match line.first() {
            Some(b'+') => b"\x1b[32m",
            Some(b'-') => b"\x1b[31m",
            Some(b'@') => b"\x1b[36m",
            _ => b"",
        };
        if code.is_empty() {
            out.extend_from_slice(line);
        } else {
            out.extend_from_slice(code);
            out.extend_from_slice(line.strip_suffix(b"\n").unwrap_or(line));
            out.extend_from_slice(b"\x1b[m\n");
        }
    }
    out
}

fn cmd_diff(args: &[String]) -> Result<u8, String> {
    let d = parse_diff_args(args)?;
    let a = read(&d.files[0])?;
    let b = read(&d.files[1])?;
    let df = diff(&a, &b, &d.opts);
    let out = if d.stat {
        format!("{} hunks, {} deletions(-), {} insertions(+)\n", unified::hunks(&df.changes, d.opts.context).len(), df.deleted(), df.inserted()).into_bytes()
    } else if d.hunks_only {
        unified::format(&df, d.opts.context, true)
    } else {
        unified::patch(&df, &d.files[0], &d.files[1], d.opts.context)
    };
    let out = if d.color { colorize(&out) } else { out };
    std::io::Write::write_all(&mut std::io::stdout(), &out).map_err(|e| e.to_string())?;
    Ok(if df.changes.is_empty() { 0 } else { 1 })
}

fn cmd_apply(args: &[String]) -> Result<u8, String> {
    let mut opts = ApplyOptions::default();
    let mut files = Vec::new();
    for a in args {
        match a.as_str() {
            "-R" | "--reverse" => opts.reverse = true,
            _ if a.starts_with("--fuzz=") => opts.fuzz = a[7..].parse().map_err(|_| "bad --fuzz")?,
            _ if a.starts_with("-F") => opts.fuzz = a[2..].parse().map_err(|_| "bad -F")?,
            _ if a.starts_with('-') && a != "-" => return Err(format!("unknown option {a}")),
            _ => files.push(a.clone()),
        }
    }
    if files.len() != 2 {
        return Err("apply needs <file> <patch>".into());
    }
    let text = read(&files[0])?;
    let hunks = patch::parse(&read(&files[1])?)?;
    let (out, placements) = patch::apply(&text, &hunks, opts)?;
    for (n, p) in placements.iter().enumerate() {
        if p.offset != 0 || p.fuzz != 0 {
            eprintln!("Hunk #{} succeeded at {} (offset {} lines, fuzz {}).", n + 1, p.line, p.offset, p.fuzz);
        }
    }
    std::io::Write::write_all(&mut std::io::stdout(), &out).map_err(|e| e.to_string())?;
    Ok(0)
}

fn cmd_merge(args: &[String]) -> Result<u8, String> {
    let mut opts = MergeOptions::default();
    let mut files = Vec::new();
    let mut labels = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--diff3" => opts.style = Style::Diff3,
            "-L" => {
                i += 1;
                labels.push(args.get(i).ok_or("-L needs a label")?.clone());
            }
            _ if a.starts_with("--level=") => {
                opts.level = match &a[8..] {
                    "minimal" => Level::Minimal,
                    "eager" => Level::Eager,
                    "zealous" => Level::Zealous,
                    "alnum" => Level::ZealousAlnum,
                    v => return Err(format!("unknown level {v}")),
                }
            }
            _ if a.starts_with("--algorithm=") => {
                opts.algorithm = Algorithm::parse(&a[12..]).ok_or("unknown algorithm")?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option {a}")),
            _ => files.push(a.to_string()),
        }
        i += 1;
    }
    if files.len() != 3 {
        return Err("merge needs <ours> <base> <theirs>".into());
    }
    opts.labels = [files[0].clone(), files[1].clone(), files[2].clone()];
    for (k, l) in labels.into_iter().enumerate().take(3) {
        opts.labels[k] = l;
    }
    let (out, n) = merge::merge(&read(&files[0])?, &read(&files[1])?, &read(&files[2])?, &opts);
    std::io::Write::write_all(&mut std::io::stdout(), &out).map_err(|e| e.to_string())?;
    Ok(n.min(127) as u8)
}

fn cmd_bench(args: &[String]) -> Result<u8, String> {
    let mut runs = 5usize;
    let mut rest = Vec::new();
    for a in args {
        if let Some(v) = a.strip_prefix("--runs=") {
            runs = v.parse().map_err(|_| "bad --runs")?;
        } else {
            rest.push(a.clone());
        }
    }
    let d = parse_diff_args(&rest)?;
    let a = read(&d.files[0])?;
    let b = read(&d.files[1])?;
    let lines = a.split(|&c| c == b'\n').count() + b.split(|&c| c == b'\n').count() - 2;
    println!("{} + {} bytes, {} lines", a.len(), b.len(), lines);
    println!("{:<10} {:>9} {:>9} {:>7} {:>10}", "algorithm", "deleted", "inserted", "hunks", "best ms");
    for &alg in Algorithm::ALL.iter() {
        let opts = Options { algorithm: alg, ..d.opts.clone() };
        let mut best = f64::INFINITY;
        let mut result = None;
        for _ in 0..runs.max(1) {
            let t = std::time::Instant::now();
            let df = diff(&a, &b, &opts);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            result = Some((df.deleted(), df.inserted(), unified::hunks(&df.changes, opts.context).len()));
        }
        let (del, ins, hunks) = result.unwrap();
        println!("{:<10} {:>9} {:>9} {:>7} {:>10.2}", alg.name(), del, ins, hunks, best);
    }
    Ok(0)
}

fn run(args: &[String]) -> Result<u8, String> {
    match args.first().map(|s| s.as_str()) {
        None | Some("-h") | Some("--help") | Some("help") => {
            println!("{USAGE}");
            Ok(0)
        }
        Some("diff") => cmd_diff(&args[1..]),
        Some("apply") => cmd_apply(&args[1..]),
        Some("merge") => cmd_merge(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        _ => cmd_diff(args),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("tdiff: {e}");
            ExitCode::from(2)
        }
    }
}
