//! `tgrep`: a small grep built on tiny-regex.

use crate::{Engine, RegexBuilder};
use std::io::{BufRead, BufReader, Read, Write};

pub const USAGE: &str = "\
usage: tgrep [OPTIONS] PATTERN [FILE...]

Search each line of FILE (or standard input) for PATTERN.

options:
  -i              ignore case
  -n              show line numbers
  -c              only print a count of matching lines
  -o              print each match on its own line
  -v              print lines that do not match
  --engine NAME   auto (default), dfa, pikevm or backtrack
  --color         highlight matches (default when writing to a terminal)
  --no-color      never highlight
  --explain       show the parse tree and compiled programs, then exit
  -h, --help      show this help

exit status: 0 if a line was selected, 1 if none, 2 on error";

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub ignore_case: bool,
    pub line_numbers: bool,
    pub count: bool,
    pub only_matching: bool,
    pub invert: bool,
    pub engine: Option<String>,
    pub color: Option<bool>,
    pub explain: bool,
    pub help: bool,
    pub pattern: Option<String>,
    pub files: Vec<String>,
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut it = args.iter();
    let mut positional = Vec::new();
    let mut only_positional = false;
    while let Some(a) = it.next() {
        if only_positional || !a.starts_with('-') || a == "-" {
            positional.push(a.clone());
            continue;
        }
        match a.as_str() {
            "--" => only_positional = true,
            "--engine" => o.engine = Some(it.next().ok_or("--engine needs a value")?.clone()),
            "--color" => o.color = Some(true),
            "--no-color" => o.color = Some(false),
            "--explain" => o.explain = true,
            "-h" | "--help" => o.help = true,
            s if s.starts_with("--engine=") => o.engine = Some(s["--engine=".len()..].to_string()),
            s if !s.starts_with("--") => {
                for f in s[1..].chars() {
                    match f {
                        'i' => o.ignore_case = true,
                        'n' => o.line_numbers = true,
                        'c' => o.count = true,
                        'o' => o.only_matching = true,
                        'v' => o.invert = true,
                        'h' => o.help = true,
                        _ => return Err(format!("unknown flag -{f}")),
                    }
                }
            }
            s => return Err(format!("unknown option {s}")),
        }
    }
    let mut positional = positional.into_iter();
    o.pattern = positional.next();
    o.files = positional.collect();
    Ok(o)
}

const RED: &str = "\x1b[1;31m";
const RESET: &str = "\x1b[0m";

/// Run tgrep. `open` turns a file name into a reader so tests need no disk.
pub fn run(
    args: &[String],
    stdin: &mut dyn Read,
    open: &dyn Fn(&str) -> std::io::Result<Box<dyn Read>>,
    out: &mut dyn Write,
    err: &mut dyn Write,
    is_tty: bool,
) -> i32 {
    match run_inner(args, stdin, open, out, err, is_tty) {
        Ok(code) => code,
        // like grep, stop quietly when the reader (say, `head`) goes away
        Err(Failure::BrokenPipe) => 0,
        Err(Failure::Msg(msg)) => {
            let _ = writeln!(err, "tgrep: {msg}");
            2
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Failure {
    Msg(String),
    BrokenPipe,
}

impl From<String> for Failure {
    fn from(s: String) -> Failure {
        Failure::Msg(s)
    }
}

fn io(e: std::io::Error) -> Failure {
    if e.kind() == std::io::ErrorKind::BrokenPipe {
        Failure::BrokenPipe
    } else {
        Failure::Msg(e.to_string())
    }
}

fn run_inner(
    args: &[String],
    stdin: &mut dyn Read,
    open: &dyn Fn(&str) -> std::io::Result<Box<dyn Read>>,
    out: &mut dyn Write,
    err: &mut dyn Write,
    is_tty: bool,
) -> Result<i32, Failure> {
    let o = parse_args(args)?;
    if o.help {
        writeln!(out, "{USAGE}").map_err(io)?;
        return Ok(0);
    }
    let pattern = o.pattern.as_deref().ok_or_else(|| format!("missing PATTERN\n{USAGE}"))?;
    let engine = match o.engine.as_deref() {
        None => Engine::Auto,
        Some(name) => Engine::parse(name).ok_or_else(|| format!("unknown engine {name:?}"))?,
    };
    let re = RegexBuilder::new(pattern)
        .case_insensitive(o.ignore_case)
        .engine(engine)
        .build()
        .map_err(|e| e.to_string())?;
    let w = |r: std::io::Result<()>| r.map_err(io);

    if o.explain {
        w(writeln!(out, "pattern: {pattern}"))?;
        w(writeln!(out, "\nparse tree:"))?;
        for line in re.ast().root.pretty().lines() {
            w(writeln!(out, "  {line}"))?;
        }
        let prog = re.program();
        w(writeln!(out, "\nprogram ({} instructions, > anchored start, * unanchored start):", prog.insts.len()))?;
        w(write!(out, "{prog}"))?;
        w(writeln!(out, "\nreverse program (finds where a match starts):"))?;
        w(write!(out, "{}", re.reverse_program()))?;
        let prefix = if prog.prefix.is_empty() { "(none)".to_string() } else { format!("{:?}", prog.prefix) };
        w(writeln!(out, "\nliteral prefix: {prefix}"))?;
        w(writeln!(out, "capture groups: {}", re.captures_len() - 1))?;
        let dfa = if re.dfa_supported() {
            "yes".to_string()
        } else {
            "no (needs \\b, \\B or (?m) anchors)".to_string()
        };
        w(writeln!(out, "lazy DFA: {dfa}"))?;
        w(writeln!(out, "engine: {}", re.effective_engine().name()))?;
        return Ok(0);
    }

    let color = o.color.unwrap_or(is_tty);
    let multi = o.files.len() > 1;
    let sources: Vec<String> = if o.files.is_empty() { vec!["-".to_string()] } else { o.files.clone() };
    let mut selected_any = false;
    let mut had_error = false;
    for name in &sources {
        let reader: Box<dyn Read + '_> = if name == "-" {
            Box::new(&mut *stdin)
        } else {
            match open(name) {
                Ok(r) => r,
                Err(e) => {
                    let _ = writeln!(err, "tgrep: {name}: {e}");
                    had_error = true;
                    continue;
                }
            }
        };
        let label = if name == "-" { "(standard input)" } else { name.as_str() };
        let mut count = 0usize;
        let mut buf = Vec::new();
        let mut reader = BufReader::new(reader);
        let mut lineno = 0usize;
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf).map_err(io)?;
            if n == 0 {
                break;
            }
            lineno += 1;
            if buf.last() == Some(&b'\n') {
                buf.pop();
                if buf.last() == Some(&b'\r') {
                    buf.pop();
                }
            }
            let line = String::from_utf8_lossy(&buf);
            let hit = re.is_match(&line);
            if hit == o.invert {
                continue;
            }
            count += 1;
            selected_any = true;
            if o.count {
                continue;
            }
            let mut head = String::new();
            if multi {
                head.push_str(label);
                head.push(':');
            }
            if o.line_numbers {
                head.push_str(&format!("{lineno}:"));
            }
            if o.only_matching {
                if !o.invert {
                    for m in re.find_iter(&line).filter(|m| !m.is_empty()) {
                        let text = m.as_str();
                        if color {
                            w(writeln!(out, "{head}{RED}{text}{RESET}"))?;
                        } else {
                            w(writeln!(out, "{head}{text}"))?;
                        }
                    }
                }
                continue;
            }
            if color && !o.invert {
                let mut shown = String::new();
                let mut last = 0;
                for m in re.find_iter(&line).filter(|m| !m.is_empty()) {
                    shown.push_str(&line[last..m.start()]);
                    shown.push_str(RED);
                    shown.push_str(m.as_str());
                    shown.push_str(RESET);
                    last = m.end();
                }
                shown.push_str(&line[last..]);
                w(writeln!(out, "{head}{shown}"))?;
            } else {
                w(writeln!(out, "{head}{line}"))?;
            }
        }
        if o.count {
            if multi {
                w(writeln!(out, "{label}:{count}"))?;
            } else {
                w(writeln!(out, "{count}"))?;
            }
        }
    }
    Ok(if had_error {
        2
    } else if selected_any {
        0
    } else {
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const POEM: &str = "the singing bird\nwas ringing out\nquiet now\r\nthing\n";

    fn tgrep(args: &[&str], stdin: &str, tty: bool) -> (i32, String, String) {
        let files: HashMap<&str, &str> = [("poem.txt", POEM), ("other.txt", "nothing here\nsing\n")].into();
        let open = move |name: &str| -> std::io::Result<Box<dyn Read>> {
            match files.get(name) {
                Some(s) => Ok(Box::new(std::io::Cursor::new(s.as_bytes().to_vec()))),
                None => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "No such file or directory")),
            }
        };
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut input = std::io::Cursor::new(stdin.as_bytes().to_vec());
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run(&args, &mut input, &open, &mut out, &mut err, tty);
        (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
    }

    #[test]
    fn prints_matching_lines() {
        let (code, out, _) = tgrep(&["[a-z]+ing\\b", "poem.txt"], "", false);
        assert_eq!(code, 0);
        assert_eq!(out, "the singing bird\nwas ringing out\nthing\n");
    }

    #[test]
    fn reads_stdin_and_reports_no_match() {
        let (code, out, _) = tgrep(&["zzz"], "a\nb\n", false);
        assert_eq!((code, out.as_str()), (1, ""));
        let (code, out, _) = tgrep(&["b", "-"], "a\nb", false);
        assert_eq!((code, out.as_str()), (0, "b\n"));
    }

    #[test]
    fn flags_combine() {
        let (_, out, _) = tgrep(&["-nv", "ing", "poem.txt"], "", false);
        assert_eq!(out, "3:quiet now\n");
        let (_, out, _) = tgrep(&["-c", "ing", "poem.txt"], "", false);
        assert_eq!(out, "3\n");
        let (_, out, _) = tgrep(&["-o", "[a-z]*ing", "poem.txt"], "", false);
        assert_eq!(out, "singing\nringing\nthing\n");
        let (_, out, _) = tgrep(&["-i", "QUIET", "poem.txt"], "", false);
        assert_eq!(out, "quiet now\n");
        let (_, out, _) = tgrep(&["-ov", "ing", "poem.txt"], "", false);
        assert_eq!(out, "");
        let (_, out, _) = tgrep(&["--engine", "backtrack", "-n", "^q", "poem.txt"], "", false);
        assert_eq!(out, "3:quiet now\n");
        let (_, out, _) = tgrep(&["--engine=pikevm", "--", "-x"], "a-x\n", false);
        assert_eq!(out, "a-x\n");
    }

    #[test]
    fn several_files_get_labels() {
        let (code, out, _) = tgrep(&["sing", "poem.txt", "other.txt"], "", false);
        assert_eq!(code, 0);
        assert_eq!(out, "poem.txt:the singing bird\nother.txt:sing\n");
        let (_, out, _) = tgrep(&["-c", "ing", "poem.txt", "other.txt"], "", false);
        assert_eq!(out, "poem.txt:3\nother.txt:2\n");
    }

    #[test]
    fn color_highlights_matches() {
        let (_, out, _) = tgrep(&["ing", "poem.txt"], "", true);
        assert!(out.starts_with("the s\x1b[1;31ming\x1b[0m\x1b[1;31m"), "{out:?}");
        let (_, out, _) = tgrep(&["--no-color", "ing", "poem.txt"], "", true);
        assert!(!out.contains('\x1b'));
        let (_, out, _) = tgrep(&["--color", "-o", "ri", "poem.txt"], "", false);
        assert_eq!(out, "\x1b[1;31mri\x1b[0m\n");
    }

    #[test]
    fn explain_shows_the_pipeline() {
        let (code, out, _) = tgrep(&["--explain", "(?P<w>ab)+c"], "", false);
        assert_eq!(code, 0);
        for want in ["parse tree:", "group 1 <w>", "program (", "> ", "reverse program", "literal prefix: \"ab\"", "capture groups: 1", "lazy DFA: yes", "engine: dfa"] {
            assert!(out.contains(want), "missing {want:?} in\n{out}");
        }
        let (_, out, _) = tgrep(&["--explain", "\\bx"], "", false);
        assert!(out.contains("lazy DFA: no") && out.contains("engine: pikevm") && out.contains("literal prefix: \"x\""));
        let (_, out, _) = tgrep(&["--explain", "a|b"], "", false);
        assert!(out.contains("literal prefix: (none)"));
    }

    #[test]
    fn errors_exit_with_two() {
        let (code, _, err) = tgrep(&["a("], "", false);
        assert_eq!(code, 2);
        assert!(err.contains("unclosed group"));
        let (code, _, err) = tgrep(&[], "", false);
        assert_eq!(code, 2);
        assert!(err.contains("missing PATTERN"));
        let (code, _, err) = tgrep(&["--engine", "nfa", "a"], "", false);
        assert_eq!(code, 2);
        assert!(err.contains("unknown engine"));
        let (code, _, err) = tgrep(&["-q", "a"], "", false);
        assert_eq!((code, err.as_str()), (2, "tgrep: unknown flag -q\n"));
        let (_, _, err) = tgrep(&["--wat", "a"], "", false);
        assert!(err.contains("unknown option --wat"));
        let (_, _, err) = tgrep(&["--engine"], "", false);
        assert!(err.contains("needs a value"));
        let (code, out, err) = tgrep(&["sing", "missing.txt", "other.txt"], "", false);
        assert_eq!(code, 2);
        assert!(err.contains("missing.txt"));
        assert_eq!(out, "other.txt:sing\n");
    }

    #[test]
    fn help() {
        let (code, out, _) = tgrep(&["--help"], "", false);
        assert_eq!(code, 0);
        assert!(out.starts_with("usage: tgrep"));
        let (_, out, _) = tgrep(&["-h"], "", false);
        assert!(out.contains("--explain"));
    }

    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "closed"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_closed_pipe_ends_quietly() {
        let open = |_: &str| -> std::io::Result<Box<dyn Read>> { Ok(Box::new(std::io::empty())) };
        let mut err = Vec::new();
        let args = ["a".to_string()];
        let code = run(&args, &mut std::io::Cursor::new(b"a\n".to_vec()), &open, &mut ClosedPipe, &mut err, false);
        assert_eq!(code, 0);
        assert!(err.is_empty());
        assert_eq!(io(std::io::Error::other("disk")), Failure::Msg("disk".into()));
    }

    #[test]
    fn lossy_utf8_lines() {
        let open = |_: &str| -> std::io::Result<Box<dyn Read>> { Ok(Box::new(std::io::Cursor::new(b"ok\xffok\n".to_vec()))) };
        let mut out = Vec::new();
        let code = run(&["ok.ok".to_string(), "f".to_string()], &mut std::io::empty(), &open, &mut out, &mut Vec::new(), false);
        assert_eq!(code, 0);
        assert_eq!(String::from_utf8(out).unwrap(), "ok\u{FFFD}ok\n");
    }
}
