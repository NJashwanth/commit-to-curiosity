//! Reading unified diffs and applying them, like `patch`.
//!
//! Each hunk is looked for first where its header says, then at growing
//! offsets above and below (never before the previous hunk's end). If the
//! file has drifted too far, `fuzz` lets it drop up to that many context
//! lines from the hunk's top and bottom and try again.

use crate::lines::split_lines;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    /// (tag, line) with tag ' ', '-' or '+'; lines keep their newline unless
    /// a "\ No newline at end of file" marker followed them.
    pub lines: Vec<(u8, Vec<u8>)>,
}

impl Hunk {
    fn old_lines(&self) -> Vec<&[u8]> {
        self.lines.iter().filter(|(t, _)| *t != b'+').map(|(_, l)| l.as_slice()).collect()
    }
    fn new_lines(&self) -> Vec<&[u8]> {
        self.lines.iter().filter(|(t, _)| *t != b'-').map(|(_, l)| l.as_slice()).collect()
    }
    /// Swap old and new, for applying in reverse.
    pub fn reversed(&self) -> Hunk {
        Hunk {
            old_start: self.new_start,
            old_count: self.new_count,
            new_start: self.old_start,
            new_count: self.old_count,
            lines: self
                .lines
                .iter()
                .map(|(t, l)| {
                    let t = match t {
                        b'+' => b'-',
                        b'-' => b'+',
                        x => *x,
                    };
                    (t, l.clone())
                })
                .collect(),
        }
    }
}

fn parse_range(s: &str) -> Option<(usize, usize)> {
    match s.split_once(',') {
        Some((a, b)) => Some((a.parse().ok()?, b.parse().ok()?)),
        None => Some((s.parse().ok()?, 1)),
    }
}

/// Parse every hunk of a patch. File headers and git's extended headers
/// are skipped; only one file per patch is supported.
pub fn parse(patch: &[u8]) -> Result<Vec<Hunk>, String> {
    let lines = split_lines(patch);
    let mut hunks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if !line.starts_with(b"@@ -") {
            i += 1;
            continue;
        }
        let text = String::from_utf8_lossy(line);
        let mut parts = text.split(' ');
        parts.next();
        let old = parts.next().and_then(|p| p.strip_prefix('-')).and_then(parse_range);
        let new = parts.next().and_then(|p| p.strip_prefix('+')).and_then(parse_range);
        let (Some((os, oc)), Some((ns, nc))) = (old, new) else {
            return Err(format!("bad hunk header at line {}: {}", i + 1, text.trim_end()));
        };
        i += 1;
        let mut h = Hunk { old_start: os, old_count: oc, new_start: ns, new_count: nc, lines: Vec::new() };
        let (mut seen_old, mut seen_new) = (0, 0);
        while i < lines.len() && (seen_old < oc || seen_new < nc || lines[i].starts_with(b"\\")) {
            let l = lines[i];
            match l.first() {
                Some(b'\\') => {
                    if let Some(last) = h.lines.last_mut() {
                        if last.1.last() == Some(&b'\n') {
                            last.1.pop();
                        }
                    }
                }
                Some(&t @ (b' ' | b'-' | b'+')) => {
                    if t != b'+' {
                        seen_old += 1;
                    }
                    if t != b'-' {
                        seen_new += 1;
                    }
                    let mut body = l[1..].to_vec();
                    if body.last() != Some(&b'\n') {
                        body.push(b'\n');
                    }
                    h.lines.push((t, body));
                }
                // some tools drop the space on empty context lines
                Some(b'\n') => {
                    seen_old += 1;
                    seen_new += 1;
                    h.lines.push((b' ', b"\n".to_vec()));
                }
                _ => return Err(format!("unexpected line {} in hunk", i + 1)),
            }
            i += 1;
        }
        if seen_old != oc || seen_new != nc {
            return Err(format!("hunk at line {} is cut short", i));
        }
        hunks.push(h);
    }
    Ok(hunks)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ApplyOptions {
    pub reverse: bool,
    pub fuzz: usize,
}

/// Where each hunk landed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// 1-based line in the input where the hunk's old text starts.
    pub line: usize,
    pub offset: i64,
    pub fuzz: usize,
}

fn matches_at(file: &[&[u8]], pos: usize, want: &[&[u8]]) -> bool {
    pos + want.len() <= file.len() && file[pos..pos + want.len()].iter().zip(want).all(|(a, b)| a == b)
}

/// Apply hunks to `text`. Returns the new text and where each hunk went, or
/// the number of the first hunk that does not fit.
pub fn apply(text: &[u8], hunks: &[Hunk], opts: ApplyOptions) -> Result<(Vec<u8>, Vec<Placement>), String> {
    let file = split_lines(text);
    let mut out: Vec<u8> = Vec::with_capacity(text.len());
    let mut done = 0usize; // lines of `file` already copied
    let mut drift: i64 = 0;
    let mut placements = Vec::new();
    for (n, h0) in hunks.iter().enumerate() {
        let h = if opts.reverse { h0.reversed() } else { h0.clone() };
        // GNU patch's rules: with `prefix` leading and `suffix` trailing
        // context lines and context = max of the two, fuzz level f ignores
        // f + prefix - context leading lines and f + suffix - context
        // trailing ones. A negative count anchors the hunk to that end of
        // the file, so a hunk with less context above than below (one at the
        // top of the file) must stay at the top unless fuzz is allowed.
        let prefix = h.lines.iter().take_while(|(t, _)| *t == b' ').count() as i64;
        let suffix = h.lines.iter().rev().take_while(|(t, _)| *t == b' ').count() as i64;
        let context = prefix.max(suffix);
        let mut placed = None;
        'fuzz: for fuzz in 0..=opts.fuzz as i64 {
            let pf = fuzz + prefix - context;
            let sf = fuzz + suffix - context;
            let lead = pf.max(0) as usize;
            let trail = sf.max(0) as usize;
            if lead + trail > 0 && (lead as i64 > prefix || trail as i64 > suffix) {
                break;
            }
            let core = Hunk { lines: h.lines[lead..h.lines.len() - trail].to_vec(), ..h.clone() };
            let old = core.old_lines();
            let base = if h.old_count == 0 { h.old_start as i64 } else { h.old_start as i64 - 1 } + lead as i64;
            let want = (base + drift).max(done as i64) as usize;
            let max = file.len().max(want);
            for delta in 0..=max {
                for (sign, pos) in [(1i64, want.checked_add(delta)), (-1, want.checked_sub(delta))] {
                    let Some(pos) = pos else { continue };
                    if sign < 0 && delta == 0 {
                        continue;
                    }
                    if pos < done || pos > file.len() {
                        continue;
                    }
                    if (pf < 0 && pos != 0) || (sf < 0 && pos + old.len() != file.len()) {
                        continue;
                    }
                    if matches_at(&file, pos, &old) {
                        placed = Some((pos, core, fuzz as usize, base));
                        break 'fuzz;
                    }
                }
            }
        }
        let Some((pos, core, fuzz, base)) = placed else {
            return Err(format!("hunk #{} does not apply", n + 1));
        };
        for l in &file[done..pos] {
            out.extend_from_slice(l);
        }
        for l in core.new_lines() {
            out.extend_from_slice(l);
        }
        done = pos + core.old_lines().len();
        let offset = pos as i64 - base;
        drift = offset;
        placements.push(Placement { line: pos + 1, offset, fuzz });
    }
    for l in &file[done..] {
        out.extend_from_slice(l);
    }
    Ok((out, placements))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::{Algorithm, Options, diff};
    use crate::unified;

    fn make_patch(a: &[u8], b: &[u8], ctx: usize) -> Vec<u8> {
        unified::patch(&diff(a, b, &Options::default()), "a", "b", ctx)
    }

    #[test]
    fn parse_and_apply_simple() {
        let a = b"one\ntwo\nthree\n";
        let b = b"one\n2\nthree\nfour";
        let p = make_patch(a, b, 3);
        let hunks = parse(&p).unwrap();
        assert_eq!(hunks.len(), 1);
        let (got, pl) = apply(a, &hunks, ApplyOptions::default()).unwrap();
        assert_eq!(got, b);
        assert_eq!(pl, vec![Placement { line: 1, offset: 0, fuzz: 0 }]);
        let (back, _) = apply(b, &hunks, ApplyOptions { reverse: true, fuzz: 0 }).unwrap();
        assert_eq!(back, a);
    }

    #[test]
    fn offsets_and_fuzz() {
        let a: Vec<u8> = (0..40).flat_map(|i| format!("line {i}\n").into_bytes()).collect();
        let b = String::from_utf8(a.clone()).unwrap().replace("line 20\n", "LINE 20\n").into_bytes();
        let hunks = parse(&make_patch(&a, &b, 3)).unwrap();
        // the target file gained 5 lines at the top
        let mut shifted = b"new\nnew\nnew\nnew\nnew\n".to_vec();
        shifted.extend_from_slice(&a);
        let (got, pl) = apply(&shifted, &hunks, ApplyOptions::default()).unwrap();
        assert_eq!(pl[0].offset, 5);
        assert!(String::from_utf8(got).unwrap().contains("LINE 20"));
        // and lost a line above the change, inside the context
        let edited = String::from_utf8(a.clone()).unwrap().replace("line 18\n", "line eighteen\n");
        assert!(apply(edited.as_bytes(), &hunks, ApplyOptions::default()).is_err());
        let (_, pl) = apply(edited.as_bytes(), &hunks, ApplyOptions { reverse: false, fuzz: 2 }).unwrap();
        assert_eq!(pl[0].fuzz, 2);
    }

    #[test]
    fn insert_into_empty_and_no_newline() {
        let p = make_patch(b"", b"x\ny", 3);
        let hunks = parse(&p).unwrap();
        assert_eq!(apply(b"", &hunks, ApplyOptions::default()).unwrap().0, b"x\ny");
        let p = make_patch(b"a\nb", b"a\nb\n", 3);
        let hunks = parse(&p).unwrap();
        assert_eq!(apply(b"a\nb", &hunks, ApplyOptions::default()).unwrap().0, b"a\nb\n");
        assert_eq!(apply(b"a\nb\n", &hunks, ApplyOptions { reverse: true, fuzz: 0 }).unwrap().0, b"a\nb");
    }

    #[test]
    fn hunks_at_the_ends_are_anchored() {
        let a: Vec<u8> = (0..20).flat_map(|i| format!("{i}\n").into_bytes()).collect();
        let b = String::from_utf8(a.clone()).unwrap().replace("0\n1\n", "zero\n1\n").replace("19\n", "end\n").into_bytes();
        let (a, b) = (a.as_slice(), b.as_slice());
        let hunks = parse(&make_patch(a, b, 3)).unwrap();
        assert_eq!(hunks.len(), 2);
        // lines added above: the first hunk can no longer sit at the top
        let mut moved = b"x\n".to_vec();
        moved.extend_from_slice(a);
        assert!(apply(&moved, &hunks, ApplyOptions::default()).is_err());
        // lines added below: the second hunk can no longer end the file
        let mut longer = a.to_vec();
        longer.extend_from_slice(b"y\n");
        assert!(apply(&longer, &hunks[1..], ApplyOptions::default()).is_err());
        assert_eq!(apply(a, &hunks, ApplyOptions::default()).unwrap().0, b);
        // enough fuzz lifts the anchor, as in GNU patch
        assert!(apply(&moved, &hunks, ApplyOptions { reverse: false, fuzz: 2 }).is_err());
        let (out, pl) = apply(&moved, &hunks, ApplyOptions { reverse: false, fuzz: 3 }).unwrap();
        assert_eq!(pl[0].fuzz, 3);
        assert!(out.starts_with(b"x\nzero\n"));
    }

    #[test]
    fn bad_patches() {
        assert!(parse(b"@@ -x +1 @@\n").is_err());
        assert!(parse(b"@@ -1,2 +1,2 @@\n a\n").is_err());
        assert!(parse(b"@@ -1 +1 @@\n?a\n").is_err());
        assert_eq!(parse(b"no hunks here\n").unwrap(), vec![]);
        // an empty context line without its leading space still parses
        let h = parse(b"@@ -1,2 +1,2 @@\n\n-a\n+b\n").unwrap();
        assert_eq!(h[0].lines[0], (b' ', b"\n".to_vec()));
        let hunks = parse(&make_patch(b"a\n", b"b\n", 3)).unwrap();
        assert!(apply(b"zzz\n", &hunks, ApplyOptions { reverse: false, fuzz: 3 }).is_err());
    }

    #[test]
    fn round_trips() {
        let mut seed = 0x5eed_u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..1500 {
            let a: Vec<u8> = (0..r() % 30).flat_map(|_| format!("{}\n", r() % 6).into_bytes()).collect();
            let b: Vec<u8> = (0..r() % 30).flat_map(|_| format!("{}\n", r() % 6).into_bytes()).collect();
            let alg = Algorithm::ALL[(r() % 5) as usize];
            let ctx = (r() % 4) as usize;
            let p = unified::patch(&diff(&a, &b, &Options { algorithm: alg, ..Options::default() }), "a", "b", ctx);
            let hunks = parse(&p).unwrap();
            assert_eq!(apply(&a, &hunks, ApplyOptions::default()).unwrap().0, b);
            assert_eq!(apply(&b, &hunks, ApplyOptions { reverse: true, fuzz: 0 }).unwrap().0, a);
        }
    }
}
