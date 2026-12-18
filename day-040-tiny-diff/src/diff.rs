//! The whole pipeline, from bytes to an edit script.

use crate::lines::{self, Whitespace};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Algorithm {
    #[default]
    Myers,
    Minimal,
    Patience,
    Histogram,
    /// Not in git: a truly minimal Myers diff.
    Exact,
}

impl Algorithm {
    pub fn parse(s: &str) -> Option<Algorithm> {
        match s {
            "myers" | "default" => Some(Algorithm::Myers),
            "minimal" => Some(Algorithm::Minimal),
            "patience" => Some(Algorithm::Patience),
            "histogram" => Some(Algorithm::Histogram),
            "exact" => Some(Algorithm::Exact),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Algorithm::Myers => "myers",
            Algorithm::Minimal => "minimal",
            Algorithm::Patience => "patience",
            Algorithm::Histogram => "histogram",
            Algorithm::Exact => "exact",
        }
    }
    pub const ALL: [Algorithm; 5] = [Algorithm::Myers, Algorithm::Minimal, Algorithm::Patience, Algorithm::Histogram, Algorithm::Exact];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub algorithm: Algorithm,
    pub whitespace: Whitespace,
    pub indent_heuristic: bool,
    pub context: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { algorithm: Algorithm::Myers, whitespace: Whitespace::Exact, indent_heuristic: true, context: 3 }
    }
}

/// One block of changed lines: `del` lines at `i1` in A replaced by `ins`
/// lines at `i2` in B (0-based).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    pub i1: usize,
    pub i2: usize,
    pub del: usize,
    pub ins: usize,
}

/// Change flags for both files, after compaction.
pub fn mark(la: &[&[u8]], lb: &[&[u8]], opts: &Options) -> (Vec<bool>, Vec<bool>) {
    let c = lines::classify(la, lb, opts.whitespace);
    let (mut ca, mut cb) = match opts.algorithm {
        Algorithm::Myers => crate::myers::diff(&c.a, &c.b, false),
        Algorithm::Minimal => crate::myers::diff(&c.a, &c.b, true),
        Algorithm::Patience => crate::patience::diff(&c.a, &c.b, false),
        Algorithm::Histogram => crate::histogram::diff(&c.a, &c.b, false),
        Algorithm::Exact => crate::myers::diff_exact(&c.a, &c.b),
    };
    crate::compact::compact(&c.a, &c.b, la, lb, &mut ca, &mut cb, opts.indent_heuristic);
    (ca, cb)
}

/// Group change flags into blocks, like xdl_build_script.
pub fn script(ca: &[bool], cb: &[bool]) -> Vec<Change> {
    let mut out = Vec::new();
    let (mut i1, mut i2) = (0, 0);
    while i1 < ca.len() || i2 < cb.len() {
        let in1 = i1 < ca.len() && ca[i1];
        let in2 = i2 < cb.len() && cb[i2];
        if in1 || in2 {
            let (s1, s2) = (i1, i2);
            while i1 < ca.len() && ca[i1] {
                i1 += 1;
            }
            while i2 < cb.len() && cb[i2] {
                i2 += 1;
            }
            out.push(Change { i1: s1, i2: s2, del: i1 - s1, ins: i2 - s2 });
        } else {
            i1 += 1;
            i2 += 1;
        }
    }
    out
}

/// A finished diff of two texts.
pub struct Diff<'a> {
    pub a: Vec<&'a [u8]>,
    pub b: Vec<&'a [u8]>,
    pub changes: Vec<Change>,
}

pub fn diff<'a>(a: &'a [u8], b: &'a [u8], opts: &Options) -> Diff<'a> {
    let la = lines::split_lines(a);
    let lb = lines::split_lines(b);
    let (ca, cb) = mark(&la, &lb, opts);
    let changes = script(&ca, &cb);
    Diff { a: la, b: lb, changes }
}

impl Diff<'_> {
    pub fn deleted(&self) -> usize {
        self.changes.iter().map(|c| c.del).sum()
    }
    pub fn inserted(&self) -> usize {
        self.changes.iter().map(|c| c.ins).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_groups() {
        let ca = [false, true, true, false, false];
        let cb = [true, false, false, true];
        let s = script(&ca, &cb);
        assert_eq!(s, vec![Change { i1: 0, i2: 0, del: 0, ins: 1 }, Change { i1: 1, i2: 2, del: 2, ins: 0 }, Change { i1: 4, i2: 3, del: 0, ins: 1 }]);
        assert!(script(&[], &[]).is_empty());
    }

    #[test]
    fn names_round_trip() {
        for a in Algorithm::ALL {
            assert_eq!(Algorithm::parse(a.name()), Some(a));
        }
        assert_eq!(Algorithm::parse("default"), Some(Algorithm::Myers));
        assert_eq!(Algorithm::parse("nope"), None);
    }

    #[test]
    fn counts() {
        let d = diff(b"a\nb\nc\n", b"a\nx\nc\nd\n", &Options::default());
        assert_eq!((d.deleted(), d.inserted(), d.changes.len()), (1, 2, 2));
        for alg in Algorithm::ALL {
            let o = Options { algorithm: alg, ..Options::default() };
            let d = diff(b"a\nb\nc\n", b"a\nx\nc\nd\n", &o);
            assert_eq!(d.deleted() + d.inserted(), 3);
        }
    }
}
