//! Three-way merge in the manner of git's xmerge.c (`git merge-file`).
//!
//! Diff the base against each side, walk both edit scripts together, take
//! each change that only one side made, take a change both sides made
//! identically once, and mark everything else as a conflict. At the
//! default "zealous alnum" level, each conflict's two sides are then
//! diffed against each other so lines they agree on drop out of it, and
//! conflicts separated by at most three lines, or by lines with no letters
//! or digits, are joined again.

use crate::diff::{Algorithm, Change, Options, mark, script};
use crate::lines::split_lines;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// `<<<<<<<`, ours, `=======`, theirs, `>>>>>>>`
    Merge,
    /// also shows the base after `|||||||`; no refinement, as in git
    Diff3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// every overlap is a conflict, even identical changes
    Minimal,
    /// identical changes are not conflicts
    Eager,
    /// conflicts are refined by diffing the two sides
    Zealous,
    /// and joined across gaps with no alphanumerics (git's default)
    ZealousAlnum,
}

#[derive(Clone, Debug)]
pub struct MergeOptions {
    pub style: Style,
    pub level: Level,
    pub algorithm: Algorithm,
    pub labels: [String; 3],
    pub marker_size: usize,
}

impl Default for MergeOptions {
    fn default() -> Self {
        MergeOptions {
            style: Style::Merge,
            level: Level::ZealousAlnum,
            algorithm: Algorithm::Myers,
            labels: ["ours".into(), "base".into(), "theirs".into()],
            marker_size: 7,
        }
    }
}

/// xdmerge_t: mode 0 conflict, 1 ours, 2 theirs, 4 both made the same change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct M {
    mode: u8,
    i0: i64,
    chg0: i64,
    i1: i64,
    chg1: i64,
    i2: i64,
    chg2: i64,
}

fn changes_of(a: &[&[u8]], b: &[&[u8]], algorithm: Algorithm) -> Vec<Change> {
    // git merge-file diffs with no flags, so no indent heuristic
    let opts = Options { algorithm, indent_heuristic: false, ..Options::default() };
    let (ca, cb) = mark(a, b, &opts);
    script(&ca, &cb)
}

#[allow(clippy::too_many_arguments)]
fn append(list: &mut Vec<M>, mode: u8, i0: i64, chg0: i64, i1: i64, chg1: i64, i2: i64, chg2: i64) {
    if let Some(m) = list.last_mut() {
        if i1 <= m.i1 + m.chg1 || i2 <= m.i2 + m.chg2 {
            if mode != m.mode {
                m.mode = 0;
            }
            m.chg0 = i0 + chg0 - m.i0;
            m.chg1 = i1 + chg1 - m.i1;
            m.chg2 = i2 + chg2 - m.i2;
            return;
        }
    }
    list.push(M { mode, i0, chg0, i1, chg1, i2, chg2 });
}

fn has_alnum(lines: &[&[u8]]) -> bool {
    lines.iter().any(|l| l.iter().any(|c| c.is_ascii_alphanumeric()))
}

/// The result and the number of conflicts.
pub fn merge(ours: &[u8], base: &[u8], theirs: &[u8], opts: &MergeOptions) -> (Vec<u8>, usize) {
    let lo = split_lines(base);
    let l1 = split_lines(ours);
    let l2 = split_lines(theirs);
    let x1 = changes_of(&lo, &l1, opts.algorithm);
    let x2 = changes_of(&lo, &l2, opts.algorithm);
    if x1.is_empty() {
        return (theirs.to_vec(), 0);
    }
    if x2.is_empty() {
        return (ours.to_vec(), 0);
    }
    let mut level = opts.level;
    if opts.style == Style::Diff3 && level > Level::Eager {
        level = Level::Eager;
    }

    let mut list: Vec<M> = Vec::new();
    let (mut p1, mut p2) = (0, 0);
    let c = |x: &Change| (x.i1 as i64, x.del as i64, x.i2 as i64, x.ins as i64);
    while p1 < x1.len() && p2 < x2.len() {
        let (a_i1, a_chg1, a_i2, a_chg2) = c(&x1[p1]);
        let (b_i1, b_chg1, b_i2, b_chg2) = c(&x2[p2]);
        if a_i1 + a_chg1 < b_i1 {
            append(&mut list, 1, a_i1, a_chg1, a_i2, a_chg2, b_i2 - b_i1 + a_i1, a_chg1);
            p1 += 1;
            continue;
        }
        if b_i1 + b_chg1 < a_i1 {
            append(&mut list, 2, b_i1, b_chg1, a_i2 - a_i1 + b_i1, b_chg1, b_i2, b_chg2);
            p2 += 1;
            continue;
        }
        let same = a_i1 == b_i1
            && a_chg1 == b_chg1
            && a_chg2 == b_chg2
            && l1[a_i2 as usize..(a_i2 + a_chg2) as usize] == l2[b_i2 as usize..(b_i2 + b_chg2) as usize];
        if level == Level::Minimal || !same {
            let off = a_i1 - b_i1;
            let ffo = off + a_chg1 - b_chg1;
            let (mut i0, mut i1, mut i2) = (a_i1, a_i2, b_i2);
            if off > 0 {
                i0 -= off;
                i1 -= off;
            } else {
                i2 += off;
            }
            let mut chg0 = a_i1 + a_chg1 - i0;
            let mut chg1 = a_i2 + a_chg2 - i1;
            let mut chg2 = b_i2 + b_chg2 - i2;
            if ffo < 0 {
                chg0 -= ffo;
                chg1 -= ffo;
            } else {
                chg2 += ffo;
            }
            append(&mut list, 0, i0, chg0, i1, chg1, i2, chg2);
        }
        let e1 = a_i1 + a_chg1;
        let e2 = b_i1 + b_chg1;
        if e1 >= e2 {
            p2 += 1;
        }
        if e2 >= e1 {
            p1 += 1;
        }
    }
    for x in &x1[p1..] {
        let (a_i1, a_chg1, a_i2, a_chg2) = c(x);
        let (bi1, bi2) = x2.last().map(|b| ((b.i1 + b.del) as i64, (b.i2 + b.ins) as i64)).unwrap();
        append(&mut list, 1, a_i1, a_chg1, a_i2, a_chg2, bi2 - bi1 + a_i1, a_chg1);
    }
    for x in &x2[p2..] {
        let (b_i1, b_chg1, b_i2, b_chg2) = c(x);
        let (ai1, ai2) = x1.last().map(|a| ((a.i1 + a.del) as i64, (a.i2 + a.ins) as i64)).unwrap();
        append(&mut list, 2, b_i1, b_chg1, ai2 - ai1 + b_i1, b_chg1, b_i2, b_chg2);
    }

    if level >= Level::Zealous {
        list = refine(&list, &l1, &l2, opts.algorithm);
        simplify(&mut list, &l1, level > Level::Zealous);
    }

    // xdl_fill_merge_buffer
    let mut out = Vec::new();
    let mut conflicts = 0;
    let mut i = 0usize;
    let copy = |out: &mut Vec<u8>, lines: &[&[u8]], add_nl: bool| {
        for l in lines {
            out.extend_from_slice(l);
        }
        if add_nl && lines.last().is_some_and(|l| l.last() != Some(&b'\n')) {
            out.push(b'\n');
        }
    };
    let marker = |out: &mut Vec<u8>, ch: u8, label: &str| {
        out.extend(std::iter::repeat_n(ch, opts.marker_size));
        if !label.is_empty() {
            out.push(b' ');
            out.extend_from_slice(label.as_bytes());
        }
        out.push(b'\n');
    };
    let r = |s: i64, n: i64| s as usize..(s + n) as usize;
    for m in &list {
        match m.mode {
            0 => {
                conflicts += 1;
                copy(&mut out, &l1[i..m.i1 as usize], false);
                marker(&mut out, b'<', &opts.labels[0]);
                copy(&mut out, &l1[r(m.i1, m.chg1)], true);
                if opts.style == Style::Diff3 {
                    marker(&mut out, b'|', &opts.labels[1]);
                    copy(&mut out, &lo[r(m.i0, m.chg0)], true);
                }
                marker(&mut out, b'=', "");
                copy(&mut out, &l2[r(m.i2, m.chg2)], true);
                marker(&mut out, b'>', &opts.labels[2]);
            }
            1 | 2 => {
                copy(&mut out, &l1[i..m.i1 as usize], false);
                if m.mode == 1 {
                    copy(&mut out, &l1[r(m.i1, m.chg1)], false);
                } else {
                    copy(&mut out, &l2[r(m.i2, m.chg2)], false);
                }
            }
            _ => continue,
        }
        i = (m.i1 + m.chg1) as usize;
    }
    copy(&mut out, &l1[i..], false);
    (out, conflicts)
}

/// xdl_refine_conflicts: diff the two sides of each conflict and keep only
/// the parts where they differ.
fn refine(list: &[M], l1: &[&[u8]], l2: &[&[u8]], algorithm: Algorithm) -> Vec<M> {
    let mut out = Vec::new();
    for &m in list {
        if m.mode != 0 || m.chg1 == 0 || m.chg2 == 0 {
            out.push(m);
            continue;
        }
        let s1 = &l1[m.i1 as usize..(m.i1 + m.chg1) as usize];
        let s2 = &l2[m.i2 as usize..(m.i2 + m.chg2) as usize];
        let xs = changes_of(s1, s2, algorithm);
        if xs.is_empty() {
            out.push(M { mode: 4, ..m });
            continue;
        }
        for x in xs {
            out.push(M { mode: 0, i1: x.i1 as i64 + m.i1, chg1: x.del as i64, i2: x.i2 as i64 + m.i2, chg2: x.ins as i64, ..m });
        }
    }
    out
}

/// xdl_simplify_non_conflicts: join conflicts with little in between.
fn simplify(list: &mut Vec<M>, l1: &[&[u8]], if_no_alnum: bool) {
    let mut k = 0;
    while k + 1 < list.len() {
        let (m, n) = (list[k], list[k + 1]);
        let begin = m.i1 + m.chg1;
        let end = n.i1;
        if m.mode != 0 || n.mode != 0 || (end - begin > 3 && (!if_no_alnum || has_alnum(&l1[begin as usize..end as usize]))) {
            k += 1;
        } else {
            list[k].chg1 = n.i1 + n.chg1 - m.i1;
            list[k].chg2 = n.i2 + n.chg2 - m.i2;
            list.remove(k + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(o: &str, a: &str, b: &str) -> (String, usize) {
        let (out, n) = merge(a.as_bytes(), o.as_bytes(), b.as_bytes(), &MergeOptions::default());
        (String::from_utf8(out).unwrap(), n)
    }

    #[test]
    fn clean_merges() {
        let o = "1\n2\n3\n4\n5\n6\n7\n8\n9\n";
        let a = "1\nTWO\n3\n4\n5\n6\n7\n8\n9\n";
        let b = "1\n2\n3\n4\n5\n6\n7\nEIGHT\n9\n";
        assert_eq!(m(o, a, b), ("1\nTWO\n3\n4\n5\n6\n7\nEIGHT\n9\n".into(), 0));
        // one side unchanged
        assert_eq!(m(o, o, b), (b.into(), 0));
        assert_eq!(m(o, a, o), (a.into(), 0));
        // both made the same change
        assert_eq!(m(o, a, a), (a.into(), 0));
    }

    #[test]
    fn conflict_markers() {
        let (out, n) = m("a\nx\nb\n", "a\ny\nb\n", "a\nz\nb\n");
        assert_eq!(n, 1);
        assert_eq!(out, "a\n<<<<<<< ours\ny\n=======\nz\n>>>>>>> theirs\nb\n");
        let opts = MergeOptions { style: Style::Diff3, ..MergeOptions::default() };
        let (out, n) = merge(b"a\ny\nb\n", b"a\nx\nb\n", b"a\nz\nb\n", &opts);
        assert_eq!(n, 1);
        assert_eq!(String::from_utf8(out).unwrap(), "a\n<<<<<<< ours\ny\n||||||| base\nx\n=======\nz\n>>>>>>> theirs\nb\n");
    }

    #[test]
    fn refinement_shrinks_conflicts() {
        // both sides replace x with three lines that share their ends
        let o = "a\nx\nb\n";
        let a = "a\nstart\nmine\nend\nb\n";
        let b = "a\nstart\nyours\nend\nb\n";
        let (out, n) = m(o, a, b);
        assert_eq!(n, 1);
        assert_eq!(out, "a\nstart\n<<<<<<< ours\nmine\n=======\nyours\n>>>>>>> theirs\nend\nb\n");
        let eager = MergeOptions { level: Level::Eager, ..MergeOptions::default() };
        let (out, _) = merge(a.as_bytes(), o.as_bytes(), b.as_bytes(), &eager);
        assert!(String::from_utf8(out).unwrap().starts_with("a\n<<<<<<< ours\nstart\n"));
        // identical replacements found by refinement are not conflicts
        let (out, n) = m("a\nx\ny\nb\n", "a\nq\nb\n", "a\nq\nb\n");
        assert_eq!((out.as_str(), n), ("a\nq\nb\n", 0));
        let minimal = MergeOptions { level: Level::Minimal, ..MergeOptions::default() };
        let (_, n) = merge(b"a\nq\nb\n", b"a\nx\nb\n", b"a\nq\nb\n", &minimal);
        assert_eq!(n, 1);
    }

    #[test]
    fn joins_conflicts_across_punctuation() {
        let o = "a\n1\n}\n}\n}\n}\n2\nb\n";
        let a = "a\nA1\n}\n}\n}\n}\nA2\nb\n";
        let b = "a\nB1\n}\n}\n}\n}\nB2\nb\n";
        let (_, n) = m(o, a, b);
        assert_eq!(n, 1);
        let zealous = MergeOptions { level: Level::Zealous, ..MergeOptions::default() };
        let (_, n) = merge(a.as_bytes(), o.as_bytes(), b.as_bytes(), &zealous);
        assert_eq!(n, 2);
    }

    #[test]
    fn no_newline_at_end_in_conflict() {
        let (out, n) = m("a\nx", "a\ny", "a\nz");
        assert_eq!(n, 1);
        assert_eq!(out, "a\n<<<<<<< ours\ny\n=======\nz\n>>>>>>> theirs\n");
    }
}
