//! Sliding blocks of changes to the most readable spot, as xdiff's
//! xdl_change_compact does.
//!
//! When a block of added (or deleted) lines starts with the same line it
//! ends with, it can slide by one without changing the diff's size:
//! inserting "b c b" after "a b" and inserting "c b b" after "a" are the same
//! edit. xdiff first merges blocks that touch while sliding, then puts each
//! block either where it lines up with a block in the other file, or, with
//! the indent heuristic, where the cuts above and below it fall at the most
//! natural indentation and blank-line boundaries.

const START_OF_FILE_PENALTY: i64 = 1;
const END_OF_FILE_PENALTY: i64 = 21;
const TOTAL_BLANK_WEIGHT: i64 = -30;
const POST_BLANK_WEIGHT: i64 = 6;
const RELATIVE_INDENT_PENALTY: i64 = -4;
const RELATIVE_INDENT_WITH_BLANK_PENALTY: i64 = 10;
const RELATIVE_OUTDENT_PENALTY: i64 = 24;
const RELATIVE_OUTDENT_WITH_BLANK_PENALTY: i64 = 17;
const RELATIVE_DEDENT_PENALTY: i64 = 23;
const RELATIVE_DEDENT_WITH_BLANK_PENALTY: i64 = 17;
const INDENT_WEIGHT: i64 = 60;
const INDENT_HEURISTIC_MAX_SLIDING: i64 = 100;
const MAX_INDENT: i64 = 200;
const MAX_BLANKS: i64 = 20;

/// One side: class numbers, raw lines, and change flags with a false
/// sentinel at each end (index 0 and n + 1).
struct Side<'a> {
    ha: &'a [u32],
    lines: &'a [&'a [u8]],
    rchg: Vec<bool>,
}

impl Side<'_> {
    fn nrec(&self) -> i64 {
        self.ha.len() as i64
    }
    fn chg(&self, i: i64) -> bool {
        self.rchg[(i + 1) as usize]
    }
    fn set(&mut self, i: i64, v: bool) {
        self.rchg[(i + 1) as usize] = v;
    }
}

#[derive(Clone, Copy)]
struct Group {
    start: i64,
    end: i64,
}

fn group_init(s: &Side) -> Group {
    let mut g = Group { start: 0, end: 0 };
    while s.chg(g.end) {
        g.end += 1;
    }
    g
}

fn group_next(s: &Side, g: &mut Group) -> bool {
    if g.end == s.nrec() {
        return false;
    }
    g.start = g.end + 1;
    g.end = g.start;
    while s.chg(g.end) {
        g.end += 1;
    }
    true
}

fn group_previous(s: &Side, g: &mut Group) -> bool {
    if g.start == 0 {
        return false;
    }
    g.end = g.start - 1;
    g.start = g.end;
    while s.chg(g.start - 1) {
        g.start -= 1;
    }
    true
}

fn group_slide_down(s: &mut Side, g: &mut Group) -> bool {
    if g.end < s.nrec() && s.ha[g.start as usize] == s.ha[g.end as usize] {
        s.set(g.start, false);
        g.start += 1;
        s.set(g.end, true);
        g.end += 1;
        while s.chg(g.end) {
            g.end += 1;
        }
        true
    } else {
        false
    }
}

fn group_slide_up(s: &mut Side, g: &mut Group) -> bool {
    if g.start > 0 && s.ha[(g.start - 1) as usize] == s.ha[(g.end - 1) as usize] {
        g.start -= 1;
        s.set(g.start, true);
        g.end -= 1;
        s.set(g.end, false);
        while s.chg(g.start - 1) {
            g.start -= 1;
        }
        true
    } else {
        false
    }
}

/// Indentation width with tabs to 8 columns, or -1 for a blank line.
pub fn get_indent(line: &[u8]) -> i64 {
    let mut ret = 0i64;
    for &c in line {
        if !crate::lines::is_space(c) {
            return ret;
        } else if c == b' ' {
            ret += 1;
        } else if c == b'\t' {
            ret += 8 - ret % 8;
        }
        if ret >= MAX_INDENT {
            return MAX_INDENT;
        }
    }
    -1
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Measure {
    end_of_file: bool,
    indent: i64,
    pre_blank: i64,
    pre_indent: i64,
    post_blank: i64,
    post_indent: i64,
}

fn measure_split(s: &Side, split: i64) -> Measure {
    let mut m = Measure::default();
    if split >= s.nrec() {
        m.end_of_file = true;
        m.indent = -1;
    } else {
        m.indent = get_indent(s.lines[split as usize]);
    }
    m.pre_indent = -1;
    let mut i = split - 1;
    while i >= 0 {
        m.pre_indent = get_indent(s.lines[i as usize]);
        if m.pre_indent != -1 {
            break;
        }
        m.pre_blank += 1;
        if m.pre_blank == MAX_BLANKS {
            m.pre_indent = 0;
            break;
        }
        i -= 1;
    }
    m.post_indent = -1;
    let mut i = split + 1;
    while i < s.nrec() {
        m.post_indent = get_indent(s.lines[i as usize]);
        if m.post_indent != -1 {
            break;
        }
        m.post_blank += 1;
        if m.post_blank == MAX_BLANKS {
            m.post_indent = 0;
            break;
        }
        i += 1;
    }
    m
}

#[derive(Debug, Default, Clone, Copy)]
struct Score {
    effective_indent: i64,
    penalty: i64,
}

fn score_add_split(m: &Measure, s: &mut Score) {
    if m.pre_indent == -1 && m.pre_blank == 0 {
        s.penalty += START_OF_FILE_PENALTY;
    }
    if m.end_of_file {
        s.penalty += END_OF_FILE_PENALTY;
    }
    let post_blank = if m.indent == -1 { 1 + m.post_blank } else { 0 };
    let total_blank = m.pre_blank + post_blank;
    s.penalty += TOTAL_BLANK_WEIGHT * total_blank;
    s.penalty += POST_BLANK_WEIGHT * post_blank;
    let indent = if m.indent != -1 { m.indent } else { m.post_indent };
    let any_blanks = total_blank != 0;
    s.effective_indent += indent;
    if indent == -1 || m.pre_indent == -1 {
        // nothing more
    } else if indent > m.pre_indent {
        s.penalty += if any_blanks { RELATIVE_INDENT_WITH_BLANK_PENALTY } else { RELATIVE_INDENT_PENALTY };
    } else if indent == m.pre_indent {
        // same level
    } else if m.post_indent != -1 && m.post_indent > indent {
        s.penalty += if any_blanks { RELATIVE_OUTDENT_WITH_BLANK_PENALTY } else { RELATIVE_OUTDENT_PENALTY };
    } else {
        s.penalty += if any_blanks { RELATIVE_DEDENT_WITH_BLANK_PENALTY } else { RELATIVE_DEDENT_PENALTY };
    }
}

fn score_cmp(s1: &Score, s2: &Score) -> i64 {
    let cmp_indents = (s1.effective_indent > s2.effective_indent) as i64 - (s1.effective_indent < s2.effective_indent) as i64;
    INDENT_WEIGHT * cmp_indents + (s1.penalty - s2.penalty)
}

fn compact_one(x: &mut Side, o: &mut Side, indent_heuristic: bool) {
    let mut g = group_init(x);
    let mut go = group_init(o);
    loop {
        if g.end != g.start {
            let mut earliest_end;
            let mut end_matching_other;
            loop {
                let groupsize = g.end - g.start;
                end_matching_other = -1;
                while group_slide_up(x, &mut g) {
                    assert!(group_previous(o, &mut go), "group sync broken sliding up");
                }
                earliest_end = g.end;
                if go.end > go.start {
                    end_matching_other = g.end;
                }
                loop {
                    if !group_slide_down(x, &mut g) {
                        break;
                    }
                    assert!(group_next(o, &mut go), "group sync broken sliding down");
                    if go.end > go.start {
                        end_matching_other = g.end;
                    }
                }
                if groupsize == g.end - g.start {
                    break;
                }
            }
            let groupsize = g.end - g.start;
            if g.end == earliest_end {
                // could not move
            } else if end_matching_other != -1 {
                while go.end == go.start {
                    assert!(group_slide_up(x, &mut g), "match disappeared");
                    assert!(group_previous(o, &mut go), "group sync broken sliding to match");
                }
            } else if indent_heuristic {
                let mut shift = earliest_end;
                if g.end - groupsize - 1 > shift {
                    shift = g.end - groupsize - 1;
                }
                if g.end - INDENT_HEURISTIC_MAX_SLIDING > shift {
                    shift = g.end - INDENT_HEURISTIC_MAX_SLIDING;
                }
                let mut best_shift = -1;
                let mut best = Score::default();
                while shift <= g.end {
                    let mut score = Score::default();
                    score_add_split(&measure_split(x, shift), &mut score);
                    score_add_split(&measure_split(x, shift - groupsize), &mut score);
                    if best_shift == -1 || score_cmp(&score, &best) <= 0 {
                        best = score;
                        best_shift = shift;
                    }
                    shift += 1;
                }
                while g.end > best_shift {
                    assert!(group_slide_up(x, &mut g), "best shift unreached");
                    assert!(group_previous(o, &mut go), "group sync broken sliding to blank line");
                }
            }
        }
        if !group_next(x, &mut g) {
            break;
        }
        assert!(group_next(o, &mut go), "group sync broken moving to next group");
    }
}

/// Compact the changes of A against B, then of B against A, like xdl_diff.
pub fn compact(ha: &[u32], hb: &[u32], la: &[&[u8]], lb: &[&[u8]], ca: &mut Vec<bool>, cb: &mut Vec<bool>, indent_heuristic: bool) {
    let wrap = |c: &[bool]| {
        let mut v = Vec::with_capacity(c.len() + 2);
        v.push(false);
        v.extend_from_slice(c);
        v.push(false);
        v
    };
    let mut sa = Side { ha, lines: la, rchg: wrap(ca) };
    let mut sb = Side { ha: hb, lines: lb, rchg: wrap(cb) };
    compact_one(&mut sa, &mut sb, indent_heuristic);
    compact_one(&mut sb, &mut sa, indent_heuristic);
    *ca = sa.rchg[1..sa.rchg.len() - 1].to_vec();
    *cb = sb.rchg[1..sb.rchg.len() - 1].to_vec();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indents() {
        assert_eq!(get_indent(b"\n"), -1);
        assert_eq!(get_indent(b"   \t\n"), -1);
        assert_eq!(get_indent(b"x\n"), 0);
        assert_eq!(get_indent(b"  x"), 2);
        assert_eq!(get_indent(b"\tx"), 8);
        assert_eq!(get_indent(b"   \tx"), 8);
        assert_eq!(get_indent(b"\t  x"), 10);
        let deep = [b' '; 300];
        let mut l = deep.to_vec();
        l.push(b'x');
        assert_eq!(get_indent(&l), MAX_INDENT);
    }

    fn run(a: &[&str], b: &[&str], ca: Vec<bool>, cb: Vec<bool>, heur: bool) -> (Vec<bool>, Vec<bool>) {
        let la: Vec<&[u8]> = a.iter().map(|s| s.as_bytes()).collect();
        let lb: Vec<&[u8]> = b.iter().map(|s| s.as_bytes()).collect();
        let c = crate::lines::classify(&la, &lb, crate::lines::Whitespace::Exact);
        let (mut ca, mut cb) = (ca, cb);
        compact(&c.a, &c.b, &la, &lb, &mut ca, &mut cb, heur);
        (ca, cb)
    }

    #[test]
    fn slides_down_without_heuristic() {
        // inserting a second "b" can be shown at either spot; xdiff picks
        // the lowest
        let a = ["a\n", "b\n", "c\n"];
        let b = ["a\n", "b\n", "b\n", "c\n"];
        let (_, cb) = run(&a, &b, vec![false; 3], vec![false, true, false, false], false);
        assert_eq!(cb, vec![false, false, true, false]);
    }

    #[test]
    fn indent_heuristic_keeps_functions_whole() {
        // adding a function between two others: the block can slide over the
        // shared "}" and blank lines; the heuristic cuts at the blank line
        let a = ["fn a() {\n", "}\n", "\n", "fn c() {\n", "}\n"];
        let b = ["fn a() {\n", "}\n", "\n", "fn b() {\n", "}\n", "\n", "fn c() {\n", "}\n"];
        // a diff that put the new lines at "}\n\nfn b() {"
        let cb0 = vec![false, true, true, true, false, false, false, false];
        let (_, plain) = run(&a, &b, vec![false; 5], cb0.clone(), false);
        assert_eq!(plain, vec![false, false, false, true, true, true, false, false]);
        let (_, heur) = run(&a, &b, vec![false; 5], cb0, true);
        assert_eq!(heur, vec![false, false, false, true, true, true, false, false]);
    }

    #[test]
    fn heuristic_prefers_blank_line_boundaries() {
        let a = ["x\n", "\n", "y\n"];
        let b = ["x\n", "\n", "new\n", "\n", "y\n"];
        // inserted "\nnew" right after x, or "new\n\n" after the blank
        let (_, cb) = run(&a, &b, vec![false; 3], vec![false, true, true, false, false], true);
        assert_eq!(cb, vec![false, false, true, true, false]);
        let (_, cb) = run(&a, &b, vec![false; 3], vec![false, true, true, false, false], false);
        assert_eq!(cb, vec![false, false, true, true, false]);
    }

    #[test]
    fn aligns_with_changes_in_the_other_file() {
        // a deletion next to an insertion slides to sit beside it
        let a = ["a\n", "a\n", "x\n"];
        let b = ["a\n", "y\n"];
        let (ca, cb) = run(&a, &b, vec![true, false, true], vec![false, true], true);
        assert_eq!((ca, cb), (vec![false, true, true], vec![false, true]));
    }

    #[test]
    fn scores_cover_every_branch() {
        let mut s = Score::default();
        // end of file, blanks
        score_add_split(&Measure { end_of_file: true, indent: -1, pre_blank: 0, pre_indent: -1, post_blank: 0, post_indent: -1 }, &mut s);
        assert_eq!(s.penalty, START_OF_FILE_PENALTY + END_OF_FILE_PENALTY + TOTAL_BLANK_WEIGHT + POST_BLANK_WEIGHT);
        let base = Measure { end_of_file: false, indent: 4, pre_blank: 0, pre_indent: 0, post_blank: 0, post_indent: 4 };
        let pen = |m: Measure| {
            let mut s = Score::default();
            score_add_split(&m, &mut s);
            s.penalty
        };
        assert_eq!(pen(base), RELATIVE_INDENT_PENALTY);
        assert_eq!(pen(Measure { pre_blank: 1, ..base }), TOTAL_BLANK_WEIGHT + RELATIVE_INDENT_WITH_BLANK_PENALTY);
        assert_eq!(pen(Measure { pre_indent: 4, ..base }), 0);
        assert_eq!(pen(Measure { pre_indent: 8, post_indent: 8, ..base }), RELATIVE_OUTDENT_PENALTY);
        assert_eq!(pen(Measure { pre_indent: 8, post_indent: 8, pre_blank: 1, ..base }), TOTAL_BLANK_WEIGHT + RELATIVE_OUTDENT_WITH_BLANK_PENALTY);
        assert_eq!(pen(Measure { pre_indent: 8, post_indent: 0, ..base }), RELATIVE_DEDENT_PENALTY);
        assert_eq!(pen(Measure { pre_indent: 8, post_indent: 0, pre_blank: 2, ..base }), 2 * TOTAL_BLANK_WEIGHT + RELATIVE_DEDENT_WITH_BLANK_PENALTY);
        let a = Score { effective_indent: 1, penalty: 0 };
        let b = Score { effective_indent: 0, penalty: 50 };
        assert!(score_cmp(&a, &b) > 0);
    }

    #[test]
    fn many_blanks_cap() {
        let mut lines: Vec<&str> = vec!["x\n"];
        lines.extend(std::iter::repeat_n("\n", 25));
        lines.push("y\n");
        let la: Vec<&[u8]> = lines.iter().map(|s| s.as_bytes()).collect();
        let ha: Vec<u32> = (0..la.len() as u32).collect();
        let s = Side { ha: &ha, lines: &la, rchg: vec![false; la.len() + 2] };
        let m = measure_split(&s, 13);
        assert_eq!((m.indent, m.pre_blank, m.pre_indent, m.post_blank, m.post_indent), (-1, 12, 0, 12, 0));
        let m = measure_split(&s, 22);
        assert_eq!((m.pre_blank, m.pre_indent), (MAX_BLANKS, 0));
    }
}
