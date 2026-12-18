//! Unified diff output, hunk for hunk the way git prints it.

use crate::diff::{Change, Diff};

/// git's default function-name rule (xemit.c def_ff): a line that starts
/// with a letter, `_` or `$` is a "function" line; the first 80 bytes,
/// minus trailing whitespace, go after the hunk header.
pub fn def_ff(line: &[u8]) -> Option<&[u8]> {
    let &c = line.first()?;
    if !(c.is_ascii_alphabetic() || c == b'_' || c == b'$') {
        return None;
    }
    let mut len = line.len().min(80);
    while len > 0 && crate::lines::is_space(line[len - 1]) {
        len -= 1;
    }
    // git then drops a UTF-8 character that the 80-byte cut left incomplete
    // (after the whitespace trim, so a space before it stays).
    let mut start = len;
    while start > 0 && len - start < 3 && line[start - 1] & 0xC0 == 0x80 {
        start -= 1;
    }
    if start > 0 {
        let lead = line[start - 1];
        let need = match lead {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => 0,
        };
        if need > 0 && len - (start - 1) < need {
            len = start - 1;
        }
    }
    Some(&line[..len])
}

/// Group changes into hunks: changes closer than 2 * context lines share a hunk.
pub fn hunks(changes: &[Change], context: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < changes.len() {
        let mut j = i;
        while j + 1 < changes.len() {
            let gap = changes[j + 1].i1 - (changes[j].i1 + changes[j].del);
            if gap > 2 * context {
                break;
            }
            j += 1;
        }
        out.push((i, j));
        i = j + 1;
    }
    out
}

fn range(start: usize, count: usize) -> String {
    let s = if count > 0 { start + 1 } else { start };
    if count == 1 { format!("{s}") } else { format!("{s},{count}") }
}

fn emit(out: &mut Vec<u8>, prefix: u8, line: &[u8]) {
    out.push(prefix);
    out.extend_from_slice(line);
    if line.last() != Some(&b'\n') {
        out.extend_from_slice(b"\n\\ No newline at end of file\n");
    }
}

/// Just the hunks (everything from the first `@@`), as git prints them.
pub fn format(d: &Diff, context: usize, funcnames: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let (n1, n2) = (d.a.len(), d.b.len());
    let mut func: Vec<u8> = Vec::new();
    let mut funclineprev: i64 = -1;
    for (first, last) in hunks(&d.changes, context) {
        let xch = d.changes[first];
        let xche = d.changes[last];
        let s1 = xch.i1.saturating_sub(context);
        let mut s2 = xch.i2.saturating_sub(context);
        let lctx = context.min(n1 - (xche.i1 + xche.del)).min(n2 - (xche.i2 + xche.ins));
        let e1 = xche.i1 + xche.del + lctx;
        let e2 = xche.i2 + xche.ins + lctx;

        if funcnames {
            // search upward from the line above the hunk, but not past
            // where the previous hunk's search started
            let start = s1 as i64 - 1;
            let mut l = start;
            while l != funclineprev && l >= 0 {
                if let Some(f) = def_ff(d.a[l as usize]) {
                    func = f.to_vec();
                    break;
                }
                l -= 1;
            }
            funclineprev = start;
        }
        out.extend_from_slice(format!("@@ -{} +{} @@", range(s1, e1 - s1), range(s2, e2 - s2)).as_bytes());
        if funcnames && !func.is_empty() {
            out.push(b' ');
            out.extend_from_slice(&func);
        }
        out.push(b'\n');

        while s2 < xch.i2 {
            emit(&mut out, b' ', d.b[s2]);
            s2 += 1;
        }
        let (mut p1, mut p2) = (xch.i1, xch.i2);
        for c in &d.changes[first..=last] {
            while p1 < c.i1 && p2 < c.i2 {
                emit(&mut out, b' ', d.b[p2]);
                p1 += 1;
                p2 += 1;
            }
            for k in c.i1..c.i1 + c.del {
                emit(&mut out, b'-', d.a[k]);
            }
            for k in c.i2..c.i2 + c.ins {
                emit(&mut out, b'+', d.b[k]);
            }
            p1 = c.i1 + c.del;
            p2 = c.i2 + c.ins;
        }
        for k in xche.i2 + xche.ins..e2 {
            emit(&mut out, b' ', d.b[k]);
        }
    }
    out
}

/// A complete patch with `---`/`+++` file headers.
pub fn patch(d: &Diff, name_a: &str, name_b: &str, context: usize) -> Vec<u8> {
    if d.changes.is_empty() {
        return Vec::new();
    }
    let mut out = format!("--- {name_a}\n+++ {name_b}\n").into_bytes();
    out.extend(format(d, context, true));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::{Options, diff};

    fn show(a: &str, b: &str, ctx: usize) -> String {
        let d = diff(a.as_bytes(), b.as_bytes(), &Options::default());
        String::from_utf8(format(&d, ctx, true)).unwrap()
    }

    #[test]
    fn function_names_cut_on_a_character_boundary() {
        let line = |head: &str| format!("{head}tail\n").into_bytes();
        let two = line(&format!("g{}\u{e9}", "y".repeat(78)));
        assert_eq!(def_ff(&two).unwrap().len(), 79);
        let three = line(&format!("g{}\u{20ac}", "y".repeat(77)));
        assert_eq!(def_ff(&three).unwrap().len(), 78);
        let spaced = line(&format!("f{} \u{e9}", "x".repeat(77)));
        assert_eq!(def_ff(&spaced).unwrap(), format!("f{} ", "x".repeat(77)).as_bytes());
        let whole = line(&format!("h{}\u{e9}", "y".repeat(77)));
        assert_eq!(def_ff(&whole).unwrap().len(), 80);
        assert_eq!(def_ff(b"  indented"), None);
    }

    #[test]
    fn simple_hunk() {
        let out = show("a\nb\nc\nd\ne\n", "a\nb\nC\nd\ne\n", 1);
        assert_eq!(out, "@@ -2,3 +2,3 @@ a\n b\n-c\n+C\n d\n");
    }

    #[test]
    fn empty_sides_and_no_newline() {
        assert_eq!(show("", "x\ny\n", 3), "@@ -0,0 +1,2 @@\n+x\n+y\n");
        assert_eq!(show("x\n", "", 3), "@@ -1 +0,0 @@\n-x\n");
        assert_eq!(show("a\nb", "a\nb\n", 3), "@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n+b\n");
        assert_eq!(show("same\n", "same\n", 3), "");
    }

    #[test]
    fn hunks_merge_when_close() {
        let a: String = (0..20).map(|i| format!("line {i}\n")).collect();
        let b: String = (0..20).map(|i| if [3, 9, 17].contains(&i) { format!("new {i}\n") } else { format!("line {i}\n") }).collect();
        let out = show(&a, &b, 3);
        // 3 and 9 are 5 lines apart (<= 6): one hunk; 17 is its own
        assert_eq!(out.matches("@@ -").count(), 2);
        assert!(out.starts_with("@@ -1,13 +1,13 @@\n"), "{out}");
    }

    #[test]
    fn funcname_search_and_cache() {
        let mut a = String::from("fn one() {\n");
        for i in 0..10 {
            a += &format!("    {i}\n");
        }
        a += "}\n";
        for i in 10..20 {
            a += &format!("    {i}\n");
        }
        let b = a.replace("    2\n", "    two\n").replace("    15\n", "    fifteen\n");
        let out = show(&a, &b, 1);
        let headers: Vec<&str> = out.lines().filter(|l| l.starts_with("@@")).collect();
        // second hunk's search stops where the first started, so the name
        // found the first time is kept
        assert_eq!(headers, vec!["@@ -3,3 +3,3 @@ fn one() {", "@@ -17,3 +17,3 @@ fn one() {"]);
        assert_eq!(def_ff(b"  indented\n"), None);
        assert_eq!(def_ff(b"$x  \n"), Some(&b"$x"[..]));
        let long = [b'a'; 100];
        assert_eq!(def_ff(&long).unwrap().len(), 80);
        assert_eq!(def_ff(b""), None);
    }

    #[test]
    fn patch_headers() {
        let d = diff(b"a\n", b"b\n", &Options::default());
        let p = String::from_utf8(patch(&d, "a/f", "b/f", 3)).unwrap();
        assert_eq!(p, "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n");
        let same = diff(b"a\n", b"a\n", &Options::default());
        assert!(patch(&same, "a", "b", 3).is_empty());
    }
}
