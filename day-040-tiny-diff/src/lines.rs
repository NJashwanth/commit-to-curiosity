//! Splitting text into lines and giving equal lines the same class number.

use std::collections::HashMap;

/// How whitespace takes part in comparing two lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Whitespace {
    /// Lines must match byte for byte, newline included.
    #[default]
    Exact,
    /// `-w`: ignore all whitespace.
    IgnoreAll,
    /// `-b`: runs of whitespace compare equal to one space, and trailing
    /// whitespace is ignored.
    IgnoreChange,
    /// `--ignore-space-at-eol`.
    IgnoreAtEol,
}

/// git's `isspace`: space, tab, newline and carriage return.
pub fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

/// Split into lines. Every line keeps its newline; only the last line may
/// lack one.
pub fn split_lines(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, &c) in data.iter().enumerate() {
        if c == b'\n' {
            out.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        out.push(&data[start..]);
    }
    out
}

/// The bytes that decide whether two lines are equal under `ws`.
pub fn normalize(line: &[u8], ws: Whitespace) -> Vec<u8> {
    match ws {
        Whitespace::Exact => line.to_vec(),
        Whitespace::IgnoreAll => line.iter().copied().filter(|&c| !is_space(c)).collect(),
        Whitespace::IgnoreChange => {
            let mut out = Vec::with_capacity(line.len());
            let mut pending = false;
            for &c in line {
                if is_space(c) {
                    pending = true;
                } else {
                    if pending && !out.is_empty() {
                        out.push(b' ');
                    } else if pending {
                        // leading whitespace still counts as one space
                        out.push(b' ');
                    }
                    pending = false;
                    out.push(c);
                }
            }
            out
        }
        Whitespace::IgnoreAtEol => {
            let mut end = line.len();
            while end > 0 && is_space(line[end - 1]) {
                end -= 1;
            }
            line[..end].to_vec()
        }
    }
}

/// Both files as class numbers. Classes are numbered in order of first
/// appearance, file A first, just as xdiff's classifier does, because the
/// histogram algorithm hashes these numbers and so its tie-breaks depend on
/// them.
#[derive(Clone, Debug, Default)]
pub struct Classified {
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub classes: usize,
}

pub fn classify(a: &[&[u8]], b: &[&[u8]], ws: Whitespace) -> Classified {
    let mut map: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut id = |line: &[u8], map: &mut HashMap<Vec<u8>, u32>| -> u32 {
        let key = normalize(line, ws);
        let next = map.len() as u32;
        *map.entry(key).or_insert(next)
    };
    let ca: Vec<u32> = a.iter().map(|l| id(l, &mut map)).collect();
    let cb: Vec<u32> = b.iter().map(|l| id(l, &mut map)).collect();
    Classified { a: ca, b: cb, classes: map.len() }
}

/// Turn arbitrary class numbers into dense ones numbered by first
/// appearance (A then B). Used when an algorithm works on a sub-range as if
/// it were a fresh pair of files.
pub fn renumber(a: &[u32], b: &[u32]) -> Classified {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut f = |x: u32| {
        let n = map.len() as u32;
        *map.entry(x).or_insert(n)
    };
    let ca: Vec<u32> = a.iter().map(|&x| f(x)).collect();
    let cb: Vec<u32> = b.iter().map(|&x| f(x)).collect();
    Classified { a: ca, b: cb, classes: map.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_keeps_newlines() {
        assert_eq!(split_lines(b""), Vec::<&[u8]>::new());
        assert_eq!(split_lines(b"a\nb\n"), vec![&b"a\n"[..], b"b\n"]);
        assert_eq!(split_lines(b"a\nb"), vec![&b"a\n"[..], b"b"]);
        assert_eq!(split_lines(b"\n\n"), vec![&b"\n"[..], b"\n"]);
    }

    #[test]
    fn classes_in_order_of_first_appearance() {
        let a = split_lines(b"x\ny\nx\n");
        let b = split_lines(b"z\ny\nx");
        let c = classify(&a, &b, Whitespace::Exact);
        assert_eq!(c.a, vec![0, 1, 0]);
        // "x" without a newline is a different line
        assert_eq!(c.b, vec![2, 1, 3]);
        assert_eq!(c.classes, 4);
        let r = renumber(&[7, 3, 7], &[3, 9]);
        assert_eq!((r.a, r.b, r.classes), (vec![0, 1, 0], vec![1, 2], 3));
    }

    #[test]
    fn whitespace_modes() {
        assert_eq!(normalize(b" a \t b \n", Whitespace::IgnoreAll), b"ab");
        assert_eq!(normalize(b"  a \t b \n", Whitespace::IgnoreChange), b" a b");
        assert_eq!(normalize(b"a  b \t\r\n", Whitespace::IgnoreAtEol), b"a  b");
        assert_eq!(normalize(b"a b\n", Whitespace::Exact), b"a b\n");
        let a = split_lines(b"if (x)  {\n");
        let b = split_lines(b"if (x) {");
        assert_ne!(classify(&a, &b, Whitespace::Exact).b[0], 0);
        assert_eq!(classify(&a, &b, Whitespace::IgnoreChange).b[0], 0);
        assert_eq!(classify(&a, &b, Whitespace::IgnoreAll).b[0], 0);
    }
}
