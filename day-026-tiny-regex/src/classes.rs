//! Character classes as sorted, non-overlapping ranges of Unicode scalar values.

use std::fmt;

/// The largest scalar value.
pub const MAX_CHAR: char = '\u{10FFFF}';

/// The scalar value after `c`, skipping the surrogate gap.
pub fn next_char(c: char) -> Option<char> {
    match c {
        '\u{D7FF}' => Some('\u{E000}'),
        MAX_CHAR => None,
        _ => char::from_u32(c as u32 + 1),
    }
}

/// The scalar value before `c`, skipping the surrogate gap.
pub fn prev_char(c: char) -> Option<char> {
    match c {
        '\u{E000}' => Some('\u{D7FF}'),
        '\0' => None,
        _ => char::from_u32(c as u32 - 1),
    }
}

/// A set of characters. Ranges are inclusive, sorted and never touch.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct CharClass {
    ranges: Vec<(char, char)>,
}

impl CharClass {
    /// Build a class from any ranges; they are sorted and merged.
    pub fn new(mut ranges: Vec<(char, char)>) -> CharClass {
        for r in ranges.iter_mut() {
            if r.0 > r.1 {
                *r = (r.1, r.0);
            }
        }
        ranges.sort_unstable();
        let mut out: Vec<(char, char)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            if let Some(last) = out.last_mut() {
                // merge overlapping or adjacent ranges
                if next_char(last.1).is_none_or(|n| lo <= n) {
                    if hi > last.1 {
                        last.1 = hi;
                    }
                    continue;
                }
            }
            out.push((lo, hi));
        }
        CharClass { ranges: out }
    }

    pub fn empty() -> CharClass {
        CharClass { ranges: vec![] }
    }

    pub fn single(c: char) -> CharClass {
        CharClass { ranges: vec![(c, c)] }
    }

    /// Every scalar value.
    pub fn any() -> CharClass {
        CharClass { ranges: vec![('\0', MAX_CHAR)] }
    }

    /// Everything except `\n`, which is what `.` matches by default.
    pub fn any_but_newline() -> CharClass {
        CharClass::single('\n').negate()
    }

    /// `\d`: ASCII digits.
    pub fn digit() -> CharClass {
        CharClass::new(vec![('0', '9')])
    }

    /// `\w`: ASCII letters, digits and underscore.
    pub fn word() -> CharClass {
        CharClass::new(vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')])
    }

    /// `\s`: ASCII whitespace (tab, newline, vertical tab, form feed, carriage return, space).
    pub fn space() -> CharClass {
        CharClass::new(vec![('\t', '\r'), (' ', ' ')])
    }

    /// POSIX classes usable inside brackets, like `[[:alpha:]]`.
    pub fn posix(name: &str) -> Option<CharClass> {
        let ranges = match name {
            "alnum" => vec![('0', '9'), ('A', 'Z'), ('a', 'z')],
            "alpha" => vec![('A', 'Z'), ('a', 'z')],
            "ascii" => vec![('\0', '\x7F')],
            "blank" => vec![('\t', '\t'), (' ', ' ')],
            "cntrl" => vec![('\0', '\x1F'), ('\x7F', '\x7F')],
            "digit" => vec![('0', '9')],
            "graph" => vec![('!', '~')],
            "lower" => vec![('a', 'z')],
            "print" => vec![(' ', '~')],
            "punct" => vec![('!', '/'), (':', '@'), ('[', '`'), ('{', '~')],
            "space" => vec![('\t', '\r'), (' ', ' ')],
            "upper" => vec![('A', 'Z')],
            "word" => vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')],
            "xdigit" => vec![('0', '9'), ('A', 'F'), ('a', 'f')],
            _ => return None,
        };
        Some(CharClass::new(ranges))
    }

    pub fn ranges(&self) -> &[(char, char)] {
        &self.ranges
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The single character in this class, if it holds exactly one.
    pub fn as_single(&self) -> Option<char> {
        match self.ranges.as_slice() {
            [(a, b)] if a == b => Some(*a),
            _ => None,
        }
    }

    /// Binary search for `c`.
    pub fn contains(&self, c: char) -> bool {
        contains_in(&self.ranges, c)
    }

    pub fn union(&self, other: &CharClass) -> CharClass {
        let mut all = self.ranges.clone();
        all.extend_from_slice(&other.ranges);
        CharClass::new(all)
    }

    /// The complement within all scalar values.
    pub fn negate(&self) -> CharClass {
        let mut out = Vec::with_capacity(self.ranges.len() + 1);
        let mut next = Some('\0');
        for &(lo, hi) in &self.ranges {
            if let Some(start) = next {
                if start < lo {
                    out.push((start, prev_char(lo).unwrap()));
                }
            }
            next = next_char(hi);
        }
        if let Some(start) = next {
            out.push((start, MAX_CHAR));
        }
        CharClass { ranges: out }
    }

    /// Add the simple upper and lower case forms of every character.
    pub fn case_fold(&self) -> CharClass {
        let mut extra = Vec::new();
        for &(lo, hi) in &self.ranges {
            // ASCII is by far the common case; do it with arithmetic.
            let alo = lo.max('A');
            let ahi = hi.min('z');
            if alo <= ahi {
                for c in (alo as u8)..=(ahi as u8) {
                    let c = c as char;
                    if c.is_ascii_alphabetic() {
                        let o = if c.is_ascii_lowercase() {
                            c.to_ascii_uppercase()
                        } else {
                            c.to_ascii_lowercase()
                        };
                        extra.push((o, o));
                    }
                }
            }
            if hi as u32 >= 0x80 {
                let start = (lo as u32).max(0x80);
                for u in start..=(hi as u32) {
                    if let Some(c) = char::from_u32(u) {
                        for o in simple_variants(c) {
                            extra.push((o, o));
                        }
                    }
                }
            }
        }
        if extra.is_empty() {
            return self.clone();
        }
        extra.extend_from_slice(&self.ranges);
        CharClass::new(extra)
    }
}

/// Binary search over sorted, disjoint ranges.
pub fn contains_in(ranges: &[(char, char)], c: char) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn simple_variants(c: char) -> Vec<char> {
    let mut v = Vec::new();
    let mut lower = c.to_lowercase();
    if let (Some(l), None) = (lower.next(), lower.next()) {
        if l != c {
            v.push(l);
        }
    }
    let mut upper = c.to_uppercase();
    if let (Some(u), None) = (upper.next(), upper.next()) {
        if u != c {
            v.push(u);
        }
    }
    v
}

/// Whether `c` counts as a word character for `\b`.
pub fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn show(c: char) -> String {
    match c {
        '\n' => "\\n".into(),
        '\t' => "\\t".into(),
        '\r' => "\\r".into(),
        '\0' => "\\0".into(),
        '\u{B}' => "\\v".into(),
        '\u{C}' => "\\f".into(),
        ' ' => "' '".into(),
        MAX_CHAR => "\\u{10FFFF}".into(),
        c if c.is_control() || (c as u32) > 0x7E => format!("\\u{{{:X}}}", c as u32),
        c => c.to_string(),
    }
}

impl fmt::Display for CharClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == CharClass::any() {
            return write!(f, "[any]");
        }
        if *self == CharClass::any_but_newline() {
            return write!(f, "[^\\n]");
        }
        write!(f, "[")?;
        for &(lo, hi) in &self.ranges {
            if lo == hi {
                write!(f, "{}", show(lo))?;
            } else {
                write!(f, "{}-{}", show(lo), show(hi))?;
            }
        }
        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_sorts_and_merges() {
        let c = CharClass::new(vec![('m', 'p'), ('a', 'c'), ('d', 'f'), ('n', 'z'), ('5', '1')]);
        assert_eq!(c.ranges(), &[('1', '5'), ('a', 'f'), ('m', 'z')]);
    }

    #[test]
    fn contains_uses_ranges() {
        let c = CharClass::word();
        for ch in ['a', 'Z', '0', '_'] {
            assert!(c.contains(ch), "{ch}");
        }
        for ch in [' ', '-', 'é', '\n'] {
            assert!(!c.contains(ch), "{ch}");
        }
        assert!(!CharClass::empty().contains('a'));
    }

    #[test]
    fn negate_round_trips_and_skips_surrogates() {
        let c = CharClass::new(vec![('b', 'd'), ('x', 'x')]);
        let n = c.negate();
        assert!(n.contains('a') && n.contains('e') && !n.contains('c') && !n.contains('x'));
        assert_eq!(n.negate(), c);
        assert_eq!(CharClass::any().negate(), CharClass::empty());
        assert_eq!(CharClass::empty().negate(), CharClass::any());
        let around = CharClass::new(vec![('\u{E000}', MAX_CHAR)]).negate();
        assert_eq!(around.ranges(), &[('\0', '\u{D7FF}')]);
        let below = CharClass::new(vec![('\0', '\u{D7FF}')]).negate();
        assert_eq!(below.ranges(), &[('\u{E000}', MAX_CHAR)]);
    }

    #[test]
    fn any_but_newline_excludes_only_newline() {
        let d = CharClass::any_but_newline();
        assert!(!d.contains('\n'));
        assert!(d.contains('a') && d.contains('\r') && d.contains(MAX_CHAR));
    }

    #[test]
    fn next_and_prev_handle_edges() {
        assert_eq!(next_char('\u{D7FF}'), Some('\u{E000}'));
        assert_eq!(prev_char('\u{E000}'), Some('\u{D7FF}'));
        assert_eq!(next_char(MAX_CHAR), None);
        assert_eq!(prev_char('\0'), None);
        assert_eq!(next_char('a'), Some('b'));
    }

    #[test]
    fn case_fold_ascii_and_unicode() {
        let c = CharClass::new(vec![('a', 'c')]).case_fold();
        assert_eq!(c.ranges(), &[('A', 'C'), ('a', 'c')]);
        let e = CharClass::single('é').case_fold();
        assert!(e.contains('É'));
        let sigma = CharClass::single('Σ').case_fold();
        assert!(sigma.contains('σ'));
        let digits = CharClass::digit();
        assert_eq!(digits.case_fold(), digits);
    }

    #[test]
    fn posix_classes() {
        assert!(CharClass::posix("alpha").unwrap().contains('q'));
        assert!(CharClass::posix("xdigit").unwrap().contains('F'));
        assert!(CharClass::posix("punct").unwrap().contains('!'));
        for name in [
            "alnum", "ascii", "blank", "cntrl", "digit", "graph", "lower", "print", "space",
            "upper", "word",
        ] {
            assert!(CharClass::posix(name).is_some(), "{name}");
        }
        assert!(CharClass::posix("nope").is_none());
    }

    #[test]
    fn display_is_readable() {
        assert_eq!(CharClass::digit().to_string(), "[0-9]");
        assert_eq!(CharClass::any().to_string(), "[any]");
        assert_eq!(CharClass::any_but_newline().to_string(), "[^\\n]");
        assert_eq!(CharClass::space().to_string(), "[\\t-\\r' ']");
        assert_eq!(CharClass::single('é').to_string(), "[\\u{E9}]");
        assert_eq!(CharClass::new(vec![('\0', '\0')]).to_string(), "[\\0]");
        assert_eq!(CharClass::single('\u{B}').to_string(), "[\\v]");
        assert_eq!(CharClass::single('\u{C}').to_string(), "[\\f]");
        assert_eq!(CharClass::new(vec![('a', MAX_CHAR)]).to_string(), "[a-\\u{10FFFF}]");
    }

    #[test]
    fn single_and_union() {
        assert_eq!(CharClass::single('x').as_single(), Some('x'));
        assert_eq!(CharClass::digit().as_single(), None);
        let u = CharClass::single('a').union(&CharClass::single('b'));
        assert_eq!(u.ranges(), &[('a', 'b')]);
        assert!(!u.is_empty());
        assert!(is_word_char('_') && !is_word_char('-'));
    }
}
