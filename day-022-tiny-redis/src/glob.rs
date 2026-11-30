//! Redis style glob matching for KEYS: `*`, `?`, `[abc]`, `[a-z]`, `[^x]`, `\x`.

pub fn glob_match(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    // Where to resume if a later part of the pattern fails after a `*`.
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        let mut advanced = false;
        if p < pattern.len() {
            match pattern[p] {
                b'*' => {
                    star = Some((p, t));
                    p += 1;
                    continue;
                }
                b'?' => {
                    p += 1;
                    t += 1;
                    advanced = true;
                }
                b'[' => match match_class(pattern, p, text[t]) {
                    Some((true, next)) => {
                        p = next;
                        t += 1;
                        advanced = true;
                    }
                    Some((false, _)) => {}
                    // No closing bracket: treat `[` as an ordinary character.
                    None if text[t] == b'[' => {
                        p += 1;
                        t += 1;
                        advanced = true;
                    }
                    None => {}
                },
                b'\\' if p + 1 < pattern.len() => {
                    if pattern[p + 1] == text[t] {
                        p += 2;
                        t += 1;
                        advanced = true;
                    }
                }
                c => {
                    if c == text[t] {
                        p += 1;
                        t += 1;
                        advanced = true;
                    }
                }
            }
        }
        if !advanced {
            match star {
                Some((sp, st)) => {
                    p = sp + 1;
                    t = st + 1;
                    star = Some((sp, st + 1));
                }
                None => return false,
            }
        }
    }
    while p < pattern.len() && pattern[p] == b'*' {
        p += 1;
    }
    p == pattern.len()
}

/// Matches `ch` against the class starting at `pattern[start] == b'['`.
/// Returns whether it matched and the index just past the closing bracket,
/// or `None` if the class is not terminated.
fn match_class(pattern: &[u8], start: usize, ch: u8) -> Option<(bool, usize)> {
    let mut i = start + 1;
    let negate = pattern.get(i) == Some(&b'^');
    if negate {
        i += 1;
    }
    let mut matched = false;
    loop {
        match *pattern.get(i)? {
            b']' => {
                i += 1;
                break;
            }
            b'\\' if i + 1 < pattern.len() => {
                matched |= pattern[i + 1] == ch;
                i += 2;
            }
            lo if pattern.get(i + 1) == Some(&b'-')
                && pattern.get(i + 2).is_some_and(|&c| c != b']') =>
            {
                let hi = pattern[i + 2];
                let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                matched |= (lo..=hi).contains(&ch);
                i += 3;
            }
            c => {
                matched |= c == ch;
                i += 1;
            }
        }
    }
    Some((matched != negate, i))
}

#[cfg(test)]
mod tests {
    use super::glob_match as m;

    #[test]
    fn literals_and_wildcards() {
        assert!(m(b"hello", b"hello"));
        assert!(!m(b"hello", b"hell"));
        assert!(!m(b"hell", b"hello"));
        assert!(m(b"*", b""));
        assert!(m(b"*", b"anything"));
        assert!(m(b"h*o", b"hello"));
        assert!(m(b"h*o", b"ho"));
        assert!(!m(b"h*o", b"hell"));
        assert!(m(b"*llo", b"hello"));
        assert!(m(b"he*", b"hello"));
        assert!(m(b"h?llo", b"hello"));
        assert!(!m(b"h?llo", b"hllo"));
        assert!(m(b"a*b*c", b"aXXbYYc"));
        assert!(m(b"**a", b"bba"));
        assert!(!m(b"a*b*c", b"aXXcYYb"));
    }

    #[test]
    fn star_backtracks() {
        assert!(m(b"*ab", b"aab"));
        assert!(m(b"*a*a*a", b"banana"));
        assert!(!m(b"*a*a*a*a", b"banana"));
    }

    #[test]
    fn classes() {
        assert!(m(b"h[ae]llo", b"hello"));
        assert!(m(b"h[ae]llo", b"hallo"));
        assert!(!m(b"h[ae]llo", b"hillo"));
        assert!(m(b"h[^e]llo", b"hallo"));
        assert!(!m(b"h[^e]llo", b"hello"));
        assert!(m(b"h[a-b]llo", b"hallo"));
        assert!(m(b"h[a-b]llo", b"hbllo"));
        assert!(!m(b"h[a-b]llo", b"hcllo"));
        assert!(m(b"[z-a]", b"m"));
        assert!(m(b"[a\\]]", b"]"));
        assert!(m(b"user:[0-9]*", b"user:42:name"));
        assert!(!m(b"user:[0-9]*", b"user:x"));
    }

    #[test]
    fn unterminated_class_is_literal() {
        assert!(m(b"a[b", b"a[b"));
        assert!(!m(b"a[b", b"ab"));
    }

    #[test]
    fn escapes() {
        assert!(m(b"h\\*llo", b"h*llo"));
        assert!(!m(b"h\\*llo", b"hello"));
        assert!(m(b"a\\?", b"a?"));
        assert!(!m(b"a\\?", b"ab"));
    }

    #[test]
    fn dot_is_not_special() {
        assert!(!m(b"a.c", b"abc"));
        assert!(m(b"a.c", b"a.c"));
    }
}
