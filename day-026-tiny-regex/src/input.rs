//! Reading characters out of UTF-8 text by byte position, and checking assertions.

use crate::ast::Look;
use crate::classes::is_word_char;

/// The character starting at byte `pos`, if any.
#[inline]
pub fn char_at(text: &str, pos: usize) -> Option<char> {
    text.get(pos..).and_then(|s| s.chars().next())
}

/// The character ending at byte `pos`, if any.
#[inline]
pub fn char_before(text: &str, pos: usize) -> Option<char> {
    text.get(..pos).and_then(|s| s.chars().next_back())
}

/// Whether a zero-width assertion holds at byte `pos`.
pub fn look_matches(look: Look, text: &str, pos: usize) -> bool {
    match look {
        Look::StartText => pos == 0,
        Look::EndText => pos == text.len(),
        Look::StartLine => pos == 0 || text.as_bytes()[pos - 1] == b'\n',
        Look::EndLine => pos == text.len() || text.as_bytes()[pos] == b'\n',
        Look::WordBoundary | Look::NotWordBoundary => {
            let before = char_before(text, pos).is_some_and(is_word_char);
            let after = char_at(text, pos).is_some_and(is_word_char);
            (before != after) == (look == Look::WordBoundary)
        }
    }
}

/// Capture slots as `(start, end)` pairs per group.
pub fn slots_to_groups(slots: &[Option<usize>]) -> Vec<Option<(usize, usize)>> {
    slots
        .chunks(2)
        .map(|pair| match (pair[0], pair[1]) {
            (Some(s), Some(e)) => Some((s, e)),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chars_by_byte_position() {
        let t = "aé☺";
        assert_eq!(char_at(t, 0), Some('a'));
        assert_eq!(char_at(t, 1), Some('é'));
        assert_eq!(char_at(t, 3), Some('☺'));
        assert_eq!(char_at(t, 6), None);
        assert_eq!(char_before(t, 6), Some('☺'));
        assert_eq!(char_before(t, 3), Some('é'));
        assert_eq!(char_before(t, 0), None);
    }

    #[test]
    fn assertions() {
        let t = "ab cd\nef";
        assert!(look_matches(Look::StartText, t, 0));
        assert!(!look_matches(Look::StartText, t, 6));
        assert!(look_matches(Look::EndText, t, t.len()));
        assert!(look_matches(Look::StartLine, t, 6));
        assert!(!look_matches(Look::StartLine, t, 5));
        assert!(look_matches(Look::EndLine, t, 5));
        assert!(look_matches(Look::EndLine, t, t.len()));
        assert!(!look_matches(Look::EndLine, t, 4));
        assert!(look_matches(Look::WordBoundary, t, 0));
        assert!(look_matches(Look::WordBoundary, t, 2));
        assert!(!look_matches(Look::WordBoundary, t, 1));
        assert!(look_matches(Look::NotWordBoundary, t, 1));
        assert!(!look_matches(Look::WordBoundary, "", 0));
    }

    #[test]
    fn groups_from_slots() {
        assert_eq!(
            slots_to_groups(&[Some(0), Some(3), None, None, Some(1), None]),
            vec![Some((0, 3)), None, None]
        );
    }
}
