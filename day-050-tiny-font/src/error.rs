//! The one error type every parser and renderer in the crate returns.

use std::fmt;

/// Everything that can go wrong while reading a font or drawing with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FontError {
    /// A read of `need` bytes at `offset` ran past the end of the data.
    Truncated { offset: usize, need: usize, len: usize },
    /// A required table is not in the table directory.
    MissingTable(&'static str),
    /// The data is present but makes no sense (bad version, bad index, loops).
    Invalid(String),
    /// The font is fine but does not support what was asked for.
    Unsupported(String),
    /// Reading or writing a file failed.
    Io(String),
    /// A command line was wrong.
    Usage(String),
}

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FontError::Truncated { offset, need, len } => write!(
                f,
                "truncated font: needed {need} bytes at offset {offset} but the data is {len} bytes"
            ),
            FontError::MissingTable(tag) => write!(f, "missing required table '{tag}'"),
            FontError::Invalid(msg) => write!(f, "invalid font: {msg}"),
            FontError::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            FontError::Io(msg) => write!(f, "i/o error: {msg}"),
            FontError::Usage(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for FontError {}

impl From<std::io::Error> for FontError {
    fn from(e: std::io::Error) -> Self {
        FontError::Io(e.to_string())
    }
}

/// Shorthand used throughout the crate.
pub type Result<T> = std::result::Result<T, FontError>;

/// Build an [`FontError::Invalid`] from anything printable.
pub fn invalid(msg: impl Into<String>) -> FontError {
    FontError::Invalid(msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_read_well() {
        let e = FontError::Truncated { offset: 10, need: 4, len: 12 };
        assert_eq!(
            e.to_string(),
            "truncated font: needed 4 bytes at offset 10 but the data is 12 bytes"
        );
        assert_eq!(FontError::MissingTable("glyf").to_string(), "missing required table 'glyf'");
        assert_eq!(invalid("bad").to_string(), "invalid font: bad");
        assert_eq!(FontError::Unsupported("x".into()).to_string(), "unsupported: x");
        assert_eq!(FontError::Usage("usage".into()).to_string(), "usage");
        let io: FontError = std::io::Error::new(std::io::ErrorKind::NotFound, "gone").into();
        assert_eq!(io.to_string(), "i/o error: gone");
    }
}
