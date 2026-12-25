use std::fmt;

/// Everything that can go wrong while reading a Zstandard stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The input ended before a structure was complete.
    Truncated(&'static str),
    /// A field holds a value the format does not allow.
    Corrupt(&'static str),
    /// The frame needs a dictionary that was not given, or a different one.
    Dictionary(&'static str),
    /// The content checksum did not match.
    Checksum { expected: u32, actual: u32 },
    /// The frame asks for more than the limits allow.
    TooLarge(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated(w) => write!(f, "truncated input: {w}"),
            Error::Corrupt(w) => write!(f, "corrupt input: {w}"),
            Error::Dictionary(w) => write!(f, "dictionary error: {w}"),
            Error::Checksum { expected, actual } => {
                write!(
                    f,
                    "checksum mismatch: frame says {expected:08x}, content hashes to {actual:08x}"
                )
            }
            Error::TooLarge(w) => write!(f, "too large: {w}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
