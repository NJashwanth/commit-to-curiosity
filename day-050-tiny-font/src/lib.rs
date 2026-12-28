//! tiny-font: a TrueType parser and anti-aliased text rasterizer written
//! from scratch, with no font crates.
//!
//! The pipeline is: font file bytes -> tables -> glyph outline (points with
//! on/off-curve flags) -> quadratic Bezier segments -> flattened line
//! segments in pixel space -> exact signed-area coverage -> 8-bit pixels.

pub mod cli;
pub mod compare;
pub mod error;
pub mod font;
pub mod glyf;
pub mod image;
pub mod layout;
pub mod outline;
pub mod raster;
pub mod reader;
pub mod tables;

pub use error::{FontError, Result};
pub use font::Font;
pub use glyf::{Glyph, Point, Segment};
