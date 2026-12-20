//! Reading and writing points and triangles: text (one record per line) or
//! raw little-endian binary when the file name ends in `.bin`.

use crate::predicates::P;
use std::io::{Read, Write};

fn read_all(path: &str) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    if path == "-" {
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
    } else {
        buf = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(buf)
}

/// Parses points from text: two numbers per line, blank lines and `#`
/// comments skipped.
pub fn parse_points(text: &str) -> Result<Vec<P>, String> {
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty());
        let x = it.next().and_then(|s| s.parse::<f64>().ok());
        let y = it.next().and_then(|s| s.parse::<f64>().ok());
        match (x, y) {
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() => out.push([x, y]),
            _ => return Err(format!("line {}: expected two finite numbers", ln + 1)),
        }
    }
    Ok(out)
}

pub fn read_points(path: &str) -> Result<Vec<P>, String> {
    let buf = read_all(path)?;
    if path.ends_with(".bin") {
        if buf.len() % 16 != 0 {
            return Err(format!("{path}: length is not a multiple of 16 bytes"));
        }
        return Ok(buf
            .chunks_exact(16)
            .map(|c| {
                [
                    f64::from_le_bytes(c[..8].try_into().unwrap()),
                    f64::from_le_bytes(c[8..].try_into().unwrap()),
                ]
            })
            .collect());
    }
    parse_points(std::str::from_utf8(&buf).map_err(|e| e.to_string())?)
}

pub fn read_triangles(path: &str) -> Result<Vec<[u32; 3]>, String> {
    let buf = read_all(path)?;
    if path.ends_with(".bin") {
        if buf.len() % 12 != 0 {
            return Err(format!("{path}: length is not a multiple of 12 bytes"));
        }
        return Ok(buf
            .chunks_exact(12)
            .map(|c| {
                let u = |k: usize| u32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap());
                [u(0), u(1), u(2)]
            })
            .collect());
    }
    let text = std::str::from_utf8(&buf).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: Vec<u32> = line
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if v.len() != 3 {
            return Err(format!("line {}: expected three vertex indices", ln + 1));
        }
        out.push([v[0], v[1], v[2]]);
    }
    Ok(out)
}

fn write_all(path: &str, bytes: &[u8]) -> Result<(), String> {
    if path == "-" {
        std::io::stdout()
            .write_all(bytes)
            .map_err(|e| e.to_string())
    } else {
        std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
    }
}

pub fn write_points(path: &str, pts: &[P]) -> Result<(), String> {
    if path.ends_with(".bin") {
        let mut b = Vec::with_capacity(16 * pts.len());
        for p in pts {
            b.extend_from_slice(&p[0].to_le_bytes());
            b.extend_from_slice(&p[1].to_le_bytes());
        }
        return write_all(path, &b);
    }
    let mut s = String::with_capacity(40 * pts.len());
    for p in pts {
        // `{:?}` prints the shortest decimal that reads back to the same double
        s.push_str(&format!("{:?} {:?}\n", p[0], p[1]));
    }
    write_all(path, s.as_bytes())
}

pub fn write_triangles(path: &str, tris: &[[u32; 3]]) -> Result<(), String> {
    if path.ends_with(".bin") {
        let mut b = Vec::with_capacity(12 * tris.len());
        for t in tris {
            for v in t {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        return write_all(path, &b);
    }
    let mut s = String::with_capacity(24 * tris.len());
    for t in tris {
        s.push_str(&format!("{} {} {}\n", t[0], t[1], t[2]));
    }
    write_all(path, s.as_bytes())
}
