//! MPS reader and writer. Reads free and fixed format, RANGES, every common
//! bound type, integer MARKER blocks, OBJSENSE and objective constants.

use crate::model::{Model, Sense, INF};
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub struct MpsError {
    pub line: usize,
    pub msg: String,
}

impl std::fmt::Display for MpsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Section {
    None,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    ObjSense,
    Done,
}

#[derive(Clone, Copy, PartialEq)]
enum RowKind {
    E,
    L,
    G,
}

/// Fields of a fixed-format data line (columns 2-3, 5-12, 15-22, 25-36, 40-47, 50-61).
fn fixed_fields(line: &str) -> Vec<String> {
    let spans = [(1, 3), (4, 12), (14, 22), (24, 36), (39, 47), (49, 61)];
    let bytes = line.as_bytes();
    let mut out = vec![];
    for &(a, b) in &spans {
        if a >= bytes.len() {
            break;
        }
        let e = b.min(bytes.len());
        out.push(String::from_utf8_lossy(&bytes[a..e]).trim().to_string());
    }
    while out.last().map(|s| s.is_empty()).unwrap_or(false) {
        out.pop();
    }
    out
}

fn num(s: &str, line: usize) -> Result<f64, MpsError> {
    let t = s.trim();
    let v = match t.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "1e+30" | "1e30" => INF,
        "-inf" | "-infinity" | "-1e+30" | "-1e30" => -INF,
        _ => t.parse::<f64>().map_err(|_| MpsError { line, msg: format!("bad number '{}'", t) })?,
    };
    Ok(if v >= 1e30 { INF } else if v <= -1e30 { -INF } else { v })
}

/// Parse an MPS file from text: free format first, then fixed columns
/// (whose names may contain spaces) if free format fails.
pub fn parse(text: &str) -> Result<Model, MpsError> {
    match parse_with(text, false) {
        Ok(m) => Ok(m),
        Err(e) => parse_with(text, true).map_err(|_| e),
    }
}

fn parse_with(text: &str, fixed: bool) -> Result<Model, MpsError> {
    let mut m = Model::new("");
    let mut section = Section::None;
    let mut obj_row: Option<String> = None;
    let mut free_rows: std::collections::HashSet<String> = Default::default();
    let mut row_index: HashMap<String, usize> = HashMap::new();
    let mut row_kind: Vec<RowKind> = vec![];
    let mut rhs: Vec<f64> = vec![];
    let mut range: Vec<Option<f64>> = vec![];
    let mut col_index: HashMap<String, usize> = HashMap::new();
    let mut in_int = false;
    let mut bounded: Vec<bool> = vec![];

    for (lineno0, raw) in text.lines().enumerate() {
        let line_no = lineno0 + 1;
        let line = raw.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() || line.starts_with('*') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            // section header
            let mut it = line.split_whitespace();
            let head = it.next().unwrap().to_ascii_uppercase();
            section = match head.as_str() {
                "NAME" => {
                    m.name = it.collect::<Vec<_>>().join(" ");
                    Section::None
                }
                "ROWS" => Section::Rows,
                "COLUMNS" => Section::Columns,
                "RHS" => Section::Rhs,
                "RANGES" => Section::Ranges,
                "BOUNDS" => Section::Bounds,
                "OBJSENSE" => {
                    if let Some(s) = it.next() {
                        m.sense = sense_word(s, line_no)?;
                        Section::None
                    } else {
                        Section::ObjSense
                    }
                }
                "OBJSENCE" => Section::ObjSense,
                "ENDATA" => Section::Done,
                _ => {
                    return Err(MpsError { line: line_no, msg: format!("unknown section '{}'", head) })
                }
            };
            if section == Section::Done {
                break;
            }
            continue;
        }
        let f: Vec<String> = if fixed {
            let mut g = fixed_fields(line);
            if matches!(section, Section::Columns | Section::Rhs | Section::Ranges) && !g.is_empty() {
                g.remove(0);
            }
            if section == Section::Rows {
                g.retain(|s| !s.is_empty());
            }
            g
        } else {
            line.split_whitespace().map(|s| s.to_string()).collect()
        };
        match section {
            Section::ObjSense => {
                m.sense = sense_word(&f[0], line_no)?;
            }
            Section::Rows => {
                if f.len() != 2 {
                    return Err(MpsError { line: line_no, msg: "row line needs a type and a name".into() });
                }
                let name = f[1].clone();
                let kind = match f[0].to_ascii_uppercase().as_str() {
                    "N" => {
                        if obj_row.is_none() {
                            obj_row = Some(name);
                        } else {
                            free_rows.insert(name);
                        }
                        continue;
                    }
                    "E" => RowKind::E,
                    "L" => RowKind::L,
                    "G" => RowKind::G,
                    t => return Err(MpsError { line: line_no, msg: format!("unknown row type '{}'", t) }),
                };
                row_index.insert(name.clone(), m.row_lo.len());
                m.row_names.push(name);
                m.row_lo.push(0.0);
                m.row_hi.push(0.0);
                row_kind.push(kind);
                rhs.push(0.0);
                range.push(None);
            }
            Section::Columns => {
                if line.contains("'MARKER'") {
                    if line.contains("'INTORG'") {
                        in_int = true;
                    } else if line.contains("'INTEND'") {
                        in_int = false;
                    }
                    continue;
                }
                if f.len() != 3 && f.len() != 5 {
                    return Err(MpsError { line: line_no, msg: "column line needs 3 or 5 fields".into() });
                }
                let cname = f[0].clone();
                let j = match col_index.get(&cname) {
                    Some(&j) => j,
                    None => {
                        let (lo, hi) = (0.0, INF);
                        let j = m.add_col(&cname, lo, hi, 0.0, in_int);
                        col_index.insert(cname, j);
                        bounded.push(false);
                        j
                    }
                };
                let mut k = 1;
                while k + 1 < f.len() {
                    let rname = &f[k];
                    let v = num(&f[k + 1], line_no)?;
                    if Some(rname) == obj_row.as_ref() {
                        m.cost[j] += v;
                    } else if let Some(&r) = row_index.get(rname) {
                        if v != 0.0 {
                            m.cols[j].push((r, v));
                        }
                    } else if !free_rows.contains(rname) {
                        return Err(MpsError { line: line_no, msg: format!("unknown row '{}'", rname) });
                    }
                    k += 2;
                }
            }
            Section::Rhs | Section::Ranges => {
                if !(2..=5).contains(&f.len()) {
                    return Err(MpsError { line: line_no, msg: "bad RHS or RANGES line".into() });
                }
                let start = if f.len() % 2 == 1 { 1 } else { 0 };
                let mut k = start;
                while k + 1 < f.len() {
                    let rname = &f[k];
                    let v = num(&f[k + 1], line_no)?;
                    if section == Section::Rhs && Some(rname) == obj_row.as_ref() {
                        m.offset = -v;
                    } else if let Some(&r) = row_index.get(rname) {
                        if section == Section::Rhs {
                            rhs[r] = v;
                        } else {
                            range[r] = Some(v);
                        }
                    } else if !free_rows.contains(rname) && Some(rname) != obj_row.as_ref() {
                        return Err(MpsError { line: line_no, msg: format!("unknown row '{}'", rname) });
                    }
                    k += 2;
                }
            }
            Section::Bounds => {
                let kind = f[0].to_ascii_uppercase();
                let needs_value = matches!(kind.as_str(), "UP" | "LO" | "FX" | "LI" | "UI");
                let (cname, val) = if needs_value {
                    match f.len() {
                        4 => (f[2].clone(), Some(num(&f[3], line_no)?)),
                        3 => (f[1].clone(), Some(num(&f[2], line_no)?)),
                        _ => return Err(MpsError { line: line_no, msg: "bad bound line".into() }),
                    }
                } else {
                    match f.len() {
                        4 => (f[2].clone(), Some(num(&f[3], line_no)?)),
                        3 => (f[2].clone(), None),
                        2 => (f[1].clone(), None),
                        _ => return Err(MpsError { line: line_no, msg: "bad bound line".into() }),
                    }
                };
                let j = *col_index
                    .get(&cname)
                    .ok_or(MpsError { line: line_no, msg: format!("unknown column '{}'", cname) })?;
                bounded[j] = true;
                let v = val.unwrap_or(0.0);
                match kind.as_str() {
                    "UP" | "UI" => {
                        m.col_hi[j] = v;
                        if v < 0.0 && m.col_lo[j] == 0.0 {
                            m.col_lo[j] = -INF;
                        }
                        if kind == "UI" {
                            m.integer[j] = true;
                        }
                    }
                    "LO" | "LI" => {
                        m.col_lo[j] = v;
                        if kind == "LI" {
                            m.integer[j] = true;
                        }
                    }
                    "FX" => {
                        m.col_lo[j] = v;
                        m.col_hi[j] = v;
                    }
                    "FR" => {
                        m.col_lo[j] = -INF;
                        m.col_hi[j] = INF;
                    }
                    "MI" => m.col_lo[j] = -INF,
                    "PL" => m.col_hi[j] = INF,
                    "BV" => {
                        m.col_lo[j] = 0.0;
                        m.col_hi[j] = 1.0;
                        m.integer[j] = true;
                    }
                    t => return Err(MpsError { line: line_no, msg: format!("unsupported bound type '{}'", t) }),
                }
            }
            Section::None | Section::Done => {
                return Err(MpsError { line: line_no, msg: "data outside a section".into() })
            }
        }
    }
    // integer columns from a MARKER block with no bounds at all are binary,
    // as in the original MPS convention (HiGHS and CPLEX read them the same way)
    for j in 0..m.num_cols() {
        if m.integer[j] && !bounded[j] {
            m.col_hi[j] = 1.0;
        }
    }
    if obj_row.is_none() && m.num_rows() == 0 && m.num_cols() == 0 {
        return Err(MpsError { line: 0, msg: "empty model".into() });
    }
    for r in 0..m.num_rows() {
        let b = rhs[r];
        let (lo, hi) = match row_kind[r] {
            RowKind::E => (b, b),
            RowKind::L => (-INF, b),
            RowKind::G => (b, INF),
        };
        let (lo, hi) = match range[r] {
            None => (lo, hi),
            Some(rv) => match row_kind[r] {
                RowKind::E => {
                    if rv >= 0.0 {
                        (b, b + rv)
                    } else {
                        (b + rv, b)
                    }
                }
                RowKind::L => (b - rv.abs(), b),
                RowKind::G => (b, b + rv.abs()),
            },
        };
        m.row_lo[r] = lo;
        m.row_hi[r] = hi;
    }
    for col in m.cols.iter_mut() {
        col.sort_by_key(|e| e.0);
        // merge duplicate entries
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(col.len());
        for &(r, v) in col.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == r => last.1 += v,
                _ => merged.push((r, v)),
            }
        }
        merged.retain(|e| e.1 != 0.0);
        *col = merged;
    }
    Ok(m)
}

fn sense_word(s: &str, line: usize) -> Result<Sense, MpsError> {
    match s.to_ascii_uppercase().as_str() {
        "MAX" | "MAXIMIZE" | "MAXIMISE" => Ok(Sense::Maximize),
        "MIN" | "MINIMIZE" | "MINIMISE" => Ok(Sense::Minimize),
        t => Err(MpsError { line, msg: format!("unknown objective sense '{}'", t) }),
    }
}

/// Read an MPS file from disk. `.gz` files are opened with `gzip -dc`.
pub fn read_file(path: &str) -> Result<Model, String> {
    let text = if path.ends_with(".gz") {
        let out = std::process::Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .output()
            .map_err(|e| format!("{}: {}", path, e))?;
        if !out.status.success() {
            return Err(format!("{}: gzip failed", path));
        }
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else {
        std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?
    };
    let mut m = parse(&text).map_err(|e| format!("{}: {}", path, e))?;
    if m.name.is_empty() {
        m.name = std::path::Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().split('.').next().unwrap_or("model").to_string())
            .unwrap_or_default();
    }
    Ok(m)
}

fn w(x: f64) -> String {
    if x == INF {
        "1e30".into()
    } else if x == -INF {
        "-1e30".into()
    } else {
        format!("{}", x)
    }
}

/// Write a model in free MPS format.
pub fn write(m: &Model) -> String {
    let mut s = String::new();
    let name = if m.name.is_empty() { "MODEL" } else { &m.name };
    writeln!(s, "NAME {}", name).unwrap();
    if m.sense == Sense::Maximize {
        writeln!(s, "OBJSENSE\n    MAX").unwrap();
    }
    writeln!(s, "ROWS\n N  OBJ").unwrap();
    let mut kinds = vec![];
    for r in 0..m.num_rows() {
        let (lo, hi) = (m.row_lo[r], m.row_hi[r]);
        let k = if lo == hi {
            "E"
        } else if lo == -INF {
            "L"
        } else {
            "G"
        };
        kinds.push(k);
        writeln!(s, " {}  {}", k, m.row_names[r]).unwrap();
    }
    writeln!(s, "COLUMNS").unwrap();
    let mut in_int = false;
    let mut marker = 0;
    for j in 0..m.num_cols() {
        if m.integer[j] != in_int {
            writeln!(
                s,
                "    MARKER{:04} 'MARKER' '{}'",
                marker,
                if m.integer[j] { "INTORG" } else { "INTEND" }
            )
            .unwrap();
            marker += 1;
            in_int = m.integer[j];
        }
        let cn = &m.col_names[j];
        if m.cost[j] != 0.0 || m.cols[j].is_empty() {
            writeln!(s, "    {} OBJ {}", cn, m.cost[j]).unwrap();
        }
        for &(r, v) in &m.cols[j] {
            writeln!(s, "    {} {} {}", cn, m.row_names[r], v).unwrap();
        }
    }
    if in_int {
        writeln!(s, "    MARKER{:04} 'MARKER' 'INTEND'", marker).unwrap();
    }
    writeln!(s, "RHS").unwrap();
    if m.offset != 0.0 {
        writeln!(s, "    RHS OBJ {}", -m.offset).unwrap();
    }
    for r in 0..m.num_rows() {
        let b = match kinds[r] {
            "E" | "G" => m.row_lo[r],
            _ => m.row_hi[r],
        };
        if b != 0.0 {
            writeln!(s, "    RHS {} {}", m.row_names[r], w(b)).unwrap();
        }
    }
    let ranged: Vec<usize> = (0..m.num_rows())
        .filter(|&r| kinds[r] == "G" && m.row_hi[r] < INF)
        .collect();
    if !ranged.is_empty() {
        writeln!(s, "RANGES").unwrap();
        for r in ranged {
            writeln!(s, "    RNG {} {}", m.row_names[r], m.row_hi[r] - m.row_lo[r]).unwrap();
        }
    }
    writeln!(s, "BOUNDS").unwrap();
    for j in 0..m.num_cols() {
        let (lo, hi, cn) = (m.col_lo[j], m.col_hi[j], &m.col_names[j]);
        if lo == hi {
            writeln!(s, " FX BND {} {}", cn, w(lo)).unwrap();
            continue;
        }
        if lo == -INF && hi == INF {
            writeln!(s, " FR BND {}", cn).unwrap();
            continue;
        }
        if lo == -INF {
            writeln!(s, " MI BND {}", cn).unwrap();
        } else if lo != 0.0 || hi < 0.0 {
            writeln!(s, " LO BND {} {}", cn, w(lo)).unwrap();
        }
        if hi < INF {
            writeln!(s, " UP BND {} {}", cn, w(hi)).unwrap();
        } else if m.integer[j] {
            writeln!(s, " PL BND {}", cn).unwrap();
        }
    }
    writeln!(s, "ENDATA").unwrap();
    s
}
