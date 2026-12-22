//! A small text format for writing problems by hand, close to lp_solve's:
//!
//! ```text
//! max: 3x + 2y - 4z + 1;        # objective (min: or max:), constant allowed
//! cap: x + y + z <= 10;          # named row
//! 2 <= x - z <= 5;               # ranged row, named R2
//! x <= 4;  -1 <= z;              # one variable, no name: a bound
//! free w;  int x;  bin b;
//! ```
//! Variables are nonnegative unless a bound or `free` says otherwise.

use crate::model::{Model, Sense, INF};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Op(String),
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = vec![];
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '#' || (c == '/' && i + 1 < b.len() && b[i + 1] == '/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let st = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == '.') {
                i += 1;
            }
            if i < b.len() && (b[i] == 'e' || b[i] == 'E') {
                let save = i;
                i += 1;
                if i < b.len() && (b[i] == '+' || b[i] == '-') {
                    i += 1;
                }
                if i < b.len() && b[i].is_ascii_digit() {
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    i = save;
                }
            }
            let t: String = b[st..i].iter().collect();
            out.push(Tok::Num(t.parse().map_err(|_| format!("bad number '{}'", t))?));
        } else if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && (b[i].is_alphanumeric() || "_[].".contains(b[i])) {
                i += 1;
            }
            let t: String = b[st..i].iter().collect();
            if t.eq_ignore_ascii_case("inf") || t.eq_ignore_ascii_case("infinity") {
                out.push(Tok::Num(INF));
            } else {
                out.push(Tok::Id(t));
            }
        } else if "<>=".contains(c) {
            let mut op = c.to_string();
            if i + 1 < b.len() && b[i + 1] == '=' {
                op.push('=');
                i += 1;
            }
            let op = match op.as_str() {
                "<" | "=<" => "<=".to_string(),
                ">" | "=>" => ">=".to_string(),
                "==" => "=".to_string(),
                o => o.to_string(),
            };
            out.push(Tok::Op(op));
            i += 1;
        } else if "+-*:;,".contains(c) {
            out.push(Tok::Op(c.to_string()));
            i += 1;
        } else {
            return Err(format!("unexpected character '{}'", c));
        }
    }
    Ok(out)
}

/// A linear expression: terms by variable name, plus a constant.
#[derive(Default, Debug)]
struct Expr {
    terms: Vec<(String, f64)>,
    constant: f64,
}

fn parse_expr(t: &[Tok]) -> Result<Expr, String> {
    let mut e = Expr::default();
    let mut i = 0;
    if t.is_empty() {
        return Err("empty expression".into());
    }
    while i < t.len() {
        let mut sign = 1.0;
        while i < t.len() {
            match &t[i] {
                Tok::Op(o) if o == "+" => i += 1,
                Tok::Op(o) if o == "-" => {
                    sign = -sign;
                    i += 1
                }
                _ => break,
            }
        }
        let mut coef = sign;
        let mut had_num = false;
        if let Some(Tok::Num(v)) = t.get(i) {
            coef *= v;
            had_num = true;
            i += 1;
            if let Some(Tok::Op(o)) = t.get(i) {
                if o == "*" {
                    i += 1;
                }
            }
        }
        match t.get(i) {
            Some(Tok::Id(name)) => {
                e.terms.push((name.clone(), coef));
                i += 1;
            }
            _ if had_num => e.constant += coef,
            _ => return Err("expected a number or a variable".into()),
        }
    }
    Ok(e)
}

pub fn parse(text: &str) -> Result<Model, String> {
    let toks = lex(text)?;
    let mut m = Model::new("lp");
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut have_obj = false;
    let mut get = |m: &mut Model, name: &str| -> usize {
        if let Some(&j) = index.get(name) {
            return j;
        }
        let j = m.add_col(name, 0.0, INF, 0.0, false);
        index.insert(name.to_string(), j);
        j
    };
    for stmt in toks.split(|t| *t == Tok::Op(";".into())) {
        if stmt.is_empty() {
            continue;
        }
        // declarations
        if let Tok::Id(kw) = &stmt[0] {
            let kwl = kw.to_ascii_lowercase();
            if (kwl == "int" || kwl == "bin" || kwl == "free") && stmt.len() > 1 && !matches!(stmt[1], Tok::Op(_)) {
                for t in &stmt[1..] {
                    match t {
                        Tok::Id(n) => {
                            let j = get(&mut m, n);
                            match kwl.as_str() {
                                "int" => m.integer[j] = true,
                                "bin" => {
                                    m.integer[j] = true;
                                    m.col_lo[j] = 0.0;
                                    m.col_hi[j] = 1.0;
                                }
                                _ => {
                                    m.col_lo[j] = -INF;
                                    m.col_hi[j] = INF;
                                }
                            }
                        }
                        Tok::Op(o) if o == "," => {}
                        _ => return Err(format!("bad '{}' declaration", kwl)),
                    }
                }
                continue;
            }
        }
        // label
        let (label, body) = if stmt.len() >= 2 && stmt[1] == Tok::Op(":".into()) {
            match &stmt[0] {
                Tok::Id(l) => (Some(l.clone()), &stmt[2..]),
                _ => return Err("a label must be a name".into()),
            }
        } else {
            (None, stmt)
        };
        if let Some(l) = &label {
            let ll = l.to_ascii_lowercase();
            if ll == "max" || ll == "min" || ll == "maximize" || ll == "minimize" || ll == "maximise" || ll == "minimise" {
                if have_obj {
                    return Err("two objectives".into());
                }
                have_obj = true;
                m.sense = if ll.starts_with("max") { Sense::Maximize } else { Sense::Minimize };
                if body.is_empty() {
                    continue;
                }
                let e = parse_expr(body)?;
                for (n, c) in e.terms {
                    let j = get(&mut m, &n);
                    m.cost[j] += c;
                }
                m.offset += e.constant;
                continue;
            }
        }
        // relation
        let mut parts: Vec<&[Tok]> = vec![];
        let mut ops: Vec<String> = vec![];
        let mut start = 0;
        for (k, t) in body.iter().enumerate() {
            if let Tok::Op(o) = t {
                if o == "<=" || o == ">=" || o == "=" {
                    parts.push(&body[start..k]);
                    ops.push(o.clone());
                    start = k + 1;
                }
            }
        }
        parts.push(&body[start..]);
        if ops.is_empty() {
            return Err("a constraint needs <=, >= or =".into());
        }
        let exprs: Vec<Expr> = parts.iter().map(|p| parse_expr(p)).collect::<Result<_, _>>()?;
        let (terms, lo, hi) = if ops.len() == 1 {
            // lhs op rhs  ->  (lhs - rhs) op 0
            let mut terms = exprs[0].terms.clone();
            for (n, c) in &exprs[1].terms {
                terms.push((n.clone(), -c));
            }
            let k = exprs[1].constant - exprs[0].constant;
            match ops[0].as_str() {
                "<=" => (terms, -INF, k),
                ">=" => (terms, k, INF),
                _ => (terms, k, k),
            }
        } else if ops.len() == 2 && exprs[0].terms.is_empty() && exprs[2].terms.is_empty() {
            let k = exprs[1].constant;
            let (a, b) = (exprs[0].constant - k, exprs[2].constant - k);
            let terms = exprs[1].terms.clone();
            match (ops[0].as_str(), ops[1].as_str()) {
                ("<=", "<=") => (terms, a, b),
                (">=", ">=") => (terms, b, a),
                _ => return Err("a range must be written lo <= expr <= hi".into()),
            }
        } else {
            return Err("unsupported constraint shape".into());
        };
        // merge duplicate variables
        let mut merged: Vec<(String, f64)> = vec![];
        for (n, c) in terms {
            match merged.iter_mut().find(|(x, _)| *x == n) {
                Some(e) => e.1 += c,
                None => merged.push((n, c)),
            }
        }
        merged.retain(|e| e.1 != 0.0);
        if label.is_none() && merged.len() == 1 {
            // a bound
            let (n, c) = merged.pop().unwrap();
            let j = get(&mut m, &n);
            let (mut l, mut u) = (lo / c, hi / c);
            if c < 0.0 {
                std::mem::swap(&mut l, &mut u);
            }
            if l > -INF || lo == hi {
                m.col_lo[j] = l;
            }
            if u < INF || lo == hi {
                m.col_hi[j] = u;
            }
            continue;
        }
        let name = match label {
            Some(l) => l,
            None => format!("R{}", m.num_rows() + 1),
        };
        let entries: Vec<(usize, f64)> = merged.iter().map(|(n, c)| (get(&mut m, n), *c)).collect();
        m.add_row(&name, lo, hi, &entries);
    }
    if !have_obj {
        return Err("no objective (start with max: or min:)".into());
    }
    for col in m.cols.iter_mut() {
        col.sort_by_key(|e| e.0);
    }
    Ok(m)
}
