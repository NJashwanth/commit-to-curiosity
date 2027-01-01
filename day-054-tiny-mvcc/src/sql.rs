//! A small SQL layer, just big enough to run PostgreSQL's isolation test
//! specs unchanged on top of the key-value engine.
//!
//! It understands `CREATE TABLE` with primary keys, `INSERT ... VALUES`,
//! `UPDATE ... SET`, `DELETE`, `SELECT` with `*`, columns, `count(*)` and
//! `SUM`, `WHERE` with `AND`/`OR`/`NOT`, comparisons, `IS [NOT] NULL`,
//! `IN (...)`, arithmetic and scalar subqueries, `ORDER BY`, and
//! `BEGIN ISOLATION LEVEL ... [READ ONLY] [DEFERRABLE]` / `COMMIT` /
//! `ROLLBACK`.
//!
//! Rows are stored under `table/<encoded primary key>` (or a hidden row id for
//! tables without one). Each statement reads the way PostgreSQL's planner
//! would for these tiny tables: an equality (or `IN`) on the first primary key
//! column becomes an index scan (a gap lock on the index, key locks on the
//! rows it returns, and only the matching rows' versions examined); anything
//! else is a sequential scan (a predicate lock on the whole table, and every
//! version examined).

use crate::storage::{prefix_end, KeyRange};
use crate::txn::{Db, Error as TxnError, IsolationLevel, Txn, TxnOptions};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// A SQL value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    /// A decimal: `v / 10^scale`.
    Num { v: i128, scale: u32 },
    Text(String),
    /// `YYYY-MM-DD`.
    Date(String),
    /// `YYYY-MM-DD HH:MM[:SS]`.
    Timestamp(String),
}

impl Value {
    fn as_num(&self) -> Option<(i128, u32)> {
        match self {
            Value::Int(i) => Some((*i as i128, 0)),
            Value::Num { v, scale } => Some((*v, *scale)),
            _ => None,
        }
    }

    /// The text PostgreSQL prints (DateStyle "Postgres, MDY").
    pub fn render(&self) -> String {
        match self {
            Value::Null => String::new(),
            Value::Bool(b) => (if *b { "t" } else { "f" }).to_string(),
            Value::Int(i) => i.to_string(),
            Value::Num { v, scale } => render_num(*v, *scale),
            Value::Text(s) | Value::Timestamp(s) => s.clone(),
            Value::Date(d) => {
                let p: Vec<&str> = d.split('-').collect();
                if p.len() == 3 {
                    format!("{}-{}-{}", p[1], p[2], p[0])
                } else {
                    d.clone()
                }
            }
        }
    }
}

fn render_num(v: i128, scale: u32) -> String {
    if scale == 0 {
        return v.to_string();
    }
    let p = 10i128.pow(scale);
    let sign = if v < 0 { "-" } else { "" };
    let a = v.abs();
    format!("{sign}{}.{:0width$}", a / p, a % p, width = scale as usize)
}

fn rescale(v: i128, from: u32, to: u32) -> i128 {
    if to >= from {
        v * 10i128.pow(to - from)
    } else {
        let p = 10i128.pow(from - to);
        let half = p / 2;
        if v >= 0 {
            (v + half) / p
        } else {
            (v - half) / p
        }
    }
}

fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Null, _) | (_, Value::Null) => None,
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        (Value::Text(x), Value::Text(y)) => Some(x.cmp(y)),
        (Value::Date(x), Value::Date(y)) | (Value::Timestamp(x), Value::Timestamp(y)) => Some(x.cmp(y)),
        (Value::Date(x), Value::Text(y)) | (Value::Timestamp(x), Value::Text(y)) => Some(x.as_str().cmp(y)),
        (Value::Text(x), Value::Date(y)) | (Value::Text(x), Value::Timestamp(y)) => Some(x.as_str().cmp(y)),
        (Value::Date(x), Value::Timestamp(y)) => Some(format!("{x} 00:00").cmp(y)),
        (Value::Timestamp(x), Value::Date(y)) => Some(x.cmp(&format!("{y} 00:00"))),
        _ => {
            let (x, sx) = a.as_num()?;
            let (y, sy) = b.as_num()?;
            let s = sx.max(sy);
            Some(rescale(x, sx, s).cmp(&rescale(y, sy, s)))
        }
    }
}

/// Column types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    Int,
    Numeric(Option<u32>),
    Text,
    Date,
    Timestamp,
    Bool,
}

impl Type {
    fn coerce(self, v: Value) -> Result<Value, String> {
        Ok(match (self, v) {
            (_, Value::Null) => Value::Null,
            (Type::Int, Value::Int(i)) => Value::Int(i),
            (Type::Int, Value::Num { v, scale }) => Value::Int(rescale(v, scale, 0) as i64),
            (Type::Numeric(s), v @ (Value::Int(_) | Value::Num { .. })) => {
                let (x, sx) = v.as_num().unwrap();
                match s {
                    Some(s) => Value::Num { v: rescale(x, sx, s), scale: s },
                    None => Value::Num { v: x, scale: sx },
                }
            }
            (Type::Text, Value::Text(s)) => Value::Text(s),
            (Type::Date, Value::Date(s) | Value::Text(s)) => Value::Date(s),
            (Type::Timestamp, Value::Timestamp(s) | Value::Text(s)) => Value::Timestamp(s),
            (Type::Timestamp, Value::Date(s)) => Value::Timestamp(format!("{s} 00:00")),
            (Type::Bool, Value::Bool(b)) => Value::Bool(b),
            (Type::Bool, Value::Text(s)) if s == "t" || s == "true" => Value::Bool(true),
            (Type::Bool, Value::Text(s)) if s == "f" || s == "false" => Value::Bool(false),
            (t, v) => return Err(format!("cannot store {v:?} in a {t:?} column")),
        })
    }
}

// ---------------------------------------------------------------- lexer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(String),
    Str(String),
    Sym(&'static str),
}

fn lex(sql: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = sql.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '-' && c.get(i + 1) == Some(&'-') {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let s = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Ident(c[s..i].iter().collect::<String>().to_ascii_lowercase()));
        } else if ch == '"' {
            let s = i + 1;
            i += 1;
            while i < c.len() && c[i] != '"' {
                i += 1;
            }
            out.push(Tok::Ident(c[s..i].iter().collect()));
            i += 1;
        } else if ch.is_ascii_digit() {
            let s = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            out.push(Tok::Num(c[s..i].iter().collect()));
        } else if ch == '\'' {
            let mut s = String::new();
            i += 1;
            loop {
                match c.get(i) {
                    None => return Err("unterminated string".into()),
                    Some('\'') if c.get(i + 1) == Some(&'\'') => {
                        s.push('\'');
                        i += 2;
                    }
                    Some('\'') => {
                        i += 1;
                        break;
                    }
                    Some(&x) => {
                        s.push(x);
                        i += 1;
                    }
                }
            }
            out.push(Tok::Str(s));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let sym = match two.as_str() {
                "<=" => Some("<="),
                ">=" => Some(">="),
                "<>" => Some("<>"),
                "!=" => Some("<>"),
                _ => None,
            };
            if let Some(s) = sym {
                out.push(Tok::Sym(s));
                i += 2;
                continue;
            }
            let s = match ch {
                '(' => "(",
                ')' => ")",
                ',' => ",",
                ';' => ";",
                '*' => "*",
                '=' => "=",
                '<' => "<",
                '>' => ">",
                '+' => "+",
                '-' => "-",
                '.' => ".",
                _ => return Err(format!("syntax error at or near \"{ch}\"")),
            };
            out.push(Tok::Sym(s));
            i += 1;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- AST

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Add,
    Sub,
}

#[derive(Clone, Debug, PartialEq)]
enum Expr {
    Lit(Value),
    Col(String),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    IsNull(Box<Expr>, bool),
    In(Box<Expr>, Vec<Expr>),
    Sub(Box<Select>),
    Count,
    Sum(Box<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
enum Item {
    Star,
    Expr(Expr, String),
}

#[derive(Clone, Debug, PartialEq)]
struct Select {
    items: Vec<Item>,
    from: Option<String>,
    filter: Option<Expr>,
    order: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum Stmt {
    Begin { level: Option<IsolationLevel>, read_only: bool, deferrable: bool },
    Commit,
    Rollback,
    Create { name: String, cols: Vec<(String, Type)>, pk: Vec<String> },
    Drop,
    Insert { table: String, cols: Option<Vec<String>>, rows: Vec<Vec<Expr>>, query: Option<Box<Select>> },
    Update { table: String, sets: Vec<(String, Expr)>, filter: Option<Expr> },
    Delete { table: String, filter: Option<Expr> },
    Select(Select),
}

// ---------------------------------------------------------------- parser

struct Parser {
    t: Vec<Tok>,
    i: usize,
}

type PResult<T> = Result<T, String>;

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn is_kw(&self, k: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s == k)
    }
    fn is_kw_at(&self, off: usize, k: &str) -> bool {
        matches!(self.t.get(self.i + off), Some(Tok::Ident(s)) if s == k)
    }
    fn eat_kw(&mut self, k: &str) -> bool {
        if self.is_kw(k) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn kw(&mut self, k: &str) -> PResult<()> {
        if self.eat_kw(k) {
            Ok(())
        } else {
            Err(format!("syntax error: expected {k} at {:?}", self.peek()))
        }
    }
    fn is_sym(&self, s: &str) -> bool {
        matches!(self.peek(), Some(Tok::Sym(x)) if *x == s)
    }
    fn eat_sym(&mut self, s: &str) -> bool {
        if self.is_sym(s) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn sym(&mut self, s: &str) -> PResult<()> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            Err(format!("syntax error: expected {s} at {:?}", self.peek()))
        }
    }
    fn ident(&mut self) -> PResult<String> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Ident(s)) => {
                self.i += 1;
                Ok(s)
            }
            t => Err(format!("syntax error: expected a name at {t:?}")),
        }
    }

    fn stmt(&mut self) -> PResult<Stmt> {
        let s = match self.peek() {
            Some(Tok::Ident(k)) => k.clone(),
            t => return Err(format!("syntax error at {t:?}")),
        };
        match s.as_str() {
            "begin" | "start" => {
                self.i += 1;
                self.eat_kw("transaction");
                let mut level = None;
                let mut read_only = false;
                let mut deferrable = false;
                loop {
                    self.eat_sym(",");
                    if self.eat_kw("isolation") {
                        self.kw("level")?;
                        level = Some(if self.eat_kw("serializable") {
                            IsolationLevel::Serializable
                        } else if self.eat_kw("repeatable") {
                            self.kw("read")?;
                            IsolationLevel::SnapshotIsolation
                        } else {
                            self.kw("read")?;
                            self.kw("committed")?;
                            IsolationLevel::ReadCommitted
                        });
                    } else if self.is_kw("read") && self.is_kw_at(1, "only") {
                        self.i += 2;
                        read_only = true;
                    } else if self.is_kw("read") && self.is_kw_at(1, "write") {
                        self.i += 2;
                    } else if self.eat_kw("deferrable") {
                        deferrable = true;
                    } else if self.is_kw("not") && self.is_kw_at(1, "deferrable") {
                        self.i += 2;
                    } else {
                        break;
                    }
                }
                Ok(Stmt::Begin { level, read_only, deferrable })
            }
            "commit" | "end" => {
                self.i += 1;
                Ok(Stmt::Commit)
            }
            "rollback" | "abort" => {
                self.i += 1;
                Ok(Stmt::Rollback)
            }
            "drop" => {
                self.i = self.t.len();
                Ok(Stmt::Drop)
            }
            "create" => self.create(),
            "insert" => self.insert(),
            "update" => self.update(),
            "delete" => {
                self.i += 1;
                self.kw("from")?;
                let table = self.ident()?;
                let filter = if self.eat_kw("where") { Some(self.expr()?) } else { None };
                Ok(Stmt::Delete { table, filter })
            }
            "select" => Ok(Stmt::Select(self.select()?)),
            other => Err(format!("unsupported statement: {other}")),
        }
    }

    fn ty(&mut self) -> PResult<Type> {
        let t = self.ident()?;
        let ty = match t.as_str() {
            "int" | "integer" | "int4" | "bigint" | "int8" | "smallint" => Type::Int,
            "text" | "varchar" | "char" => Type::Text,
            "date" => Type::Date,
            "bool" | "boolean" => Type::Bool,
            "timestamp" | "timestamptz" => {
                if self.eat_kw("with") || self.eat_kw("without") {
                    self.kw("time")?;
                    self.kw("zone")?;
                }
                Type::Timestamp
            }
            "numeric" | "decimal" => {
                if self.eat_sym("(") {
                    let _p = self.num_lit()?;
                    let s = if self.eat_sym(",") { self.num_lit()? } else { 0 };
                    self.sym(")")?;
                    Type::Numeric(Some(s as u32))
                } else {
                    Type::Numeric(None)
                }
            }
            other => return Err(format!("unsupported type {other}")),
        };
        Ok(ty)
    }

    fn num_lit(&mut self) -> PResult<i64> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Num(n)) => {
                self.i += 1;
                n.parse().map_err(|_| format!("bad number {n}"))
            }
            t => Err(format!("expected a number at {t:?}")),
        }
    }

    fn name_list(&mut self) -> PResult<Vec<String>> {
        self.sym("(")?;
        let mut v = vec![self.ident()?];
        while self.eat_sym(",") {
            v.push(self.ident()?);
        }
        self.sym(")")?;
        Ok(v)
    }

    fn create(&mut self) -> PResult<Stmt> {
        self.kw("create")?;
        self.kw("table")?;
        let name = self.ident()?;
        self.sym("(")?;
        let mut cols = Vec::new();
        let mut pk = Vec::new();
        loop {
            if self.eat_kw("constraint") {
                self.ident()?;
            }
            if self.eat_kw("primary") {
                self.kw("key")?;
                pk = self.name_list()?;
            } else {
                let col = self.ident()?;
                let ty = self.ty()?;
                loop {
                    if self.eat_kw("not") {
                        self.kw("null")?;
                    } else if self.eat_kw("null") {
                    } else if self.eat_kw("primary") {
                        self.kw("key")?;
                        pk = vec![col.clone()];
                    } else {
                        break;
                    }
                }
                cols.push((col, ty));
            }
            if !self.eat_sym(",") {
                break;
            }
        }
        self.sym(")")?;
        Ok(Stmt::Create { name, cols, pk })
    }

    fn insert(&mut self) -> PResult<Stmt> {
        self.kw("insert")?;
        self.kw("into")?;
        let table = self.ident()?;
        let cols = if self.is_sym("(") { Some(self.name_list()?) } else { None };
        if self.is_kw("select") {
            return Ok(Stmt::Insert { table, cols, rows: vec![], query: Some(Box::new(self.select()?)) });
        }
        self.kw("values")?;
        let mut rows = Vec::new();
        loop {
            self.sym("(")?;
            let mut r = vec![self.expr()?];
            while self.eat_sym(",") {
                r.push(self.expr()?);
            }
            self.sym(")")?;
            rows.push(r);
            if !self.eat_sym(",") {
                break;
            }
        }
        Ok(Stmt::Insert { table, cols, rows, query: None })
    }

    fn update(&mut self) -> PResult<Stmt> {
        self.kw("update")?;
        let table = self.ident()?;
        self.kw("set")?;
        let mut sets = Vec::new();
        loop {
            let c = self.ident()?;
            self.sym("=")?;
            sets.push((c, self.expr()?));
            if !self.eat_sym(",") {
                break;
            }
        }
        let filter = if self.eat_kw("where") { Some(self.expr()?) } else { None };
        Ok(Stmt::Update { table, sets, filter })
    }

    fn select(&mut self) -> PResult<Select> {
        self.kw("select")?;
        let mut items = Vec::new();
        loop {
            if self.eat_sym("*") {
                items.push(Item::Star);
            } else {
                let e = self.expr()?;
                let name = if self.eat_kw("as") {
                    self.ident()?
                } else {
                    match &e {
                        Expr::Col(c) => c.clone(),
                        Expr::Count => "count".into(),
                        Expr::Sum(_) => "sum".into(),
                        Expr::Lit(Value::Bool(_)) => "bool".into(),
                        _ => "?column?".into(),
                    }
                };
                items.push(Item::Expr(e, name));
            }
            if !self.eat_sym(",") {
                break;
            }
        }
        let from = if self.eat_kw("from") { Some(self.ident()?) } else { None };
        let filter = if self.eat_kw("where") { Some(self.expr()?) } else { None };
        let mut order = Vec::new();
        if self.eat_kw("order") {
            self.kw("by")?;
            loop {
                order.push(self.ident()?);
                self.eat_kw("asc");
                if !self.eat_sym(",") {
                    break;
                }
            }
        }
        Ok(Select { items, from, filter, order })
    }

    fn expr(&mut self) -> PResult<Expr> {
        let mut l = self.and()?;
        while self.eat_kw("or") {
            l = Expr::Bin(BinOp::Or, Box::new(l), Box::new(self.and()?));
        }
        Ok(l)
    }

    fn and(&mut self) -> PResult<Expr> {
        let mut l = self.not()?;
        while self.eat_kw("and") {
            l = Expr::Bin(BinOp::And, Box::new(l), Box::new(self.not()?));
        }
        Ok(l)
    }

    fn not(&mut self) -> PResult<Expr> {
        if self.eat_kw("not") {
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        self.cmp()
    }

    fn cmp(&mut self) -> PResult<Expr> {
        let l = self.add()?;
        for (s, op) in [("=", BinOp::Eq), ("<>", BinOp::Ne), ("<=", BinOp::Le), (">=", BinOp::Ge), ("<", BinOp::Lt), (">", BinOp::Gt)] {
            if self.eat_sym(s) {
                return Ok(Expr::Bin(op, Box::new(l), Box::new(self.add()?)));
            }
        }
        if self.eat_kw("is") {
            let neg = self.eat_kw("not");
            self.kw("null")?;
            return Ok(Expr::IsNull(Box::new(l), neg));
        }
        if self.eat_kw("in") {
            self.sym("(")?;
            let mut v = vec![self.expr()?];
            while self.eat_sym(",") {
                v.push(self.expr()?);
            }
            self.sym(")")?;
            return Ok(Expr::In(Box::new(l), v));
        }
        Ok(l)
    }

    fn add(&mut self) -> PResult<Expr> {
        let mut l = self.atom()?;
        loop {
            if self.eat_sym("+") {
                l = Expr::Bin(BinOp::Add, Box::new(l), Box::new(self.atom()?));
            } else if self.eat_sym("-") {
                l = Expr::Bin(BinOp::Sub, Box::new(l), Box::new(self.atom()?));
            } else {
                return Ok(l);
            }
        }
    }

    fn atom(&mut self) -> PResult<Expr> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Num(n)) => {
                self.i += 1;
                Ok(Expr::Lit(parse_number(&n)?))
            }
            Some(Tok::Str(s)) => {
                self.i += 1;
                Ok(Expr::Lit(Value::Text(s)))
            }
            Some(Tok::Sym("-")) => {
                self.i += 1;
                let e = self.atom()?;
                Ok(Expr::Bin(BinOp::Sub, Box::new(Expr::Lit(Value::Int(0))), Box::new(e)))
            }
            Some(Tok::Sym("(")) => {
                self.i += 1;
                let e = if self.is_kw("select") { Expr::Sub(Box::new(self.select()?)) } else { self.expr()? };
                self.sym(")")?;
                Ok(e)
            }
            Some(Tok::Ident(k)) => {
                self.i += 1;
                match k.as_str() {
                    "null" => Ok(Expr::Lit(Value::Null)),
                    "true" => Ok(Expr::Lit(Value::Bool(true))),
                    "false" => Ok(Expr::Lit(Value::Bool(false))),
                    "date" if matches!(self.peek(), Some(Tok::Str(_))) => match self.t[self.i].clone() {
                        Tok::Str(s) => {
                            self.i += 1;
                            Ok(Expr::Lit(Value::Date(s)))
                        }
                        _ => unreachable!(),
                    },
                    "timestamp" | "timestamptz" => {
                        if self.eat_kw("with") || self.eat_kw("without") {
                            self.kw("time")?;
                            self.kw("zone")?;
                        }
                        match self.t.get(self.i).cloned() {
                            Some(Tok::Str(s)) => {
                                self.i += 1;
                                Ok(Expr::Lit(Value::Timestamp(s)))
                            }
                            t => Err(format!("expected a timestamp literal at {t:?}")),
                        }
                    }
                    "count" if self.is_sym("(") => {
                        self.sym("(")?;
                        self.sym("*")?;
                        self.sym(")")?;
                        Ok(Expr::Count)
                    }
                    "sum" if self.is_sym("(") => {
                        self.sym("(")?;
                        let e = self.expr()?;
                        self.sym(")")?;
                        Ok(Expr::Sum(Box::new(e)))
                    }
                    _ => Ok(Expr::Col(k)),
                }
            }
            t => Err(format!("syntax error at {t:?}")),
        }
    }
}

fn parse_number(n: &str) -> PResult<Value> {
    match n.split_once('.') {
        None => n.parse().map(Value::Int).map_err(|_| format!("bad number {n}")),
        Some((a, b)) => {
            let scale = b.len() as u32;
            let v: i128 = format!("{a}{b}").parse().map_err(|_| format!("bad number {n}"))?;
            Ok(Value::Num { v, scale })
        }
    }
}

/// Splits a block of SQL into statements at top-level semicolons.
pub fn split_statements(sql: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    for ch in sql.chars() {
        match ch {
            '\'' => {
                in_str = !in_str;
                cur.push(ch);
            }
            ';' if !in_str => {
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn parse(sql: &str) -> PResult<Stmt> {
    let mut p = Parser { t: lex(sql)?, i: 0 };
    let s = p.stmt()?;
    p.eat_sym(";");
    if p.i < p.t.len() {
        return Err(format!("syntax error at or near {:?}", p.t[p.i]));
    }
    Ok(s)
}

// ---------------------------------------------------------------- encoding

fn enc_value(v: &Value, out: &mut Vec<u8>) {
    match v {
        Value::Null => out.push(0),
        Value::Bool(b) => out.extend([1, *b as u8]),
        Value::Int(_) | Value::Num { .. } => {
            let (x, s) = v.as_num().unwrap();
            out.push(2);
            let scaled = rescale(x, s, 12) as u128 ^ (1u128 << 127);
            out.extend(scaled.to_be_bytes());
        }
        Value::Text(s) | Value::Date(s) | Value::Timestamp(s) => {
            out.push(3);
            for &b in s.as_bytes() {
                if b == 0 {
                    out.extend([0, 0xff]);
                } else {
                    out.push(b);
                }
            }
            out.extend([0, 1]);
        }
    }
}

fn enc_row(row: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for v in row {
        match v {
            Value::Null => out.push(0),
            Value::Bool(b) => out.extend([1, *b as u8]),
            Value::Int(i) => {
                out.push(2);
                out.extend(i.to_le_bytes());
            }
            Value::Num { v, scale } => {
                out.push(3);
                out.extend(v.to_le_bytes());
                out.extend(scale.to_le_bytes());
            }
            Value::Text(s) | Value::Date(s) | Value::Timestamp(s) => {
                out.push(match v {
                    Value::Text(_) => 4,
                    Value::Date(_) => 5,
                    _ => 6,
                });
                out.extend((s.len() as u32).to_le_bytes());
                out.extend(s.as_bytes());
            }
        }
    }
    out
}

fn dec_row(b: &[u8]) -> Vec<Value> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let tag = b[i];
        i += 1;
        let v = match tag {
            0 => Value::Null,
            1 => {
                i += 1;
                Value::Bool(b[i - 1] != 0)
            }
            2 => {
                i += 8;
                Value::Int(i64::from_le_bytes(b[i - 8..i].try_into().unwrap()))
            }
            3 => {
                i += 20;
                let v = i128::from_le_bytes(b[i - 20..i - 4].try_into().unwrap());
                let scale = u32::from_le_bytes(b[i - 4..i].try_into().unwrap());
                Value::Num { v, scale }
            }
            _ => {
                let n = u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
                i += 4 + n;
                let s = String::from_utf8_lossy(&b[i - n..i]).into_owned();
                match tag {
                    4 => Value::Text(s),
                    5 => Value::Date(s),
                    _ => Value::Timestamp(s),
                }
            }
        };
        out.push(v);
    }
    out
}

// ---------------------------------------------------------------- catalog

#[derive(Clone, Debug)]
struct Table {
    name: String,
    cols: Vec<(String, Type)>,
    pk: Vec<usize>,
    next_rowid: i64,
}

impl Table {
    fn prefix(&self) -> Vec<u8> {
        format!("{}/", self.name).into_bytes()
    }

    fn col(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|(c, _)| c == name)
    }

    fn key(&mut self, row: &[Value]) -> Vec<u8> {
        let mut k = self.prefix();
        if self.pk.is_empty() {
            self.next_rowid += 1;
            enc_value(&Value::Int(self.next_rowid), &mut k);
        } else {
            for &i in &self.pk {
                enc_value(&row[i], &mut k);
            }
        }
        k
    }

    fn key_of_existing(&self, row: &[Value], old_key: &[u8]) -> Vec<u8> {
        if self.pk.is_empty() {
            return old_key.to_vec();
        }
        let mut k = self.prefix();
        for &i in &self.pk {
            enc_value(&row[i], &mut k);
        }
        k
    }
}

/// A result set: column names and rendered rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultSet {
    pub cols: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl ResultSet {
    /// Formats like libpq's `PQprint` with `align`, `header` and `|` as the
    /// separator (what PostgreSQL's isolation tester prints): numeric-looking
    /// columns are right-aligned, others left-aligned, every column padded to
    /// its widest value.
    pub fn render(&self) -> String {
        let n = self.cols.len();
        let mut width: Vec<usize> = self.cols.iter().map(|c| c.chars().count()).collect();
        let mut not_num = vec![false; n];
        for row in &self.rows {
            for (j, v) in row.iter().enumerate() {
                width[j] = width[j].max(v.chars().count());
                let mut last = '0';
                for ch in v.chars() {
                    last = ch;
                    if !(ch.is_ascii_digit() || matches!(ch, '.' | 'E' | 'e' | ' ' | '-')) {
                        not_num[j] = true;
                    }
                }
                if v.starts_with(['E', 'e']) || !last.is_ascii_digit() {
                    not_num[j] = true;
                }
            }
        }
        let cell = |j: usize, s: &str| {
            if not_num[j] {
                format!("{s:<w$}", w = width[j])
            } else {
                format!("{s:>w$}", w = width[j])
            }
        };
        let mut out = String::new();
        out.push_str(&(0..n).map(|j| cell(j, &self.cols[j])).collect::<Vec<_>>().join("|"));
        out.push('\n');
        out.push_str(&width.iter().map(|w| "-".repeat(*w)).collect::<Vec<_>>().join("+"));
        out.push('\n');
        for row in &self.rows {
            out.push_str(&(0..n).map(|j| cell(j, &row[j])).collect::<Vec<_>>().join("|"));
            out.push('\n');
        }
        out.push_str(&format!("({} row{})\n\n", self.rows.len(), if self.rows.len() == 1 { "" } else { "s" }));
        out
    }
}

/// The outcome of one statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It ran; `Some` if it returned rows.
    Done(Option<ResultSet>),
    /// It is waiting (a DEFERRABLE transaction waiting for a safe snapshot).
    Blocked,
    /// It failed with this message (the transaction is aborted).
    Error(String),
}

/// A database: the engine plus a non-transactional catalog.
pub struct Database {
    pub db: Arc<Db>,
    tables: HashMap<String, Table>,
    /// Plan every read as a sequential scan (an ablation: no index scans).
    pub seq_scans_only: bool,
}

impl Database {
    /// An empty database on a fresh engine.
    pub fn new(db: Arc<Db>) -> Database {
        Database { db, tables: HashMap::new(), seq_scans_only: false }
    }
}

/// One client connection.
pub struct Session {
    in_block: bool,
    failed: bool,
    level: IsolationLevel,
    read_only: bool,
    deferrable: bool,
    txn: Option<Txn>,
}

impl Default for Session {
    fn default() -> Session {
        Session::new()
    }
}

struct Exec<'a> {
    txn: &'a mut Txn,
    seq_only: bool,
    tables: &'a mut HashMap<String, Table>,
    subq: HashMap<*const Select, Value>,
}

enum Fail {
    Txn(TxnError),
    Sql(String),
}

impl From<TxnError> for Fail {
    fn from(e: TxnError) -> Fail {
        Fail::Txn(e)
    }
}

impl From<String> for Fail {
    fn from(e: String) -> Fail {
        Fail::Sql(e)
    }
}

impl fmt::Display for Fail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fail::Txn(e) => write!(f, "{e}"),
            Fail::Sql(s) => f.write_str(s),
        }
    }
}

type XResult<T> = Result<T, Fail>;

type Rows = Vec<(Vec<u8>, Vec<Value>)>;

impl Exec<'_> {
    fn table(&self, name: &str) -> XResult<Table> {
        self.tables.get(name).cloned().ok_or_else(|| Fail::Sql(format!("relation \"{name}\" does not exist")))
    }

    /// Reads the rows of `t` that `filter` may match, choosing the access
    /// path the way PostgreSQL's planner does for these small tables.
    fn fetch(&mut self, t: &Table, filter: Option<&Expr>) -> XResult<Rows> {
        let table_range = KeyRange::prefix(&t.prefix());
        let kv = match filter.filter(|_| !self.seq_only).and_then(|f| index_ranges(t, f)) {
            Some(ranges) => self.txn.index_scan(&ranges, &table_range)?,
            None => self.txn.seq_scan(&table_range)?,
        };
        let mut out = Vec::new();
        for (k, v) in kv {
            let row = dec_row(&v);
            let keep = match filter {
                Some(f) => self.truth(f, Some((t, &row)))? == Some(true),
                None => true,
            };
            if keep {
                out.push((k, row));
            }
        }
        Ok(out)
    }

    fn truth(&mut self, e: &Expr, row: Option<(&Table, &[Value])>) -> XResult<Option<bool>> {
        Ok(match self.eval(e, row)? {
            Value::Null => None,
            Value::Bool(b) => Some(b),
            v => return Err(Fail::Sql(format!("argument of WHERE must be type boolean, not {v:?}"))),
        })
    }

    fn eval(&mut self, e: &Expr, row: Option<(&Table, &[Value])>) -> XResult<Value> {
        Ok(match e {
            Expr::Lit(v) => v.clone(),
            Expr::Col(c) => {
                let (t, r) = row.ok_or_else(|| format!("column \"{c}\" does not exist"))?;
                let i = t.col(c).ok_or_else(|| format!("column \"{c}\" does not exist"))?;
                r[i].clone()
            }
            Expr::Not(x) => match self.truth(x, row)? {
                Some(b) => Value::Bool(!b),
                None => Value::Null,
            },
            Expr::IsNull(x, neg) => Value::Bool((self.eval(x, row)? == Value::Null) != *neg),
            Expr::In(x, list) => {
                let v = self.eval(x, row)?;
                let mut any_null = false;
                for item in list {
                    match compare(&v, &self.eval(item, row)?) {
                        Some(Ordering::Equal) => return Ok(Value::Bool(true)),
                        None => any_null = true,
                        _ => {}
                    }
                }
                if any_null {
                    Value::Null
                } else {
                    Value::Bool(false)
                }
            }
            Expr::Bin(op, a, b) => match op {
                BinOp::And | BinOp::Or => {
                    let x = self.truth(a, row)?;
                    let y = self.truth(b, row)?;
                    let r = if *op == BinOp::And {
                        match (x, y) {
                            (Some(false), _) | (_, Some(false)) => Some(false),
                            (Some(true), Some(true)) => Some(true),
                            _ => None,
                        }
                    } else {
                        match (x, y) {
                            (Some(true), _) | (_, Some(true)) => Some(true),
                            (Some(false), Some(false)) => Some(false),
                            _ => None,
                        }
                    };
                    r.map(Value::Bool).unwrap_or(Value::Null)
                }
                BinOp::Add | BinOp::Sub => {
                    let x = self.eval(a, row)?;
                    let y = self.eval(b, row)?;
                    if x == Value::Null || y == Value::Null {
                        return Ok(Value::Null);
                    }
                    let (Some((xv, xs)), Some((yv, ys))) = (x.as_num(), y.as_num()) else {
                        return Err(Fail::Sql("operator does not exist for these types".into()));
                    };
                    let s = xs.max(ys);
                    let (xv, yv) = (rescale(xv, xs, s), rescale(yv, ys, s));
                    let v = if *op == BinOp::Add { xv + yv } else { xv - yv };
                    if matches!(x, Value::Int(_)) && matches!(y, Value::Int(_)) {
                        Value::Int(v as i64)
                    } else {
                        Value::Num { v, scale: s }
                    }
                }
                _ => {
                    let x = self.eval(a, row)?;
                    let y = self.eval(b, row)?;
                    match compare(&x, &y) {
                        None => Value::Null,
                        Some(o) => Value::Bool(match op {
                            BinOp::Eq => o == Ordering::Equal,
                            BinOp::Ne => o != Ordering::Equal,
                            BinOp::Lt => o == Ordering::Less,
                            BinOp::Le => o != Ordering::Greater,
                            BinOp::Gt => o == Ordering::Greater,
                            _ => o != Ordering::Less,
                        }),
                    }
                }
            },
            Expr::Sub(sel) => {
                let key = &**sel as *const Select;
                if let Some(v) = self.subq.get(&key) {
                    return Ok(v.clone());
                }
                let rs = self.select_values(sel)?;
                let v = match rs.len() {
                    0 => Value::Null,
                    1 => rs[0].first().cloned().unwrap_or(Value::Null),
                    _ => return Err(Fail::Sql("more than one row returned by a subquery used as an expression".into())),
                };
                self.subq.insert(key, v.clone());
                v
            }
            Expr::Count | Expr::Sum(_) => return Err(Fail::Sql("aggregate functions are not allowed here".into())),
        })
    }

    fn select_values(&mut self, s: &Select) -> XResult<Vec<Vec<Value>>> {
        Ok(self.select(s)?.1)
    }

    fn select(&mut self, s: &Select) -> XResult<(Vec<String>, Vec<Vec<Value>>)> {
        let (table, mut rows) = match &s.from {
            Some(name) => {
                let t = self.table(name)?;
                let rows = self.fetch(&t, s.filter.as_ref())?;
                (Some(t), rows.into_iter().map(|(_, r)| r).collect::<Vec<_>>())
            }
            None => (None, vec![vec![]]),
        };
        if let Some(t) = &table {
            if !s.order.is_empty() {
                let idx: Vec<usize> = s.order.iter().filter_map(|c| t.col(c)).collect();
                rows.sort_by(|a, b| {
                    for &i in &idx {
                        match compare(&a[i], &b[i]) {
                            Some(Ordering::Equal) | None => continue,
                            Some(o) => return o,
                        }
                    }
                    Ordering::Equal
                });
            }
        }
        let aggregate = s.items.iter().any(|i| matches!(i, Item::Expr(Expr::Count | Expr::Sum(_), _)));
        let mut names = Vec::new();
        for item in &s.items {
            match item {
                Item::Star => names.extend(table.iter().flat_map(|t| t.cols.iter().map(|(c, _)| c.clone()))),
                Item::Expr(_, n) => names.push(n.clone()),
            }
        }
        let mut out = Vec::new();
        if aggregate {
            let mut vals = Vec::new();
            for item in &s.items {
                match item {
                    Item::Expr(Expr::Count, _) => vals.push(Value::Int(rows.len() as i64)),
                    Item::Expr(Expr::Sum(e), _) => {
                        let mut acc: Option<(i128, u32, bool)> = None;
                        for r in &rows {
                            let v = self.eval(e, table.as_ref().map(|t| (t, r.as_slice())))?;
                            if let Some((x, sx)) = v.as_num() {
                                let int = matches!(v, Value::Int(_));
                                acc = Some(match acc {
                                    None => (x, sx, int),
                                    Some((a, sa, ai)) => {
                                        let s = sa.max(sx);
                                        (rescale(a, sa, s) + rescale(x, sx, s), s, ai && int)
                                    }
                                });
                            }
                        }
                        vals.push(match acc {
                            None => Value::Null,
                            Some((v, _, true)) => Value::Int(v as i64),
                            Some((v, scale, false)) => Value::Num { v, scale },
                        });
                    }
                    _ => return Err(Fail::Sql("column must appear in an aggregate function".into())),
                }
            }
            out.push(vals);
        } else {
            for r in &rows {
                let mut vals = Vec::new();
                for item in &s.items {
                    match item {
                        Item::Star => vals.extend(r.iter().cloned()),
                        Item::Expr(e, _) => vals.push(self.eval(e, table.as_ref().map(|t| (t, r.as_slice())))?),
                    }
                }
                out.push(vals);
            }
        }
        Ok((names, out))
    }

    fn insert(&mut self, table: &str, cols: &Option<Vec<String>>, rows: &[Vec<Expr>], query: Option<&Select>) -> XResult<()> {
        let selected: Vec<Vec<Expr>> = match query {
            Some(q) => self.select_values(q)?.into_iter().map(|r| r.into_iter().map(Expr::Lit).collect()).collect(),
            None => Vec::new(),
        };
        for exprs in rows.iter().chain(selected.iter()) {
            let t = self.table(table)?;
            let mut row = vec![Value::Null; t.cols.len()];
            for (n, e) in exprs.iter().enumerate() {
                let i = match cols {
                    Some(c) => t.col(&c[n]).ok_or_else(|| format!("column \"{}\" does not exist", c[n]))?,
                    None => n,
                };
                let v = self.eval(e, None)?;
                row[i] = t.cols[i].1.coerce(v)?;
            }
            let t = self.tables.get_mut(table).unwrap();
            let key = t.key(&row);
            match self.txn.insert(&key, &enc_row(&row)) {
                Err(TxnError::Duplicate) => {
                    return Err(Fail::Sql(format!("duplicate key value violates unique constraint \"{table}_pkey\"")))
                }
                r => r?,
            }
        }
        Ok(())
    }

    fn update(&mut self, table: &str, sets: &[(String, Expr)], filter: Option<&Expr>) -> XResult<()> {
        let t = self.table(table)?;
        let rows = self.fetch(&t, filter)?;
        for (key, row) in rows {
            let mut new = row.clone();
            for (c, e) in sets {
                let i = t.col(c).ok_or_else(|| format!("column \"{c}\" does not exist"))?;
                new[i] = t.cols[i].1.coerce(self.eval(e, Some((&t, &row)))?)?;
            }
            let new_key = t.key_of_existing(&new, &key);
            if new_key == key {
                self.txn.update(&key, &enc_row(&new))?;
            } else {
                self.txn.delete(&key)?;
                self.txn.insert(&new_key, &enc_row(&new))?;
            }
        }
        Ok(())
    }

    fn delete(&mut self, table: &str, filter: Option<&Expr>) -> XResult<()> {
        let t = self.table(table)?;
        for (key, _) in self.fetch(&t, filter)? {
            self.txn.delete(&key)?;
        }
        Ok(())
    }
}

/// Key ranges for an index scan on the primary key, or `None` for a
/// sequential scan.
fn index_ranges(t: &Table, filter: &Expr) -> Option<Vec<KeyRange>> {
    if t.pk.is_empty() {
        return None;
    }
    let mut conj = Vec::new();
    fn split<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
        match e {
            Expr::Bin(BinOp::And, a, b) => {
                split(a, out);
                split(b, out);
            }
            _ => out.push(e),
        }
    }
    split(filter, &mut conj);
    let constant = |e: &Expr| match e {
        Expr::Lit(v) if *v != Value::Null => Some(v.clone()),
        _ => None,
    };
    let col_cmp = |c: &str| {
        conj.iter()
            .filter_map(|e| match e {
                Expr::Bin(op, a, b) if !matches!(op, BinOp::And | BinOp::Or | BinOp::Add | BinOp::Sub | BinOp::Ne) => {
                    match (&**a, &**b) {
                        (Expr::Col(x), rhs) if x == c => constant(rhs).map(|v| (*op, v)),
                        (lhs, Expr::Col(x)) if x == c => constant(lhs).map(|v| {
                            let flipped = match op {
                                BinOp::Lt => BinOp::Gt,
                                BinOp::Le => BinOp::Ge,
                                BinOp::Gt => BinOp::Lt,
                                BinOp::Ge => BinOp::Le,
                                o => *o,
                            };
                            (flipped, v)
                        }),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let first = &t.cols[t.pk[0]];
    let mut v: Vec<Value> =
        col_cmp(&first.0).into_iter().filter(|(o, _)| *o == BinOp::Eq).map(|(_, v)| v).take(1).collect();
    if v.is_empty() {
        v = conj.iter().find_map(|e| match e {
            Expr::In(x, list) if matches!(&**x, Expr::Col(c) if *c == first.0) => list.iter().map(constant).collect(),
            _ => None,
        })?;
    }
    let mut vals: Vec<Value> = v.into_iter().filter_map(|v| first.1.coerce(v).ok()).collect();
    vals.sort_by(|a, b| compare(a, b).unwrap_or(Ordering::Equal));
    vals.dedup();
    let second = t.pk.get(1).map(|&i| t.cols[i].clone());
    let mut ranges = Vec::new();
    for v in vals {
        let mut base = t.prefix();
        enc_value(&v, &mut base);
        let mut lo = base.clone();
        let mut hi = prefix_end(&base);
        if let Some((c2, ty2)) = &second {
            for (op, v2) in col_cmp(c2) {
                let Ok(v2) = ty2.coerce(v2) else { continue };
                let mut k = base.clone();
                enc_value(&v2, &mut k);
                match op {
                    BinOp::Eq => {
                        lo = lo.max(k.clone());
                        hi = hi.min(prefix_end(&k));
                    }
                    BinOp::Lt => hi = hi.min(k),
                    BinOp::Le => hi = hi.min(prefix_end(&k)),
                    BinOp::Gt => lo = lo.max(prefix_end(&k)),
                    _ => lo = lo.max(k),
                }
            }
        }
        ranges.push(KeyRange { lo, hi });
    }
    Some(ranges)
}

impl Session {
    /// A session outside any transaction block (autocommit, Read Committed).
    pub fn new() -> Session {
        Session { in_block: false, failed: false, level: IsolationLevel::ReadCommitted, read_only: false, deferrable: false, txn: None }
    }

    /// True if a DEFERRABLE transaction is still waiting for a safe snapshot.
    pub fn is_waiting(&self) -> bool {
        self.txn.as_ref().is_some_and(|t| t.is_waiting())
    }

    /// Runs one statement.
    pub fn execute(&mut self, db: &mut Database, sql: &str) -> Outcome {
        let stmt = match parse(sql) {
            Ok(s) => s,
            Err(e) => return self.error(e),
        };
        match stmt {
            Stmt::Begin { level, read_only, deferrable } => {
                self.in_block = true;
                self.failed = false;
                self.level = level.unwrap_or(IsolationLevel::ReadCommitted);
                self.read_only = read_only;
                self.deferrable = deferrable;
                Outcome::Done(None)
            }
            Stmt::Commit | Stmt::Rollback => {
                if let Some(mut t) = self.txn.take() {
                    let r = if stmt == Stmt::Commit && !self.failed { t.commit().map(|_| ()) } else { Ok(()) };
                    t.rollback();
                    self.reset();
                    if let Err(e) = r {
                        return Outcome::Error(e.to_string());
                    }
                } else {
                    self.reset();
                }
                Outcome::Done(None)
            }
            Stmt::Create { name, cols, pk } => {
                let pk = pk.iter().filter_map(|c| cols.iter().position(|(n, _)| n == c)).collect();
                db.tables.insert(name.clone(), Table { name, cols, pk, next_rowid: 0 });
                Outcome::Done(None)
            }
            Stmt::Drop => Outcome::Done(None),
            _ if self.failed => Outcome::Error(TxnError::Aborted.to_string()),
            stmt => {
                if self.txn.is_none() {
                    let opts = TxnOptions { level: self.level, read_only: self.read_only };
                    self.txn = Some(if self.deferrable && self.read_only && self.level == IsolationLevel::Serializable {
                        db.db.begin_deferrable()
                    } else {
                        db.db.begin_with(opts)
                    });
                }
                let txn = self.txn.as_mut().unwrap();
                if !txn.try_ready() {
                    return Outcome::Blocked;
                }
                let mut ex = Exec { txn, seq_only: db.seq_scans_only, tables: &mut db.tables, subq: HashMap::new() };
                let r = match &stmt {
                    Stmt::Select(s) => ex.select(s).map(|(cols, rows)| {
                        Some(ResultSet { cols, rows: rows.iter().map(|r| r.iter().map(Value::render).collect()).collect() })
                    }),
                    Stmt::Insert { table, cols, rows, query } => ex.insert(table, cols, rows, query.as_deref()).map(|_| None),
                    Stmt::Update { table, sets, filter } => ex.update(table, sets, filter.as_ref()).map(|_| None),
                    Stmt::Delete { table, filter } => ex.delete(table, filter.as_ref()).map(|_| None),
                    _ => unreachable!(),
                };
                match r {
                    Ok(rs) => {
                        if !self.in_block {
                            let mut t = self.txn.take().unwrap();
                            if let Err(e) = t.commit() {
                                self.reset();
                                return Outcome::Error(e.to_string());
                            }
                            self.reset();
                        }
                        Outcome::Done(rs)
                    }
                    Err(e) => self.error(e.to_string()),
                }
            }
        }
    }

    fn error(&mut self, msg: String) -> Outcome {
        if let Some(t) = self.txn.as_mut() {
            t.rollback();
        }
        if self.in_block {
            self.failed = true;
        } else {
            self.reset();
        }
        Outcome::Error(msg)
    }

    fn reset(&mut self) {
        self.txn = None;
        self.in_block = false;
        self.failed = false;
        self.level = IsolationLevel::ReadCommitted;
        self.read_only = false;
        self.deferrable = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::txn::Config;

    fn run(db: &mut Database, s: &mut Session, sql: &str) -> Outcome {
        s.execute(db, sql)
    }

    fn rows(o: Outcome) -> Vec<Vec<String>> {
        match o {
            Outcome::Done(Some(rs)) => rs.rows,
            o => panic!("{o:?}"),
        }
    }

    fn setup() -> (Database, Session) {
        let mut db = Database::new(Db::new(Config::default()));
        let mut s = Session::new();
        for sql in split_statements(
            "CREATE TABLE acct (id text PRIMARY KEY, bal numeric(10,2) NOT NULL, opened date, vip bool);
             INSERT INTO acct VALUES ('a', 10, DATE '2020-01-02', true), ('b', 2.5, NULL, false);
             create table log (n int not null, note text);
             insert into log (note, n) values ('x''y', 1);",
        ) {
            assert_eq!(run(&mut db, &mut s, &sql), Outcome::Done(None), "{sql}");
        }
        (db, s)
    }

    #[test]
    fn values_render_like_postgres() {
        assert_eq!(Value::Num { v: -1205, scale: 2 }.render(), "-12.05");
        assert_eq!(Value::Num { v: 7, scale: 0 }.render(), "7");
        assert_eq!(Value::Date("2008-12-22".into()).render(), "12-22-2008");
        assert_eq!(Value::Date("odd".into()).render(), "odd");
        assert_eq!(Value::Bool(false).render(), "f");
        assert_eq!(Value::Null.render(), "");
        assert_eq!(rescale(125, 2, 1), 13);
        assert_eq!(rescale(-125, 2, 1), -13);
        let rs = ResultSet { cols: vec!["id".into(), "balance".into()], rows: vec![vec!["X".into(), "0".into()], vec!["Y".into(), "20".into()]] };
        assert_eq!(rs.render(), "id|balance\n--+-------\nX |      0\nY |     20\n(2 rows)\n\n");
        let rs = ResultSet { cols: vec!["sum".into()], rows: vec![vec!["1000".into()]] };
        assert_eq!(rs.render(), " sum\n----\n1000\n(1 row)\n\n");
    }

    #[test]
    fn queries() {
        let (mut db, mut s) = setup();
        assert_eq!(rows(run(&mut db, &mut s, "SELECT * FROM acct WHERE id = 'a'")), vec![vec!["a", "10.00", "01-02-2020", "t"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT count(*) FROM acct WHERE opened IS NULL")), vec![vec!["1"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT SUM(bal) FROM acct")), vec![vec!["12.50"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT SUM(n) FROM log")), vec![vec!["1"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT SUM(n) FROM log WHERE n > 5")), vec![vec![""]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id FROM acct WHERE vip OR NOT vip ORDER BY id")), vec![vec!["a"], vec!["b"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id FROM acct WHERE id IN ('b', 'z')")), vec![vec!["b"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT note, n + 1, n - 1 FROM log")), vec![vec!["x'y", "2", "0"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT TRUE")), vec![vec!["t"]]);
        assert_eq!(run(&mut db, &mut s, "INSERT INTO log SELECT n + 1, note FROM log"), Outcome::Done(None));
        assert_eq!(rows(run(&mut db, &mut s, "SELECT count(*) FROM log")), vec![vec!["2"]]);
        assert_eq!(rows(run(&mut db, &mut s, "select n from log where n = (select count(*) from acct where id = 'a')")), vec![vec!["1"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id FROM acct WHERE opened <= '2020-01-02' AND opened > DATE '2019-12-31'")), vec![vec!["a"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id FROM acct WHERE bal >= 3 AND -1 < bal AND bal <> 2")), vec![vec!["a"]]);
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id FROM acct WHERE opened IN (NULL)")), Vec::<Vec<String>>::new());
    }

    #[test]
    fn writes_and_errors() {
        let (mut db, mut s) = setup();
        assert_eq!(run(&mut db, &mut s, "UPDATE acct SET bal = bal - 0.5 WHERE id = 'b'"), Outcome::Done(None));
        assert_eq!(run(&mut db, &mut s, "UPDATE acct SET id = 'c' WHERE id = 'a'"), Outcome::Done(None));
        assert_eq!(rows(run(&mut db, &mut s, "SELECT id, bal FROM acct ORDER BY id")), vec![vec!["b", "2.00"], vec!["c", "10.00"]]);
        assert_eq!(run(&mut db, &mut s, "DELETE FROM acct WHERE bal < 5"), Outcome::Done(None));
        assert!(matches!(run(&mut db, &mut s, "INSERT INTO acct VALUES ('c', 1, NULL, NULL)"), Outcome::Error(e) if e.contains("acct_pkey")));
        assert!(matches!(run(&mut db, &mut s, "SELECT * FROM nope"), Outcome::Error(e) if e.contains("does not exist")));
        assert!(matches!(run(&mut db, &mut s, "SELECT zz FROM acct"), Outcome::Error(_)));
        assert!(matches!(run(&mut db, &mut s, "SELEC 1"), Outcome::Error(_)));
        assert!(matches!(run(&mut db, &mut s, "SELECT 'x"), Outcome::Error(_)));
        assert!(matches!(run(&mut db, &mut s, "SELECT 1 FROM acct WHERE 1"), Outcome::Error(_)));
        assert!(matches!(run(&mut db, &mut s, "SELECT n FROM log WHERE n = (SELECT n FROM log UNION)"), Outcome::Error(_)));
        // Errors inside a block abort it until ROLLBACK.
        assert_eq!(run(&mut db, &mut s, "BEGIN ISOLATION LEVEL REPEATABLE READ"), Outcome::Done(None));
        assert!(matches!(run(&mut db, &mut s, "SELECT nope FROM acct"), Outcome::Error(_)));
        assert!(matches!(run(&mut db, &mut s, "SELECT 1"), Outcome::Error(e) if e.contains("aborted")));
        assert_eq!(run(&mut db, &mut s, "COMMIT"), Outcome::Done(None));
        assert_eq!(run(&mut db, &mut s, "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY"), Outcome::Done(None));
        assert!(matches!(run(&mut db, &mut s, "DELETE FROM log"), Outcome::Error(e) if e.contains("read-only")));
        assert_eq!(run(&mut db, &mut s, "ROLLBACK"), Outcome::Done(None));
        assert_eq!(run(&mut db, &mut s, "COMMIT"), Outcome::Done(None));
        assert_eq!(run(&mut db, &mut s, "DROP TABLE acct, log"), Outcome::Done(None));
        assert!(!s.is_waiting());
        let _ = Session::default();
    }

    #[test]
    fn parser_edge_cases() {
        assert_eq!(split_statements("a; 'x;y'; ;b"), vec!["a", "'x;y'", "b"]);
        assert!(parse("BEGIN ISOLATION LEVEL READ COMMITTED READ WRITE NOT DEFERRABLE").is_ok());
        assert!(parse("START TRANSACTION ISOLATION LEVEL SERIALIZABLE READ ONLY DEFERRABLE").is_ok());
        assert!(parse("END").is_ok() && parse("ABORT").is_ok());
        assert!(parse("CREATE TABLE t (a timestamp with time zone, b numeric(5), c integer NULL, d timestamp, CONSTRAINT p PRIMARY KEY (a, b))").is_ok());
        assert!(parse("CREATE TABLE t (a blob)").is_err());
        assert!(parse("SELECT a AS b, \"Q\" FROM t WHERE a = TIMESTAMP '2010-01-01 10:00' ORDER BY a ASC, b -- c").is_ok());
        assert!(parse("SELECT 1 2").is_err());
        assert!(parse("SELECT TIMESTAMP 5").is_err());
        assert!(parse("VACUUM").is_err());
        assert!(parse("SELECT @").is_err());
        assert!(parse_number("1.2.3").is_err());
    }

    #[test]
    fn index_ranges_follow_the_primary_key() {
        let mut db = Database::new(Db::new(Config::default()));
        let mut s = Session::new();
        run(&mut db, &mut s, "CREATE TABLE r (room text, t timestamp, who text, PRIMARY KEY (room, t))");
        let t = db.tables["r"].clone();
        let f = parse("SELECT * FROM r WHERE room = '1' AND t >= '2010-01-01 09:00' AND '2010-01-01 12:00' > t").unwrap();
        let Stmt::Select(sel) = f else { panic!() };
        let r = index_ranges(&t, sel.filter.as_ref().unwrap()).unwrap();
        assert_eq!(r.len(), 1);
        assert!(r[0].lo < r[0].hi);
        let f = parse("SELECT * FROM r WHERE who = 'x'").unwrap();
        let Stmt::Select(sel) = f else { panic!() };
        assert!(index_ranges(&t, sel.filter.as_ref().unwrap()).is_none());
        let f = parse("SELECT * FROM r WHERE room IN ('2', '1', '2') AND t = '2010-01-01 09:00' AND t < '2011-01-01' AND t > '2009-01-01' AND t <= '2012-01-01'").unwrap();
        let Stmt::Select(sel) = f else { panic!() };
        assert_eq!(index_ranges(&t, sel.filter.as_ref().unwrap()).unwrap().len(), 2);
        // Round trip of the row encoding.
        let row = vec![Value::Null, Value::Bool(true), Value::Int(-4), Value::Num { v: 5, scale: 1 }, Value::Text("a\0b".into()), Value::Date("2000-01-01".into()), Value::Timestamp("x".into())];
        assert_eq!(dec_row(&enc_row(&row)), row);
        let mut k = vec![];
        enc_value(&Value::Text("a\0".into()), &mut k);
        enc_value(&Value::Bool(false), &mut k);
        enc_value(&Value::Null, &mut k);
        assert_eq!(k.len(), 9);
        assert!(Type::Bool.coerce(Value::Text("true".into())).is_ok());
        assert!(Type::Bool.coerce(Value::Text("f".into())).is_ok());
        assert!(Type::Int.coerce(Value::Num { v: 15, scale: 1 }).is_ok());
        assert!(Type::Timestamp.coerce(Value::Date("2000-01-01".into())).is_ok());
        assert!(Type::Int.coerce(Value::Text("x".into())).is_err());
        assert_eq!(compare(&Value::Date("2000-01-01".into()), &Value::Timestamp("2000-01-01 00:00".into())), Some(Ordering::Equal));
        assert_eq!(compare(&Value::Timestamp("2000-01-01 00:01".into()), &Value::Date("2000-01-01".into())), Some(Ordering::Greater));
        assert_eq!(compare(&Value::Text("2000".into()), &Value::Date("2000".into())), Some(Ordering::Equal));
        assert_eq!(compare(&Value::Bool(true), &Value::Bool(false)), Some(Ordering::Greater));
        assert_eq!(compare(&Value::Bool(true), &Value::Int(1)), None);
    }
}
