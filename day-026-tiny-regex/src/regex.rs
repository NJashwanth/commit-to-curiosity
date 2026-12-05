//! The public API: compile once, then search with whichever engine fits.

use crate::ast::{self, parse_with};
use crate::backtrack::{self, BudgetExceeded};
use crate::compile::{compile_with, CompileError, Program, DEFAULT_SIZE_LIMIT};
use crate::dfa::{Dfa, Stats, DEFAULT_STATE_LIMIT};
use crate::input::{char_at, slots_to_groups};
use crate::pikevm::PikeVm;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::ops::Index;
use std::sync::Arc;

/// Which matcher runs the search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// The lazy DFA when the pattern allows it, otherwise the Pike VM.
    Auto,
    Backtrack,
    PikeVm,
    /// The lazy DFA, falling back to the Pike VM for `\b`, `(?m)` or a thrashing cache.
    Dfa,
}

impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Engine::Auto => "auto",
            Engine::Backtrack => "backtrack",
            Engine::PikeVm => "pikevm",
            Engine::Dfa => "dfa",
        }
    }

    pub fn parse(s: &str) -> Option<Engine> {
        Some(match s {
            "auto" => Engine::Auto,
            "backtrack" => Engine::Backtrack,
            "pikevm" | "pike" => Engine::PikeVm,
            "dfa" => Engine::Dfa,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Parse(ast::Error),
    Compile(CompileError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Parse(e) => e.fmt(f),
            Error::Compile(e) => write!(f, "regex too big: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub struct RegexBuilder {
    pattern: String,
    case_insensitive: bool,
    engine: Engine,
    size_limit: usize,
    dfa_state_limit: usize,
    backtrack_budget: u64,
}

impl RegexBuilder {
    pub fn new(pattern: &str) -> RegexBuilder {
        RegexBuilder {
            pattern: pattern.to_string(),
            case_insensitive: false,
            engine: Engine::Auto,
            size_limit: DEFAULT_SIZE_LIMIT,
            dfa_state_limit: DEFAULT_STATE_LIMIT,
            backtrack_budget: u64::MAX,
        }
    }

    pub fn case_insensitive(&mut self, yes: bool) -> &mut Self {
        self.case_insensitive = yes;
        self
    }

    pub fn engine(&mut self, engine: Engine) -> &mut Self {
        self.engine = engine;
        self
    }

    pub fn size_limit(&mut self, insts: usize) -> &mut Self {
        self.size_limit = insts;
        self
    }

    pub fn dfa_state_limit(&mut self, states: usize) -> &mut Self {
        self.dfa_state_limit = states;
        self
    }

    /// Steps the backtracker may take per search before giving up.
    pub fn backtrack_budget(&mut self, steps: u64) -> &mut Self {
        self.backtrack_budget = steps;
        self
    }

    pub fn build(&self) -> Result<Regex, Error> {
        let ast = parse_with(&self.pattern, self.case_insensitive).map_err(Error::Parse)?;
        let prog = compile_with(&ast.root, ast.groups, false, self.size_limit).map_err(Error::Compile)?;
        let rev = compile_with(&ast.root, ast.groups, true, self.size_limit).map_err(Error::Compile)?;
        let prog = Arc::new(prog);
        let rev = Arc::new(rev);
        let dfa_ok = prog.dfa_supported();
        let mut by_name = HashMap::new();
        for (i, n) in ast.names.iter().enumerate() {
            if let Some(n) = n {
                by_name.insert(n.clone(), i);
            }
        }
        Ok(Regex {
            pattern: self.pattern.clone(),
            ast,
            engine: self.engine,
            budget: self.backtrack_budget,
            dfa_ok,
            names: Arc::new(by_name),
            cache: RefCell::new(Cache {
                pike: PikeVm::new(prog.clone()),
                fwd: Dfa::new(prog.clone(), self.dfa_state_limit),
                rev: Dfa::new(rev.clone(), self.dfa_state_limit),
                dfa_gave_up: false,
                backtrack_steps: 0,
            }),
            prog,
            rev,
        })
    }
}

struct Cache {
    pike: PikeVm,
    fwd: Dfa,
    rev: Dfa,
    dfa_gave_up: bool,
    backtrack_steps: u64,
}

/// A compiled regular expression.
pub struct Regex {
    pattern: String,
    ast: ast::Ast,
    prog: Arc<Program>,
    rev: Arc<Program>,
    engine: Engine,
    budget: u64,
    dfa_ok: bool,
    names: Arc<HashMap<String, usize>>,
    cache: RefCell<Cache>,
}

/// One match: byte offsets into the searched text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match<'t> {
    text: &'t str,
    start: usize,
    end: usize,
}

impl<'t> Match<'t> {
    pub fn start(&self) -> usize {
        self.start
    }

    pub fn end(&self) -> usize {
        self.end
    }

    pub fn range(&self) -> std::ops::Range<usize> {
        self.start..self.end
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    pub fn as_str(&self) -> &'t str {
        &self.text[self.start..self.end]
    }
}

/// The groups of one match.
#[derive(Clone, Debug)]
pub struct Captures<'t> {
    text: &'t str,
    groups: Vec<Option<(usize, usize)>>,
    names: Arc<HashMap<String, usize>>,
}

impl<'t> Captures<'t> {
    pub fn get(&self, i: usize) -> Option<Match<'t>> {
        self.groups.get(i).copied().flatten().map(|(start, end)| Match {
            text: self.text,
            start,
            end,
        })
    }

    pub fn name(&self, name: &str) -> Option<Match<'t>> {
        self.names.get(name).and_then(|&i| self.get(i))
    }

    /// Number of groups, including group 0.
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = Option<Match<'t>>> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Expand `$1`, `${1}`, `$name`, `${name}` and `$$` in a replacement.
    pub fn expand(&self, replacement: &str, dst: &mut String) {
        let mut rest = replacement;
        while let Some(i) = rest.find('$') {
            dst.push_str(&rest[..i]);
            rest = &rest[i + 1..];
            if let Some(r) = rest.strip_prefix('$') {
                dst.push('$');
                rest = r;
                continue;
            }
            let (name, after) = if let Some(r) = rest.strip_prefix('{') {
                match r.find('}') {
                    Some(close) => (&r[..close], &r[close + 1..]),
                    None => {
                        dst.push('$');
                        continue;
                    }
                }
            } else {
                let n = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                (&rest[..n], &rest[n..])
            };
            if name.is_empty() {
                dst.push('$');
                continue;
            }
            let m = match name.parse::<usize>() {
                Ok(i) => self.get(i),
                Err(_) => self.name(name),
            };
            if let Some(m) = m {
                dst.push_str(m.as_str());
            }
            rest = after;
        }
        dst.push_str(rest);
    }
}

impl<'t> Index<usize> for Captures<'t> {
    type Output = str;
    fn index(&self, i: usize) -> &str {
        self.get(i)
            .unwrap_or_else(|| panic!("no group at index {i}"))
            .as_str()
    }
}

impl<'t> Index<&str> for Captures<'t> {
    type Output = str;
    fn index(&self, name: &str) -> &str {
        self.name(name)
            .unwrap_or_else(|| panic!("no group named {name:?}"))
            .as_str()
    }
}

type Slots = Vec<Option<usize>>;

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, Error> {
        RegexBuilder::new(pattern).build()
    }

    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    pub fn ast(&self) -> &ast::Ast {
        &self.ast
    }

    pub fn program(&self) -> &Program {
        &self.prog
    }

    pub fn reverse_program(&self) -> &Program {
        &self.rev
    }

    /// Number of groups, including group 0.
    pub fn captures_len(&self) -> usize {
        self.ast.groups + 1
    }

    pub fn capture_names(&self) -> &[Option<String>] {
        &self.ast.names
    }

    /// Whether the lazy DFA can run this pattern at all.
    pub fn dfa_supported(&self) -> bool {
        self.dfa_ok
    }

    /// The engine the next search will use.
    pub fn effective_engine(&self) -> Engine {
        match self.engine {
            Engine::Backtrack | Engine::PikeVm => self.engine,
            Engine::Auto | Engine::Dfa => {
                if self.dfa_ok && !self.cache.borrow().dfa_gave_up {
                    Engine::Dfa
                } else {
                    Engine::PikeVm
                }
            }
        }
    }

    /// Lazy DFA counters (forward, reverse) so far.
    pub fn dfa_stats(&self) -> (Stats, Stats) {
        let c = self.cache.borrow();
        (c.fwd.stats, c.rev.stats)
    }

    /// Total backtracking steps taken so far.
    pub fn backtrack_steps(&self) -> u64 {
        self.cache.borrow().backtrack_steps
    }

    /// Skip to the first place a match could start, using the literal prefix.
    fn skip(&self, text: &str, start: usize) -> Option<usize> {
        if self.prog.prefix.is_empty() {
            return Some(start);
        }
        text[start..].find(&self.prog.prefix).map(|i| start + i)
    }

    /// The core search. Only the backtracker can fail (step budget).
    fn search(&self, text: &str, start: usize, want_caps: bool, earliest: bool) -> Result<Option<Slots>, BudgetExceeded> {
        let Some(start) = self.skip(text, start) else {
            return Ok(None);
        };
        let engine = self.effective_engine();
        let mut cache = self.cache.borrow_mut();
        let c = &mut *cache;
        match engine {
            Engine::Backtrack => {
                let out = backtrack::search(&self.prog, text, start, false, self.budget);
                match out {
                    Ok(o) => {
                        c.backtrack_steps += o.steps;
                        Ok(o.slots)
                    }
                    Err(e) => {
                        c.backtrack_steps += e.steps;
                        Err(e)
                    }
                }
            }
            Engine::Dfa => {
                let end = match c.fwd.find_end(text, start, earliest) {
                    Ok(None) => return Ok(None),
                    Ok(Some(e)) => e,
                    Err(_) => {
                        c.dfa_gave_up = true;
                        return Ok(c.pike.search(text, start, false, earliest));
                    }
                };
                if earliest {
                    let mut slots = vec![None; self.prog.slots];
                    slots[1] = Some(end);
                    return Ok(Some(slots));
                }
                let begin = match c.rev.find_start(text, end, start) {
                    Ok(Some(s)) => s,
                    Ok(None) => unreachable!("the forward DFA found a match ending at {end}"),
                    Err(_) => {
                        c.dfa_gave_up = true;
                        return Ok(c.pike.search(text, start, false, false));
                    }
                };
                if want_caps && self.prog.slots > 2 {
                    // the DFA has the bounds; the Pike VM fills in the groups
                    return Ok(c.pike.search(text, begin, true, false));
                }
                let mut slots = vec![None; self.prog.slots];
                slots[0] = Some(begin);
                slots[1] = Some(end);
                Ok(Some(slots))
            }
            Engine::PikeVm | Engine::Auto => Ok(c.pike.search(text, start, false, earliest)),
        }
    }

    fn to_match<'t>(text: &'t str, slots: &Slots) -> Match<'t> {
        Match {
            text,
            start: slots[0].unwrap_or(0),
            end: slots[1].unwrap(),
        }
    }

    pub fn try_is_match(&self, text: &str) -> Result<bool, BudgetExceeded> {
        Ok(self.search(text, 0, false, true)?.is_some())
    }

    pub fn try_find_at<'t>(&self, text: &'t str, start: usize) -> Result<Option<Match<'t>>, BudgetExceeded> {
        Ok(self.search(text, start, false, false)?.map(|s| Self::to_match(text, &s)))
    }

    pub fn try_captures_at<'t>(&self, text: &'t str, start: usize) -> Result<Option<Captures<'t>>, BudgetExceeded> {
        Ok(self.search(text, start, true, false)?.map(|s| Captures {
            text,
            groups: slots_to_groups(&s),
            names: self.names.clone(),
        }))
    }

    /// Panics only if a backtracking budget was set and ran out.
    pub fn is_match(&self, text: &str) -> bool {
        self.try_is_match(text).expect("backtracking budget exceeded")
    }

    pub fn find<'t>(&self, text: &'t str) -> Option<Match<'t>> {
        self.find_at(text, 0)
    }

    /// Search from byte `start`, still treating `^` and `\b` by the whole text.
    pub fn find_at<'t>(&self, text: &'t str, start: usize) -> Option<Match<'t>> {
        self.try_find_at(text, start).expect("backtracking budget exceeded")
    }

    pub fn captures<'t>(&self, text: &'t str) -> Option<Captures<'t>> {
        self.captures_at(text, 0)
    }

    pub fn captures_at<'t>(&self, text: &'t str, start: usize) -> Option<Captures<'t>> {
        self.try_captures_at(text, start).expect("backtracking budget exceeded")
    }

    /// Every non-overlapping match, left to right.
    pub fn find_iter<'r, 't>(&'r self, text: &'t str) -> impl Iterator<Item = Match<'t>> + 'r
    where
        't: 'r,
    {
        let mut it = Positions::new(text);
        std::iter::from_fn(move || it.next_with(|t, at| self.find_at(t, at).map(|m| ((m.start, m.end), m))))
    }

    pub fn captures_iter<'r, 't>(&'r self, text: &'t str) -> impl Iterator<Item = Captures<'t>> + 'r
    where
        't: 'r,
    {
        let mut it = Positions::new(text);
        std::iter::from_fn(move || {
            it.next_with(|t, at| {
                self.captures_at(t, at).map(|c| {
                    let m = c.get(0).unwrap();
                    ((m.start, m.end), c)
                })
            })
        })
    }

    /// Replace every match; see [`Captures::expand`] for `$1` and `${name}`.
    pub fn replace_all(&self, text: &str, replacement: &str) -> String {
        self.replacen(text, 0, replacement)
    }

    /// Replace the first match.
    pub fn replace(&self, text: &str, replacement: &str) -> String {
        self.replacen(text, 1, replacement)
    }

    /// Replace the first `limit` matches (0 means all).
    pub fn replacen(&self, text: &str, limit: usize, replacement: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for (i, caps) in self.captures_iter(text).enumerate() {
            if limit > 0 && i >= limit {
                break;
            }
            let m = caps.get(0).unwrap();
            out.push_str(&text[last..m.start]);
            caps.expand(replacement, &mut out);
            last = m.end;
        }
        out.push_str(&text[last..]);
        out
    }

    /// The pieces of `text` between matches.
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        let mut last = 0;
        for m in self.find_iter(text) {
            out.push(&text[last..m.start]);
            last = m.end;
        }
        out.push(&text[last..]);
        out
    }
}

/// Where the next search starts, with the rule that an empty match may not
/// sit right where the previous match ended.
struct Positions<'t> {
    text: &'t str,
    at: usize,
    last_end: Option<usize>,
    done: bool,
}

impl<'t> Positions<'t> {
    fn new(text: &'t str) -> Positions<'t> {
        Positions {
            text,
            at: 0,
            last_end: None,
            done: false,
        }
    }

    fn next_with<T>(&mut self, mut search: impl FnMut(&'t str, usize) -> Option<((usize, usize), T)>) -> Option<T> {
        while !self.done {
            let Some(((s, e), item)) = search(self.text, self.at) else {
                self.done = true;
                return None;
            };
            if s == e && Some(e) == self.last_end {
                // step over one character and look again
                match char_at(self.text, e) {
                    Some(c) => {
                        self.at = e + c.len_utf8();
                        continue;
                    }
                    None => {
                        self.done = true;
                        return None;
                    }
                }
            }
            self.at = e;
            self.last_end = Some(e);
            return Some(item);
        }
        None
    }
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Regex({:?})", self.pattern)
    }
}

impl fmt::Display for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pattern)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_ab(n: usize) -> String {
        let mut seed = 12345u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if (seed >> 16) & 1 == 0 { 'a' } else { 'b' }
            })
            .collect()
    }

    const ENGINES: [Engine; 4] = [Engine::Auto, Engine::Backtrack, Engine::PikeVm, Engine::Dfa];

    fn each(p: &str) -> Vec<Regex> {
        ENGINES
            .iter()
            .map(|&e| RegexBuilder::new(p).engine(e).build().unwrap())
            .collect()
    }

    #[test]
    fn find_and_is_match_on_every_engine() {
        for re in each("[0-9]{4}-[0-9]{2}") {
            assert!(re.is_match("due 2026-12, paid"));
            assert!(!re.is_match("no dates"));
            let m = re.find("due 2026-12, paid").unwrap();
            assert_eq!((m.start(), m.end(), m.as_str()), (4, 11, "2026-12"));
            assert_eq!(m.range(), 4..11);
            assert!(!m.is_empty());
        }
    }

    #[test]
    fn captures_and_names() {
        for re in each(r"(?P<user>\w+)@(?P<host>\w+)\.com") {
            let c = re.captures("mail jn@example.com now").unwrap();
            assert_eq!(&c[0], "jn@example.com");
            assert_eq!(&c["user"], "jn");
            assert_eq!(&c[2], "example");
            assert_eq!(c.name("host").unwrap().start(), 8);
            assert!(c.name("nope").is_none());
            assert_eq!(c.len(), 3);
            assert!(!c.is_empty());
            assert_eq!(c.iter().filter(Option::is_some).count(), 3);
            assert_eq!(re.captures_len(), 3);
            assert_eq!(re.capture_names()[1].as_deref(), Some("user"));
        }
        let re = Regex::new("(a)|(b)").unwrap();
        let c = re.captures("b").unwrap();
        assert!(c.get(1).is_none());
        assert_eq!(c.get(2).unwrap().as_str(), "b");
        assert!(c.get(9).is_none());
    }

    #[test]
    #[should_panic(expected = "no group at index 1")]
    fn index_missing_group_panics() {
        let re = Regex::new("(a)|b").unwrap();
        let c = re.captures("b").unwrap();
        let _ = &c[1];
    }

    #[test]
    #[should_panic(expected = "no group named")]
    fn index_missing_name_panics() {
        let re = Regex::new("a").unwrap();
        let c = re.captures("a").unwrap();
        let _ = &c["x"];
    }

    #[test]
    fn find_iter_and_empty_matches() {
        for re in each("a*") {
            let got: Vec<_> = re.find_iter("baaac").map(|m| m.range()).collect();
            assert_eq!(got, vec![0..0, 1..4, 5..5], "{:?}", re.effective_engine());
        }
        for re in each("") {
            let got: Vec<_> = re.find_iter("é1").map(|m| m.start()).collect();
            assert_eq!(got, vec![0, 2, 3]);
        }
        for re in each("\\d+") {
            let got: Vec<_> = re.find_iter("a1 22 333").map(|m| m.as_str()).collect();
            assert_eq!(got, vec!["1", "22", "333"]);
        }
        let re = Regex::new("x").unwrap();
        assert_eq!(re.find_iter("").count(), 0);
    }

    #[test]
    fn replace_and_expand() {
        let re = Regex::new(r"(?P<y>\d{4})-(?P<m>\d{2})").unwrap();
        assert_eq!(re.replace_all("2026-12 and 2025-01", "$m/$y"), "12/2026 and 01/2025");
        assert_eq!(re.replace("2026-12 and 2025-01", "${m}x"), "12x and 2025-01");
        assert_eq!(re.replacen("1111-11 2222-22 3333-33", 2, "<$1>"), "<1111> <2222> 3333-33");
        assert_eq!(re.replace_all("2026-12", "$$ $2 ${1} $nope $ ${unclosed"), "$ 12 2026  $ ${unclosed");
        assert_eq!(re.replace_all("no dates", "x"), "no dates");
        let ws = Regex::new(" +").unwrap();
        assert_eq!(ws.replace_all("a  b   c", "_"), "a_b_c");
    }

    #[test]
    fn split_pieces() {
        let re = Regex::new(r"\s*,\s*").unwrap();
        assert_eq!(re.split("a , b,c ,"), vec!["a", "b", "c", ""]);
        assert_eq!(re.split(""), vec![""]);
        let re = Regex::new("").unwrap();
        assert_eq!(re.split("ab"), vec!["", "a", "b", ""]);
    }

    #[test]
    fn find_at_keeps_context() {
        let re = Regex::new(r"\bcat").unwrap();
        assert_eq!(re.find_at("concat cat", 3).unwrap().start(), 7);
        let re = Regex::new("^a").unwrap();
        assert!(re.find_at("aa", 1).is_none());
        let caps = Regex::new("(b)").unwrap().captures_at("abab", 2).unwrap();
        assert_eq!(caps.get(1).unwrap().start(), 3);
    }

    #[test]
    fn case_insensitive_builder_and_flag() {
        let re = RegexBuilder::new("hello").case_insensitive(true).build().unwrap();
        assert_eq!(re.find("Say HeLLo").unwrap().as_str(), "HeLLo");
        assert!(Regex::new("(?i)straße").unwrap().is_match("STRAßE"));
    }

    #[test]
    fn literal_prefix_skips_ahead() {
        let re = Regex::new("needle[0-9]").unwrap();
        assert_eq!(re.program().prefix, "needle");
        let hay = format!("{}needle7", "x".repeat(1000));
        assert_eq!(re.find(&hay).unwrap().start(), 1000);
        assert!(re.find("no such thing").is_none());
        assert!(!re.is_match("needle"));
    }

    #[test]
    fn engine_choice_and_fallback() {
        assert_eq!(Regex::new("a+").unwrap().effective_engine(), Engine::Dfa);
        let wb = Regex::new(r"\ba").unwrap();
        assert!(!wb.dfa_supported());
        assert_eq!(wb.effective_engine(), Engine::PikeVm);
        let re = RegexBuilder::new("(?:a|b)*a(?:a|b){12}c")
            .dfa_state_limit(64)
            .build()
            .unwrap();
        assert_eq!(re.effective_engine(), Engine::Dfa);
        let text = random_ab(12_000) + "abbbbbbbbbbbbc";
        let m = re.find(&text).unwrap();
        assert_eq!(m.end(), text.len());
        assert_eq!(re.effective_engine(), Engine::PikeVm, "gave up and fell back");
        assert!(re.dfa_stats().0.cache_clears > 0);
        for e in ENGINES {
            assert_eq!(Engine::parse(e.name()), Some(e));
        }
        assert_eq!(Engine::parse("pike"), Some(Engine::PikeVm));
        assert_eq!(Engine::parse("nfa"), None);
    }

    #[test]
    fn reverse_search_can_give_up_too() {
        // the forward pattern is cheap, but read backwards it needs many states
        let re = RegexBuilder::new("c(?:a|b){12}a(?:a|b)*")
            .dfa_state_limit(64)
            .build()
            .unwrap();
        let text = "c".to_string() + &random_ab(12_000);
        let m = re.find(&text).unwrap();
        assert_eq!((m.start(), m.end()), (0, text.len()));
        assert!(re.dfa_stats().1.cache_clears > 0);
        assert_eq!(re.effective_engine(), Engine::PikeVm);
    }

    #[test]
    fn backtracking_budget() {
        let n = 25;
        let p = format!("{}{}", "a?".repeat(n), "a".repeat(n));
        let text = "a".repeat(n);
        let re = RegexBuilder::new(&p)
            .engine(Engine::Backtrack)
            .backtrack_budget(100_000)
            .build()
            .unwrap();
        assert!(re.try_find_at(&text, 0).is_err());
        assert!(re.try_is_match(&text).is_err());
        assert!(re.try_captures_at(&text, 0).is_err());
        assert!(re.backtrack_steps() >= 300_000);
        let fine = RegexBuilder::new("a+").engine(Engine::Backtrack).build().unwrap();
        assert!(fine.is_match("baa"));
        assert!(fine.backtrack_steps() > 0);
        assert_eq!(Regex::new(&p).unwrap().find(&text).unwrap().end(), n);
    }

    #[test]
    fn errors_and_display() {
        let e = Regex::new("a(").unwrap_err();
        assert!(matches!(e, Error::Parse(_)));
        assert!(e.to_string().contains("unclosed group"));
        let e = RegexBuilder::new("a{100}").size_limit(50).build().unwrap_err();
        assert!(e.to_string().starts_with("regex too big"));
        let re = Regex::new("x+").unwrap();
        assert_eq!(format!("{re} {re:?}"), "x+ Regex(\"x+\")");
        assert_eq!(re.as_str(), "x+");
        assert!(re.ast().groups == 0);
        assert!(re.reverse_program().reverse);
    }
}
