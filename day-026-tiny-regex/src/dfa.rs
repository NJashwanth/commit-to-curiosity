//! A lazy DFA: subset construction done on the fly, one state at a time, as
//! the text asks for it. Each DFA state is the ordered list of NFA threads
//! alive at a position, so a search is one table lookup per character.
//!
//! The forward DFA finds where the leftmost-first match ends. A second DFA,
//! built from the reversed program, walks back from that end to find where
//! the match starts (the longest reverse match is the leftmost start).

use crate::ast::Look;
use crate::classes::contains_in;
use crate::compile::{Inst, Program};
use crate::pikevm::SparseSet;
use std::collections::HashMap;
use std::sync::Arc;

const UNKNOWN: u32 = u32::MAX;
const DEAD: u32 = 0;

/// Default number of states kept before the cache is wiped.
pub const DEFAULT_STATE_LIMIT: usize = 10_000;
/// A search gives up (and the caller falls back to the Pike VM) after this
/// many cache wipes, because the DFA is then slower than simulating the NFA.
pub const MAX_CLEARS: usize = 8;

/// The cache kept thrashing, so the DFA stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaveUp;

impl std::fmt::Display for GaveUp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the lazy DFA's state cache kept filling up")
    }
}

impl std::error::Error for GaveUp {}

/// Counters for `--explain` and the benchmark.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub states_built: usize,
    pub cache_clears: usize,
}

struct State {
    insts: Box<[u32]>,
    is_match: bool,
    /// Whether this state matches at the end of the text (filled lazily).
    eoi_match: Option<bool>,
}

pub struct Dfa {
    prog: Arc<Program>,
    leftmost_first: bool,
    entry: usize,
    boundaries: Vec<char>,
    ascii: [u16; 128],
    nclasses: usize,
    states: Vec<State>,
    map: HashMap<Box<[u32]>, u32>,
    trans: Vec<u32>,
    starts: [u32; 2],
    limit: usize,
    clears_this_search: usize,
    pub stats: Stats,
    seen: SparseSet,
    stack: Vec<usize>,
    scratch: Vec<u32>,
}

impl Dfa {
    /// A forward DFA (leftmost-first, unanchored) or, for a reversed
    /// program, a reverse DFA (longest match, anchored).
    pub fn new(prog: Arc<Program>, state_limit: usize) -> Dfa {
        let boundaries = prog.class_boundaries();
        let mut ascii = [0u16; 128];
        for (b, slot) in ascii.iter_mut().enumerate() {
            *slot = class_of(&boundaries, b as u8 as char) as u16;
        }
        let nclasses = boundaries.len();
        let mut dfa = Dfa {
            leftmost_first: !prog.reverse,
            entry: if prog.reverse { prog.start } else { prog.start_unanchored },
            boundaries,
            ascii,
            nclasses,
            states: Vec::new(),
            map: HashMap::new(),
            trans: Vec::new(),
            starts: [UNKNOWN; 2],
            limit: state_limit.max(4),
            clears_this_search: 0,
            stats: Stats::default(),
            seen: SparseSet::new(prog.insts.len()),
            stack: Vec::new(),
            scratch: Vec::new(),
            prog,
        };
        dfa.reset();
        dfa
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn class_count(&self) -> usize {
        self.nclasses
    }

    fn reset(&mut self) {
        self.states.clear();
        self.map.clear();
        self.trans.clear();
        self.starts = [UNKNOWN; 2];
        // state 0 is the dead state: no threads left
        self.states.push(State {
            insts: Box::new([]),
            is_match: false,
            eoi_match: Some(false),
        });
        self.map.insert(Box::new([]), DEAD);
        self.trans.extend(std::iter::repeat_n(DEAD, self.nclasses));
    }

    #[inline]
    fn class(&self, c: char) -> usize {
        if (c as u32) < 128 {
            self.ascii[c as usize] as usize
        } else {
            class_of(&self.boundaries, c)
        }
    }

    /// Follow empty transitions from `seeds` in priority order. Threads
    /// waiting on an end-of-text assertion stay in the state until we know
    /// whether the text ends here (`eoi`).
    fn closure(&mut self, seeds: &[usize], at_start: bool, eoi: bool) -> (Vec<u32>, bool) {
        let insts = &self.prog.insts;
        let mut out = Vec::new();
        let mut is_match = false;
        self.seen.clear();
        'seeds: for &seed in seeds {
            self.stack.push(seed);
            while let Some(pc) = self.stack.pop() {
                if self.seen.contains(pc) {
                    continue;
                }
                self.seen.insert(pc);
                match &insts[pc] {
                    Inst::Char(_) | Inst::Class(_) => out.push(pc as u32),
                    Inst::Match => {
                        out.push(pc as u32);
                        is_match = true;
                        if self.leftmost_first {
                            // lower priority threads can never win
                            self.stack.clear();
                            break 'seeds;
                        }
                    }
                    Inst::Split(a, b) => {
                        self.stack.push(*b);
                        self.stack.push(*a);
                    }
                    Inst::Jmp(t) => self.stack.push(*t),
                    Inst::Save(_) => self.stack.push(pc + 1),
                    Inst::Look(Look::StartText) => {
                        if at_start {
                            self.stack.push(pc + 1);
                        }
                    }
                    Inst::Look(Look::EndText) => {
                        if eoi {
                            self.stack.push(pc + 1);
                        } else {
                            out.push(pc as u32);
                        }
                    }
                    Inst::Look(_) => unreachable!("program is not DFA-compatible"),
                }
            }
        }
        (out, is_match)
    }

    fn intern(&mut self, insts: Vec<u32>, is_match: bool) -> u32 {
        if let Some(&id) = self.map.get(insts.as_slice()) {
            return id;
        }
        let id = self.states.len() as u32;
        let key: Box<[u32]> = insts.into_boxed_slice();
        self.map.insert(key.clone(), id);
        self.states.push(State {
            insts: key,
            is_match,
            eoi_match: None,
        });
        self.trans.extend(std::iter::repeat_n(UNKNOWN, self.nclasses));
        self.stats.states_built += 1;
        id
    }

    /// Make room if the cache is full, keeping `keep` alive. Returns its new id.
    fn make_room(&mut self, keep: u32) -> Result<u32, GaveUp> {
        if self.states.len() < self.limit {
            return Ok(keep);
        }
        self.clears_this_search += 1;
        self.stats.cache_clears += 1;
        if self.clears_this_search > MAX_CLEARS {
            return Err(GaveUp);
        }
        let insts = self.states[keep as usize].insts.to_vec();
        let is_match = self.states[keep as usize].is_match;
        self.reset();
        Ok(if insts.is_empty() {
            DEAD
        } else {
            self.intern(insts, is_match)
        })
    }

    fn start_state(&mut self, at_start: bool) -> u32 {
        let i = at_start as usize;
        if self.starts[i] == UNKNOWN {
            let (insts, m) = self.closure(&[self.entry], at_start, false);
            self.starts[i] = self.intern(insts, m);
        }
        self.starts[i]
    }

    /// The transition out of `s` on `c`, building the target state if needed.
    #[inline]
    fn next(&mut self, s: u32, c: char) -> Result<u32, GaveUp> {
        let k = self.class(c);
        let t = self.trans[s as usize * self.nclasses + k];
        if t != UNKNOWN {
            return Ok(t);
        }
        self.compute_next(s, c, k)
    }

    fn compute_next(&mut self, s: u32, c: char, k: usize) -> Result<u32, GaveUp> {
        let s = self.make_room(s)?;
        let mut seeds = std::mem::take(&mut self.scratch);
        seeds.clear();
        for &pc in self.states[s as usize].insts.iter() {
            match &self.prog.insts[pc as usize] {
                Inst::Char(want) if *want == c => seeds.push(pc + 1),
                Inst::Class(r) if contains_in(r, c) => seeds.push(pc + 1),
                Inst::Match if self.leftmost_first => break,
                _ => {}
            }
        }
        let seeds_usize: Vec<usize> = seeds.iter().map(|&p| p as usize).collect();
        self.scratch = seeds;
        let (insts, m) = self.closure(&seeds_usize, false, false);
        let t = if insts.is_empty() {
            DEAD
        } else {
            self.intern(insts, m)
        };
        self.trans[s as usize * self.nclasses + k] = t;
        Ok(t)
    }

    /// Whether state `s` matches if the text ends right here. `at_start` is
    /// only true for an empty text, where `$^` can match.
    fn eoi_match(&mut self, s: u32, at_start: bool) -> bool {
        if let (Some(m), false) = (self.states[s as usize].eoi_match, at_start) {
            return m;
        }
        let state = &self.states[s as usize];
        let mut m = state.is_match;
        if !m {
            let seeds: Vec<usize> = state
                .insts
                .iter()
                .filter(|&&pc| matches!(self.prog.insts[pc as usize], Inst::Look(Look::EndText)))
                .map(|&pc| pc as usize + 1)
                .collect();
            m = self.closure(&seeds, at_start, true).1;
        }
        if !at_start {
            self.states[s as usize].eoi_match = Some(m);
        }
        m
    }

    /// Forward search from byte `start`: the end of the leftmost-first match.
    /// With `earliest`, return as soon as any match is known (for `is_match`).
    pub fn find_end(&mut self, text: &str, start: usize, earliest: bool) -> Result<Option<usize>, GaveUp> {
        self.clears_this_search = 0;
        let mut s = self.start_state(start == 0);
        let mut last = None;
        let mut pos = start;
        for c in text[start..].chars() {
            if s == DEAD {
                return Ok(last);
            }
            if self.states[s as usize].is_match {
                last = Some(pos);
                if earliest {
                    return Ok(last);
                }
            }
            s = self.next(s, c)?;
            pos += c.len_utf8();
        }
        if self.eoi_match(s, pos == 0) {
            last = Some(pos);
        }
        Ok(last)
    }

    /// Reverse search (reverse DFA only): from byte `end` back to `floor`,
    /// the smallest start such that the pattern matches `text[start..end]`.
    pub fn find_start(&mut self, text: &str, end: usize, floor: usize) -> Result<Option<usize>, GaveUp> {
        self.clears_this_search = 0;
        // the reversed program's start-of-text is the real end of the text
        let mut s = self.start_state(end == text.len());
        let mut last = None;
        let mut pos = end;
        for c in text[floor..end].chars().rev() {
            if s == DEAD {
                return Ok(last);
            }
            if self.states[s as usize].is_match {
                last = Some(pos);
            }
            s = self.next(s, c)?;
            pos -= c.len_utf8();
        }
        // at the floor: the real start of the text can satisfy `^`
        let m = if floor == 0 {
            self.eoi_match(s, text.is_empty())
        } else {
            self.states[s as usize].is_match
        };
        if m {
            last = Some(pos);
        }
        Ok(last)
    }
}

/// Index of the alphabet class holding `c`: the last boundary <= c.
fn class_of(boundaries: &[char], c: char) -> usize {
    boundaries.partition_point(|&b| b <= c) - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::parse;
    use crate::compile::{compile, compile_with, DEFAULT_SIZE_LIMIT};
    use crate::pikevm::PikeVm;

    fn progs(p: &str) -> (Arc<Program>, Arc<Program>) {
        let ast = parse(p).unwrap();
        (
            Arc::new(compile(&ast.root, ast.groups).unwrap()),
            Arc::new(compile_with(&ast.root, ast.groups, true, DEFAULT_SIZE_LIMIT).unwrap()),
        )
    }

    /// Find with the two DFAs and check against the Pike VM.
    fn find(p: &str, text: &str, from: usize) -> Option<(usize, usize)> {
        let (fwd, rev) = progs(p);
        let mut f = Dfa::new(fwd.clone(), DEFAULT_STATE_LIMIT);
        let mut r = Dfa::new(rev, DEFAULT_STATE_LIMIT);
        let got = f.find_end(text, from, false).unwrap().map(|e| {
            let s = r.find_start(text, e, from).unwrap().expect("reverse finds a start");
            (s, e)
        });
        let pike = PikeVm::new(fwd)
            .search(text, from, false, false)
            .map(|s| (s[0].unwrap(), s[1].unwrap()));
        assert_eq!(got, pike, "{p:?} on {text:?} from {from}");
        let any = f.find_end(text, from, true).unwrap();
        assert_eq!(any.is_some(), got.is_some());
        got
    }

    #[test]
    fn finds_like_the_pike_vm() {
        assert_eq!(find("abc", "xxabcxx", 0), Some((2, 5)));
        assert_eq!(find("a|ab", "ab", 0), Some((0, 1)));
        assert_eq!(find("ab|a", "ab", 0), Some((0, 2)));
        assert_eq!(find("a+", "baaab", 0), Some((1, 4)));
        assert_eq!(find("a+?", "baaab", 0), Some((1, 2)));
        assert_eq!(find("a*", "baa", 0), Some((0, 0)));
        assert_eq!(find("[0-9]+(?:\\.[0-9]+)?", "pi is 3.14!", 0), Some((6, 10)));
        assert_eq!(find("x", "abc", 0), None);
        assert_eq!(find("", "", 0), Some((0, 0)));
        assert_eq!(find("é+", "aééb", 0), Some((1, 5)));
        assert_eq!(find("[^a]", "aaa☺", 0), Some((3, 6)));
        assert_eq!(find("(a|b)*abb", "babababb", 0), Some((0, 8)));
        assert_eq!(find("b", "abab", 2), Some((3, 4)));
    }

    #[test]
    fn anchors() {
        assert_eq!(find("^a", "aa", 0), Some((0, 1)));
        assert_eq!(find("^a", "aa", 1), None);
        assert_eq!(find("a$", "aa", 0), Some((1, 2)));
        assert_eq!(find("^$", "", 0), Some((0, 0)));
        assert_eq!(find("^$", "a", 0), None);
        assert_eq!(find("$", "ab", 0), Some((2, 2)));
        assert_eq!(find("a|b$", "cb", 0), Some((1, 2)));
        assert_eq!(find("(?:a$|ab)", "ab", 0), Some((0, 2)));
        assert_eq!(find("(?:$|a)*", "aa", 0), Some((0, 2)));
        assert_eq!(find("^(?:ab)*$", "ababab", 0), Some((0, 6)));
        assert_eq!(find("^(?:ab)*$", "ababa", 0), None);
        assert_eq!(find("\\Ab|a\\z", "bxa", 0), Some((0, 1)));
        assert_eq!(find("(?:^|x)a", "xa", 1), None);
        assert_eq!(find("$^", "", 0), Some((0, 0)));
        assert_eq!(find("$^", "a", 0), None);
        assert_eq!(find("(?:$^)+a?", "", 0), Some((0, 0)));
    }

    #[test]
    fn class_table_covers_unicode() {
        let (fwd, _) = progs("[a-c☺]");
        let d = Dfa::new(fwd.clone(), 100);
        // classes: \0.., a..c, d..(☺-1), ☺, after ☺
        assert_eq!(d.class_count(), 5);
        assert_eq!(d.class('b'), d.class('a'));
        assert_ne!(d.class('d'), d.class('c'));
        assert_eq!(d.class('☺'), 3);
        assert_eq!(d.class('\u{10FFFF}'), 4);
    }

    #[test]
    fn states_are_cached_and_reused() {
        let (fwd, _) = progs("[a-z]+ing");
        let mut d = Dfa::new(fwd.clone(), DEFAULT_STATE_LIMIT);
        let text = "the singing ringing thing ".repeat(50);
        let first = d.find_end(&text, 0, false).unwrap();
        let built = d.stats.states_built;
        assert_eq!(d.find_end(&text, 0, false).unwrap(), first);
        assert_eq!(d.stats.states_built, built, "second search builds nothing new");
        assert!(d.state_count() < 20);
    }

    #[test]
    fn exploding_patterns_wipe_the_cache_then_give_up() {
        // (a|b)*a(a|b){12} needs about 2^13 states
        let (fwd, _) = progs("(?:a|b)*a(?:a|b){12}c");
        let mut d = Dfa::new(fwd.clone(), 64);
        let mut seed = 12345u32;
        let text: String = (0..20_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if (seed >> 16) & 1 == 0 { 'a' } else { 'b' }
            })
            .collect();
        assert_eq!(d.find_end(&text, 0, false), Err(GaveUp));
        assert!(d.stats.cache_clears > MAX_CLEARS);
        assert!(GaveUp.to_string().contains("cache"));
        // a bigger cache, or a short text, just works
        let mut d = Dfa::new(fwd.clone(), 1_000_000);
        assert_eq!(d.find_end(&text, 0, false), Ok(None));
        let mut small = Dfa::new(fwd.clone(), 64);
        assert_eq!(small.find_end("ab", 0, false), Ok(None));
    }

    #[test]
    fn a_wipe_mid_search_keeps_the_answer() {
        let (fwd, _) = progs("(?:a|b)*a(?:a|b){4}c");
        let mut d = Dfa::new(fwd.clone(), 8);
        let text = format!("{}abbbbc", "ab".repeat(3));
        assert_eq!(d.find_end(&text, 0, false), Ok(Some(text.len())));
        assert!(d.stats.cache_clears >= 1);
    }

    #[test]
    fn reverse_search_respects_the_floor() {
        let (_, rev) = progs("a+");
        let mut r = Dfa::new(rev.clone(), DEFAULT_STATE_LIMIT);
        assert_eq!(r.find_start("aaaa", 4, 0), Ok(Some(0)));
        assert_eq!(r.find_start("aaaa", 4, 2), Ok(Some(2)));
        assert_eq!(r.find_start("baaa", 4, 0), Ok(Some(1)));
        assert_eq!(r.find_start("bbbb", 4, 0), Ok(None));
    }
}
