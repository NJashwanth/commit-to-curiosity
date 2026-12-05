//! The Pike VM: simulate every NFA thread in lock step, one character at a
//! time, so the work is O(text length x program size) with no backtracking.
//! Threads are kept in priority order, which gives the same leftmost-first
//! answers (captures included) as a backtracker.

use crate::classes::contains_in;
use crate::compile::{Inst, Program};
use crate::input::{char_at, look_matches};
use std::sync::Arc;

/// A set of pcs that remembers insertion order, with O(1) insert, lookup and clear.
pub struct SparseSet {
    dense: Vec<usize>,
    sparse: Vec<usize>,
}

impl SparseSet {
    pub fn new(capacity: usize) -> SparseSet {
        SparseSet {
            dense: Vec::with_capacity(capacity),
            sparse: vec![0; capacity],
        }
    }

    #[inline]
    pub fn contains(&self, v: usize) -> bool {
        let i = self.sparse[v];
        i < self.dense.len() && self.dense[i] == v
    }

    #[inline]
    pub fn insert(&mut self, v: usize) {
        self.sparse[v] = self.dense.len();
        self.dense.push(v);
    }

    pub fn clear(&mut self) {
        self.dense.clear();
    }

    pub fn len(&self) -> usize {
        self.dense.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &usize> {
        self.dense.iter()
    }
}

struct Threads {
    set: SparseSet,
    /// Capture slots for each pc, `slots` wide.
    caps: Vec<Option<usize>>,
}

enum Frame {
    Explore(usize),
    Restore(usize, Option<usize>),
}

/// Reusable memory for searches with one program.
pub struct PikeVm {
    prog: Arc<Program>,
    clist: Threads,
    nlist: Threads,
    stack: Vec<Frame>,
    scratch: Vec<Option<usize>>,
}

impl PikeVm {
    pub fn new(prog: Arc<Program>) -> PikeVm {
        let n = prog.insts.len();
        let threads = || Threads {
            set: SparseSet::new(n),
            caps: vec![None; n * prog.slots],
        };
        PikeVm {
            clist: threads(),
            nlist: threads(),
            stack: Vec::new(),
            scratch: vec![None; prog.slots],
            prog,
        }
    }

    /// Search from byte `start`. With `earliest`, stop at the first match
    /// found (enough for `is_match`); otherwise return the leftmost-first match.
    pub fn search(
        &mut self,
        text: &str,
        start: usize,
        anchored: bool,
        earliest: bool,
    ) -> Option<Vec<Option<usize>>> {
        let nslots = self.prog.slots;
        self.clist.set.clear();
        self.nlist.set.clear();
        let mut matched: Option<Vec<Option<usize>>> = None;
        let mut pos = start;
        loop {
            if matched.is_none() && (!anchored || pos == start) {
                // a new thread starting here has the lowest priority
                self.scratch.iter_mut().for_each(|s| *s = None);
                let mut caps = std::mem::take(&mut self.scratch);
                Self::add(&self.prog, &mut self.stack, &mut self.clist, self.prog.start, pos, text, &mut caps);
                self.scratch = caps;
            }
            if self.clist.set.is_empty() {
                break;
            }
            let c = char_at(text, pos);
            let next = pos + c.map_or(0, char::len_utf8);
            for i in 0..self.clist.set.len() {
                let pc = self.clist.set.dense[i];
                let advance = match (&self.prog.insts[pc], c) {
                    (Inst::Char(want), Some(c)) => *want == c,
                    (Inst::Class(ranges), Some(c)) => contains_in(ranges, c),
                    (Inst::Match, _) => {
                        let caps = self.clist.caps[pc * nslots..(pc + 1) * nslots].to_vec();
                        if earliest {
                            return Some(caps);
                        }
                        matched = Some(caps);
                        // lower priority threads can only give worse matches
                        break;
                    }
                    _ => false,
                };
                if advance {
                    let mut caps = std::mem::take(&mut self.scratch);
                    caps.copy_from_slice(&self.clist.caps[pc * nslots..(pc + 1) * nslots]);
                    Self::add(&self.prog, &mut self.stack, &mut self.nlist, pc + 1, next, text, &mut caps);
                    self.scratch = caps;
                }
            }
            if c.is_none() {
                break;
            }
            std::mem::swap(&mut self.clist, &mut self.nlist);
            self.nlist.set.clear();
            pos = next;
        }
        matched
    }

    /// Follow every empty transition from `pc` and record the threads that
    /// consume a character or match, keeping priority order.
    fn add(
        prog: &Program,
        stack: &mut Vec<Frame>,
        list: &mut Threads,
        pc: usize,
        pos: usize,
        text: &str,
        caps: &mut [Option<usize>],
    ) {
        let nslots = prog.slots;
        stack.push(Frame::Explore(pc));
        while let Some(frame) = stack.pop() {
            let mut pc = match frame {
                Frame::Restore(s, old) => {
                    caps[s] = old;
                    continue;
                }
                Frame::Explore(pc) => pc,
            };
            loop {
                if list.set.contains(pc) {
                    break;
                }
                list.set.insert(pc);
                match &prog.insts[pc] {
                    Inst::Char(_) | Inst::Class(_) | Inst::Match => {
                        list.caps[pc * nslots..(pc + 1) * nslots].copy_from_slice(caps);
                        break;
                    }
                    Inst::Split(a, b) => {
                        stack.push(Frame::Explore(*b));
                        pc = *a;
                    }
                    Inst::Jmp(t) => pc = *t,
                    Inst::Save(s) => {
                        stack.push(Frame::Restore(*s, caps[*s]));
                        caps[*s] = Some(pos);
                        pc += 1;
                    }
                    Inst::Look(l) => {
                        if !look_matches(*l, text, pos) {
                            break;
                        }
                        pc += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::parse;
    use crate::backtrack;
    use crate::compile::compile;
    use crate::input::slots_to_groups;

    type Groups = Vec<Option<(usize, usize)>>;

    fn both(pattern: &str, text: &str) -> Option<Groups> {
        let ast = parse(pattern).unwrap();
        let prog = compile(&ast.root, ast.groups).unwrap();
        let prog = Arc::new(prog);
        let pike = PikeVm::new(prog.clone()).search(text, 0, false, false).map(|s| slots_to_groups(&s));
        let bt = backtrack::search(&prog, text, 0, false, u64::MAX)
            .unwrap()
            .slots
            .map(|s| slots_to_groups(&s));
        assert_eq!(pike, bt, "engines disagree on {pattern:?} / {text:?}");
        pike
    }

    fn whole(pattern: &str, text: &str) -> Option<(usize, usize)> {
        both(pattern, text).map(|g| g[0].unwrap())
    }

    #[test]
    fn basics() {
        assert_eq!(whole("abc", "xxabcxx"), Some((2, 5)));
        assert_eq!(whole("abc", "ab"), None);
        assert_eq!(whole("", "abc"), Some((0, 0)));
        assert_eq!(whole("a|ab", "ab"), Some((0, 1)));
        assert_eq!(whole("ab|a", "ab"), Some((0, 2)));
        assert_eq!(whole("a*", "aaab"), Some((0, 3)));
        assert_eq!(whole("a*?", "aaab"), Some((0, 0)));
        assert_eq!(whole("a+?b", "aaab"), Some((0, 4)));
        assert_eq!(whole("x*", "aaa"), Some((0, 0)));
        assert_eq!(whole("[0-9]+", "ab 123 c"), Some((3, 6)));
        assert_eq!(whole("é+", "aéé"), Some((1, 5)));
        assert_eq!(whole(".", "\n\nz"), Some((2, 3)));
        assert_eq!(whole("(?s).", "\nz"), Some((0, 1)));
    }

    #[test]
    fn anchors_and_boundaries() {
        assert_eq!(whole("^b", "ab"), None);
        assert_eq!(whole("b$", "ab"), Some((1, 2)));
        assert_eq!(whole("(?m)^b$", "a\nb\nc"), Some((2, 3)));
        assert_eq!(whole("\\bcat\\b", "concat cat"), Some((7, 10)));
        assert_eq!(whole("\\Bcat", "cat concat"), Some((7, 10)));
        assert_eq!(whole("$", "abc"), Some((3, 3)));
    }

    #[test]
    fn captures() {
        assert_eq!(
            both("(a+)(b+)?", "aab"),
            Some(vec![Some((0, 3)), Some((0, 2)), Some((2, 3))])
        );
        assert_eq!(both("(a)|(b)", "b"), Some(vec![Some((0, 1)), None, Some((0, 1))]));
        // the last iteration wins
        assert_eq!(both("(?:(a)|b)+", "ab"), Some(vec![Some((0, 2)), Some((0, 1))]));
        assert_eq!(both("(a*)+", "b"), Some(vec![Some((0, 0)), Some((0, 0))]));
        assert_eq!(both("(a|)*", ""), Some(vec![Some((0, 0)), Some((0, 0))]));
        assert_eq!(both("(a?)*?b", "ab"), Some(vec![Some((0, 2)), Some((0, 1))]));
        assert_eq!(both("(?:(a)|(a))*", "a"), Some(vec![Some((0, 1)), Some((0, 1)), None]));
    }

    #[test]
    fn empty_loops_terminate() {
        assert_eq!(whole("(a*)*", "aaa"), Some((0, 3)));
        assert_eq!(whole("(a*)*b", "aaab"), Some((0, 4)));
        assert_eq!(whole("(?:a?)*?c", "aac"), Some((0, 3)));
        assert_eq!(whole("(|a)+", "aa"), Some((0, 0)));
        assert_eq!(whole("(?:|a)+?a", "aa"), Some((0, 1)));
        assert_eq!(whole("(?:a|)+", "aa"), Some((0, 2)));
        assert_eq!(whole("(?:$|a)*", "aa"), Some((0, 2)));
        assert_eq!(whole("(?:a*){2,}", "aa"), Some((0, 2)));
    }

    #[test]
    fn anchored_search() {
        let ast = parse("b+").unwrap();
        let prog = Arc::new(compile(&ast.root, ast.groups).unwrap());
        let mut vm = PikeVm::new(prog.clone());
        assert!(vm.search("abb", 0, true, false).is_none());
        assert_eq!(vm.search("abb", 1, true, false).unwrap()[..2], [Some(1), Some(3)]);
        assert_eq!(vm.search("abb", 1, false, true).unwrap()[..2], [Some(1), Some(2)]);
        assert!(backtrack::search(&prog, "abb", 0, true, u64::MAX).unwrap().slots.is_none());
        assert!(backtrack::search(&prog, "", 0, false, u64::MAX).unwrap().slots.is_none());
    }

    #[test]
    fn backtracker_blows_up_and_pike_does_not() {
        let n = 22;
        let pattern = format!("{}{}", "a?".repeat(n), "a".repeat(n));
        let text = "a".repeat(n);
        let ast = parse(&pattern).unwrap();
        let prog = compile(&ast.root, ast.groups).unwrap();
        let err = backtrack::search(&prog, &text, 0, false, 1_000_000).unwrap_err();
        assert_eq!(err.steps, 1_000_000);
        assert!(err.to_string().contains("1000000"));
        let m = PikeVm::new(Arc::new(prog)).search(&text, 0, false, false).unwrap();
        assert_eq!(m[..2], [Some(0), Some(n)]);
        // small n still finishes, and the step count grows fast
        let small = |n: usize| {
            let p = format!("{}{}", "a?".repeat(n), "a".repeat(n));
            let ast = parse(&p).unwrap();
            let prog = compile(&ast.root, ast.groups).unwrap();
            backtrack::search(&prog, &"a".repeat(n), 0, false, u64::MAX).unwrap().steps
        };
        assert!(small(12) > 30 * small(7));
    }

    #[test]
    fn sparse_set() {
        let mut s = SparseSet::new(8);
        assert!(s.is_empty());
        s.insert(5);
        s.insert(2);
        assert!(s.contains(5) && s.contains(2) && !s.contains(3));
        assert_eq!(s.iter().copied().collect::<Vec<_>>(), vec![5, 2]);
        assert_eq!(s.len(), 2);
        s.clear();
        assert!(!s.contains(5));
    }
}
