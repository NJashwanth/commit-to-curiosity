//! AST to a Thompson NFA, stored as a small instruction program.
//!
//! Every engine runs the same program. `Split(x, y)` tries `x` before `y`,
//! which is how greedy, lazy and leftmost-first alternation are encoded.

use crate::ast::{Look, Node};
use std::fmt;

/// Default cap on the number of instructions, so `(a{1000}){1000}` fails fast.
pub const DEFAULT_SIZE_LIMIT: usize = 200_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inst {
    /// Consume exactly this character.
    Char(char),
    /// Consume one character inside these sorted ranges.
    Class(Box<[(char, char)]>),
    /// Fork: try the first target, then the second.
    Split(usize, usize),
    Jmp(usize),
    /// Record the current position in a capture slot.
    Save(usize),
    /// A zero-width assertion.
    Look(Look),
    Match,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub insts: Vec<Inst>,
    /// Entry point for an anchored search.
    pub start: usize,
    /// Entry point that first skips any prefix lazily (`(?s:.)*?`), used by the DFA.
    pub start_unanchored: usize,
    /// Two capture slots per group, group 0 included.
    pub slots: usize,
    /// A literal every match must start with (empty when unknown).
    pub prefix: String,
    /// Whether the program was compiled to read text backwards.
    pub reverse: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    TooBig { limit: usize },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::TooBig { limit } => {
                write!(f, "compiled program is larger than {limit} instructions")
            }
        }
    }
}

impl std::error::Error for CompileError {}

struct Compiler {
    insts: Vec<Inst>,
    limit: usize,
    reverse: bool,
}

/// Compile a forward program with the default size limit.
pub fn compile(node: &Node, groups: usize) -> Result<Program, CompileError> {
    compile_with(node, groups, false, DEFAULT_SIZE_LIMIT)
}

/// Compile a program; `reverse` builds the mirror image used to find match starts.
pub fn compile_with(
    node: &Node,
    groups: usize,
    reverse: bool,
    limit: usize,
) -> Result<Program, CompileError> {
    let mut c = Compiler {
        insts: Vec::new(),
        limit,
        reverse,
    };
    if !reverse {
        c.push(Inst::Save(0))?;
    }
    c.node(node)?;
    if !reverse {
        c.push(Inst::Save(1))?;
    }
    c.push(Inst::Match)?;
    // unanchored entry: U: split(start, A); A: any; jmp U
    let u = c.insts.len();
    c.push(Inst::Split(0, u + 1))?;
    c.push(Inst::Class(vec![('\0', crate::classes::MAX_CHAR)].into_boxed_slice()))?;
    c.push(Inst::Jmp(u))?;
    Ok(Program {
        insts: c.insts,
        start: 0,
        start_unanchored: u,
        slots: 2 * (groups + 1),
        prefix: if reverse { String::new() } else { literal_prefix(node).0 },
        reverse,
    })
}

impl Compiler {
    fn push(&mut self, inst: Inst) -> Result<usize, CompileError> {
        if self.insts.len() >= self.limit {
            return Err(CompileError::TooBig { limit: self.limit });
        }
        self.insts.push(inst);
        Ok(self.insts.len() - 1)
    }

    fn pc(&self) -> usize {
        self.insts.len()
    }

    fn patch_split(&mut self, at: usize, first: usize, second: usize) {
        self.insts[at] = Inst::Split(first, second);
    }

    fn node(&mut self, node: &Node) -> Result<(), CompileError> {
        match node {
            Node::Empty => {}
            Node::Literal(c) => {
                self.push(Inst::Char(*c))?;
            }
            Node::Class(cls) => {
                let inst = match cls.as_single() {
                    Some(c) => Inst::Char(c),
                    None => Inst::Class(cls.ranges().to_vec().into_boxed_slice()),
                };
                self.push(inst)?;
            }
            Node::Look(l) => {
                let l = if self.reverse { l.reversed() } else { *l };
                self.push(Inst::Look(l))?;
            }
            Node::Capture { index, node, .. } => {
                if self.reverse {
                    self.node(node)?;
                } else {
                    self.push(Inst::Save(2 * index))?;
                    self.node(node)?;
                    self.push(Inst::Save(2 * index + 1))?;
                }
            }
            Node::Concat(items) => {
                if self.reverse {
                    for item in items.iter().rev() {
                        self.node(item)?;
                    }
                } else {
                    for item in items {
                        self.node(item)?;
                    }
                }
            }
            Node::Alt(branches) => {
                // split L1, next; L1: e1; jmp end; next: split L2, ... ; last: en
                let mut jumps = Vec::new();
                for (i, b) in branches.iter().enumerate() {
                    if i + 1 < branches.len() {
                        let split = self.push(Inst::Split(0, 0))?;
                        self.node(b)?;
                        jumps.push(self.push(Inst::Jmp(0))?);
                        let next = self.pc();
                        self.patch_split(split, split + 1, next);
                    } else {
                        self.node(b)?;
                    }
                }
                let end = self.pc();
                for j in jumps {
                    self.insts[j] = Inst::Jmp(end);
                }
            }
            Node::Repeat {
                node,
                min,
                max,
                greedy,
            } => {
                match max {
                    None if *min == 0 && node.nullable() => {
                        // x* as (x+)? so an empty first iteration still counts
                        let s = self.push(Inst::Split(0, 0))?;
                        self.plus(node, *greedy)?;
                        let out = self.pc();
                        let (a, b) = if *greedy { (s + 1, out) } else { (out, s + 1) };
                        self.patch_split(s, a, b);
                    }
                    None if *min == 0 => self.star(node, *greedy)?,
                    None => {
                        for _ in 1..*min {
                            self.node(node)?;
                        }
                        self.plus(node, *greedy)?;
                    }
                    Some(max) => {
                        for _ in 0..*min {
                            self.node(node)?;
                        }
                        // each optional copy is only tried if the previous one matched
                        let mut splits = Vec::new();
                        for _ in *min..*max {
                            splits.push(self.push(Inst::Split(0, 0))?);
                            self.node(node)?;
                        }
                        let end = self.pc();
                        for s in splits {
                            let (a, b) = if *greedy { (s + 1, end) } else { (end, s + 1) };
                            self.patch_split(s, a, b);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// L: split body, out; body: e; jmp L; out:  (only for non-empty e)
    fn star(&mut self, node: &Node, greedy: bool) -> Result<(), CompileError> {
        let l = self.push(Inst::Split(0, 0))?;
        self.node(node)?;
        self.push(Inst::Jmp(l))?;
        let out = self.pc();
        let (a, b) = if greedy { (l + 1, out) } else { (out, l + 1) };
        self.patch_split(l, a, b);
        Ok(())
    }

    /// B: e; split B, out
    ///
    /// Engines stop a thread that comes back to the same instruction without
    /// consuming anything, so an empty `e` cannot loop forever.
    fn plus(&mut self, node: &Node, greedy: bool) -> Result<(), CompileError> {
        let b = self.pc();
        self.node(node)?;
        let l = self.push(Inst::Split(0, 0))?;
        let out = l + 1;
        let (x, y) = if greedy { (b, out) } else { (out, b) };
        self.patch_split(l, x, y);
        Ok(())
    }
}

/// The literal text every match must begin with, and whether `node` is
/// exactly that literal (so a following sibling can extend it).
pub fn literal_prefix(node: &Node) -> (String, bool) {
    match node {
        Node::Empty | Node::Look(_) => (String::new(), true),
        Node::Literal(c) => (c.to_string(), true),
        Node::Capture { node, .. } => literal_prefix(node),
        Node::Concat(items) => {
            let mut s = String::new();
            for item in items {
                let (p, complete) = literal_prefix(item);
                s.push_str(&p);
                if !complete {
                    return (s, false);
                }
            }
            (s, true)
        }
        Node::Repeat { node, min, .. } if *min > 0 => (literal_prefix(node).0, false),
        _ => (String::new(), false),
    }
}

impl Program {
    /// Whether the lazy DFA can run this program. It handles text anchors
    /// but not assertions that need to see the previous character.
    pub fn dfa_supported(&self) -> bool {
        !self.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Look(Look::StartLine | Look::EndLine | Look::WordBoundary | Look::NotWordBoundary)
            )
        })
    }

    /// Every character-class boundary in the program, as sorted `lo` values.
    /// Characters between two boundaries behave identically, so the DFA only
    /// needs one transition per gap.
    pub fn class_boundaries(&self) -> Vec<char> {
        let mut b = vec!['\0'];
        let mut add = |lo: char, hi: char| {
            b.push(lo);
            if let Some(n) = crate::classes::next_char(hi) {
                b.push(n);
            }
        };
        for inst in &self.insts {
            match inst {
                Inst::Char(c) => add(*c, *c),
                Inst::Class(r) => r.iter().for_each(|&(lo, hi)| add(lo, hi)),
                _ => {}
            }
        }
        b.sort_unstable();
        b.dedup();
        b
    }
}

fn show_char(c: char) -> String {
    crate::classes::CharClass::single(c)
        .to_string()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string()
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (pc, inst) in self.insts.iter().enumerate() {
            let marker = if pc == self.start {
                ">"
            } else if pc == self.start_unanchored {
                "*"
            } else {
                " "
            };
            let text = match inst {
                Inst::Char(c) => format!("char {}", show_char(*c)),
                Inst::Class(r) => {
                    format!("class {}", crate::classes::CharClass::new(r.to_vec()))
                }
                Inst::Split(a, b) => format!("split {a}, {b}"),
                Inst::Jmp(t) => format!("jmp {t}"),
                Inst::Save(s) => format!("save {s}"),
                Inst::Look(l) => format!("assert {}", l.name()),
                Inst::Match => "match".to_string(),
            };
            writeln!(f, "{marker}{pc:>4}  {text}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::parse;

    fn prog(p: &str) -> Program {
        let ast = parse(p).unwrap();
        compile(&ast.root, ast.groups).unwrap()
    }

    fn body(p: &str) -> Vec<Inst> {
        let pr = prog(p);
        // drop save 0 at the front and save 1, match and the unanchored tail
        pr.insts[1..pr.start_unanchored - 2].to_vec()
    }

    #[test]
    fn literal_and_concat() {
        assert_eq!(body("ab"), vec![Inst::Char('a'), Inst::Char('b')]);
        let p = prog("a");
        assert_eq!(p.insts.len(), 7);
        assert_eq!(p.insts[0], Inst::Save(0));
        assert_eq!(p.insts[3], Inst::Match);
        assert_eq!(p.slots, 2);
        assert_eq!(p.insts[4], Inst::Split(0, 5));
    }

    #[test]
    fn alternation_layout() {
        // 1: split 2,4  2: a  3: jmp 7  4: split 5,7?  -> check structure by targets
        let b = body("a|b|c");
        assert_eq!(
            b,
            vec![
                Inst::Split(2, 4),
                Inst::Char('a'),
                Inst::Jmp(8),
                Inst::Split(5, 7),
                Inst::Char('b'),
                Inst::Jmp(8),
                Inst::Char('c'),
            ]
        );
    }

    #[test]
    fn greedy_and_lazy_star() {
        assert_eq!(body("a*"), vec![Inst::Split(2, 4), Inst::Char('a'), Inst::Jmp(1)]);
        assert_eq!(body("a*?"), vec![Inst::Split(4, 2), Inst::Char('a'), Inst::Jmp(1)]);
    }

    #[test]
    fn plus_and_counted() {
        assert_eq!(body("a+"), vec![Inst::Char('a'), Inst::Split(1, 3)]);
        assert_eq!(body("a+?"), vec![Inst::Char('a'), Inst::Split(3, 1)]);
        assert_eq!(
            body("a{2,}"),
            vec![Inst::Char('a'), Inst::Char('a'), Inst::Split(2, 4)]
        );
        assert_eq!(
            body("a{1,3}"),
            vec![
                Inst::Char('a'),
                Inst::Split(3, 6),
                Inst::Char('a'),
                Inst::Split(5, 6),
                Inst::Char('a'),
            ]
        );
        assert_eq!(body("a??"), vec![Inst::Split(3, 2), Inst::Char('a')]);
        assert_eq!(body("a{2}"), vec![Inst::Char('a'), Inst::Char('a')]);
    }

    #[test]
    fn nullable_star_is_an_optional_plus() {
        // (?:a?)* is (?:(?:a?)+)? so an empty first pass still counts
        assert_eq!(
            body("(?:a?)*"),
            vec![
                Inst::Split(2, 5),
                Inst::Split(3, 4),
                Inst::Char('a'),
                Inst::Split(2, 5),
            ]
        );
        assert_eq!(
            body("(?:a?)*?"),
            vec![
                Inst::Split(5, 2),
                Inst::Split(3, 4),
                Inst::Char('a'),
                Inst::Split(5, 2),
            ]
        );
    }

    #[test]
    fn captures_and_classes() {
        let p = prog("(x)[0-9]");
        assert_eq!(p.slots, 4);
        assert_eq!(
            p.insts[1..5].to_vec(),
            vec![
                Inst::Save(2),
                Inst::Char('x'),
                Inst::Save(3),
                Inst::Class(vec![('0', '9')].into_boxed_slice())
            ]
        );
    }

    #[test]
    fn reverse_program_mirrors_order_and_anchors() {
        let ast = parse("^(ab)c$").unwrap();
        let r = compile_with(&ast.root, ast.groups, true, DEFAULT_SIZE_LIMIT).unwrap();
        assert!(r.reverse);
        assert_eq!(
            r.insts[..6].to_vec(),
            vec![
                Inst::Look(Look::StartText),
                Inst::Char('c'),
                Inst::Char('b'),
                Inst::Char('a'),
                Inst::Look(Look::EndText),
                Inst::Match
            ]
        );
        assert_eq!(r.prefix, "");
    }

    #[test]
    fn size_limit() {
        let ast = parse("(a{1000}){1000}").unwrap();
        let err = compile(&ast.root, ast.groups).unwrap_err();
        assert_eq!(err, CompileError::TooBig { limit: DEFAULT_SIZE_LIMIT });
        assert!(err.to_string().contains("200000"));
    }

    #[test]
    fn prefixes() {
        assert_eq!(prog("hello\\d").prefix, "hello");
        assert_eq!(prog("\\bfoo(bar)+x").prefix, "foobar");
        assert_eq!(prog("(ab)c").prefix, "abc");
        assert_eq!(prog("a|b").prefix, "");
        assert_eq!(prog("ab*").prefix, "a");
        assert_eq!(prog("(?i)ab").prefix, "");
    }

    #[test]
    fn dfa_support() {
        assert!(prog("^a+$").dfa_supported());
        assert!(!prog("\\bx").dfa_supported());
        assert!(!prog("(?m)^x").dfa_supported());
    }

    #[test]
    fn boundaries_split_the_alphabet() {
        let b = prog("[b-d]x").class_boundaries();
        // 0, then the full-range class from the unanchored tail adds nothing new
        assert_eq!(b, vec!['\0', 'b', 'e', 'x', 'y']);
    }

    #[test]
    fn display_lists_instructions() {
        let shown = prog("(?P<n>a|\\d)*?\\b").to_string();
        assert!(shown.contains(">   0  save 0"), "{shown}");
        assert!(shown.contains("class [0-9]"));
        assert!(shown.contains("assert word-boundary"));
        assert!(shown.contains("match"));
        assert!(shown.contains("class [any]"));
        assert!(shown.lines().any(|l| l.starts_with('*')));
        assert!(prog("\\n").to_string().contains("char \\n"));
    }
}
