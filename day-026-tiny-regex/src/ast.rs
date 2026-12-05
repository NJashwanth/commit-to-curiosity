//! Pattern text to an abstract syntax tree, with errors that point at the problem.

use crate::classes::CharClass;
use std::fmt;

/// Largest count allowed in `{n,m}`.
pub const MAX_REPEAT: u32 = 1000;

/// Zero-width assertions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Look {
    /// `\A`, or `^` without `(?m)`
    StartText,
    /// `\z`, or `$` without `(?m)`
    EndText,
    /// `^` with `(?m)`
    StartLine,
    /// `$` with `(?m)`
    EndLine,
    /// `\b`
    WordBoundary,
    /// `\B`
    NotWordBoundary,
}

impl Look {
    /// The same assertion seen while reading the text backwards.
    pub fn reversed(self) -> Look {
        match self {
            Look::StartText => Look::EndText,
            Look::EndText => Look::StartText,
            Look::StartLine => Look::EndLine,
            Look::EndLine => Look::StartLine,
            other => other,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Look::StartText => "start-of-text",
            Look::EndText => "end-of-text",
            Look::StartLine => "start-of-line",
            Look::EndLine => "end-of-line",
            Look::WordBoundary => "word-boundary",
            Look::NotWordBoundary => "not-word-boundary",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    /// Matches the empty string.
    Empty,
    Literal(char),
    Class(CharClass),
    Look(Look),
    /// A capturing group, with its index (1-based) and optional name.
    Capture {
        index: usize,
        name: Option<String>,
        node: Box<Node>,
    },
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
}

impl Node {
    /// Whether this node can match the empty string.
    pub fn nullable(&self) -> bool {
        match self {
            Node::Empty | Node::Look(_) => true,
            Node::Literal(_) | Node::Class(_) => false,
            Node::Capture { node, .. } => node.nullable(),
            Node::Concat(nodes) => nodes.iter().all(Node::nullable),
            Node::Alt(nodes) => nodes.iter().any(Node::nullable),
            Node::Repeat { node, min, .. } => *min == 0 || node.nullable(),
        }
    }

    /// An indented tree, one node per line.
    pub fn pretty(&self) -> String {
        let mut out = String::new();
        self.pretty_into(&mut out, 0);
        out
    }

    fn pretty_into(&self, out: &mut String, depth: usize) {
        let pad = "  ".repeat(depth);
        match self {
            Node::Empty => out.push_str(&format!("{pad}empty\n")),
            Node::Literal(c) => out.push_str(&format!("{pad}literal {c:?}\n")),
            Node::Class(c) => out.push_str(&format!("{pad}class {c}\n")),
            Node::Look(l) => out.push_str(&format!("{pad}assert {}\n", l.name())),
            Node::Capture { index, name, node } => {
                match name {
                    Some(n) => out.push_str(&format!("{pad}group {index} <{n}>\n")),
                    None => out.push_str(&format!("{pad}group {index}\n")),
                }
                node.pretty_into(out, depth + 1);
            }
            Node::Concat(nodes) => {
                out.push_str(&format!("{pad}concat\n"));
                for n in nodes {
                    n.pretty_into(out, depth + 1);
                }
            }
            Node::Alt(nodes) => {
                out.push_str(&format!("{pad}alternate\n"));
                for n in nodes {
                    n.pretty_into(out, depth + 1);
                }
            }
            Node::Repeat {
                node,
                min,
                max,
                greedy,
            } => {
                let max = max.map_or("inf".to_string(), |m| m.to_string());
                let kind = if *greedy { "greedy" } else { "lazy" };
                out.push_str(&format!("{pad}repeat {{{min},{max}}} {kind}\n"));
                node.pretty_into(out, depth + 1);
            }
        }
    }
}

/// A parsed pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ast {
    pub root: Node,
    /// Number of capturing groups, not counting the whole match.
    pub groups: usize,
    /// Group names by index; index 0 is the whole match and has no name.
    pub names: Vec<Option<String>>,
}

/// A syntax error, with the character offset where it was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub pattern: String,
    pub pos: usize,
    pub msg: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let line: String = self.pattern.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
        writeln!(f, "regex parse error:")?;
        writeln!(f, "    {line}")?;
        writeln!(f, "    {}^", " ".repeat(self.pos))?;
        write!(f, "error: {}", self.msg)
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, Default)]
struct Flags {
    case_insensitive: bool,
    dot_all: bool,
    multi_line: bool,
}

struct Parser {
    src: String,
    chars: Vec<char>,
    pos: usize,
    groups: usize,
    names: Vec<Option<String>>,
    depth: usize,
}

/// Parse a pattern with default flags.
pub fn parse(pattern: &str) -> Result<Ast, Error> {
    parse_with(pattern, false)
}

/// Parse a pattern, optionally starting case-insensitive.
pub fn parse_with(pattern: &str, case_insensitive: bool) -> Result<Ast, Error> {
    let mut p = Parser {
        src: pattern.to_string(),
        chars: pattern.chars().collect(),
        pos: 0,
        groups: 0,
        names: vec![None],
        depth: 0,
    };
    let mut flags = Flags {
        case_insensitive,
        ..Flags::default()
    };
    let root = p.parse_alt(&mut flags)?;
    if p.pos < p.chars.len() {
        // the only way parse_alt stops early is an unmatched ')'
        return Err(p.err_at(p.pos, "unopened group: ')' has no matching '('"));
    }
    Ok(Ast {
        root,
        groups: p.groups,
        names: p.names,
    })
}

impl Parser {
    fn err_at(&self, pos: usize, msg: &str) -> Error {
        Error {
            pattern: self.src.clone(),
            pos,
            msg: msg.to_string(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_str(&mut self, s: &str) -> bool {
        let n = s.chars().count();
        if self.chars.len() >= self.pos + n
            && self.chars[self.pos..self.pos + n].iter().copied().eq(s.chars())
        {
            self.pos += n;
            true
        } else {
            false
        }
    }

    fn parse_alt(&mut self, flags: &mut Flags) -> Result<Node, Error> {
        let mut branches = vec![self.parse_concat(flags)?];
        while self.eat('|') {
            branches.push(self.parse_concat(flags)?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::Alt(branches)
        })
    }

    fn parse_concat(&mut self, flags: &mut Flags) -> Result<Node, Error> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = match self.parse_atom(flags)? {
                Some(a) => a,
                None => continue, // a flag group like (?i) produces no node
            };
            let atom = self.parse_quantifiers(atom)?;
            items.push(atom);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().unwrap(),
            _ => Node::Concat(items),
        })
    }

    fn parse_quantifiers(&mut self, atom: Node) -> Result<Node, Error> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => self.parse_counted()?,
            _ => return Ok(atom),
        };
        let greedy = !self.eat('?');
        if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
            return Err(self.err_at(self.pos, "nested repetition operators are not allowed; use a group"));
        }
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    fn parse_number(&mut self) -> Option<u32> {
        let start = self.pos;
        while matches!(self.peek(), Some('0'..='9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        Some(s.parse::<u32>().unwrap_or(u32::MAX))
    }

    fn parse_counted(&mut self) -> Result<(u32, Option<u32>), Error> {
        let open = self.pos;
        self.pos += 1; // '{'
        let min = self
            .parse_number()
            .ok_or_else(|| self.err_at(self.pos, "expected a number in counted repetition"))?;
        let max = if self.eat(',') {
            if self.peek() == Some('}') {
                None
            } else {
                Some(
                    self.parse_number()
                        .ok_or_else(|| self.err_at(self.pos, "expected a number after ','"))?,
                )
            }
        } else {
            Some(min)
        };
        if !self.eat('}') {
            return Err(self.err_at(self.pos, "expected '}' to close counted repetition"));
        }
        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT) {
            return Err(self.err_at(open, &format!("repetition count is larger than {MAX_REPEAT}")));
        }
        if let Some(m) = max {
            if m < min {
                return Err(self.err_at(open, "invalid repetition: max is smaller than min"));
            }
        }
        Ok((min, max))
    }

    fn literal(&self, c: char, flags: &Flags) -> Node {
        if flags.case_insensitive {
            let folded = CharClass::single(c).case_fold();
            if folded.as_single().is_none() {
                return Node::Class(folded);
            }
        }
        Node::Literal(c)
    }

    fn parse_atom(&mut self, flags: &mut Flags) -> Result<Option<Node>, Error> {
        let pos = self.pos;
        let c = self.bump().unwrap();
        let node = match c {
            '(' => return self.parse_group(flags, pos),
            '[' => Node::Class(self.parse_class(flags, pos)?),
            '.' => Node::Class(if flags.dot_all {
                CharClass::any()
            } else {
                CharClass::any_but_newline()
            }),
            '^' => Node::Look(if flags.multi_line {
                Look::StartLine
            } else {
                Look::StartText
            }),
            '$' => Node::Look(if flags.multi_line {
                Look::EndLine
            } else {
                Look::EndText
            }),
            '\\' => self.parse_escape(flags, pos)?,
            '*' | '+' | '?' | '{' => {
                return Err(self.err_at(pos, "repetition operator missing expression"))
            }
            c => self.literal(c, flags),
        };
        Ok(Some(node))
    }

    fn parse_group(&mut self, flags: &mut Flags, open: usize) -> Result<Option<Node>, Error> {
        self.depth += 1;
        if self.depth > 250 {
            return Err(self.err_at(open, "groups are nested too deeply"));
        }
        let mut inner = *flags;
        let capture: Option<(usize, Option<String>)>;
        if self.eat('?') {
            if self.eat_str("P<") || (self.peek() == Some('<') && {
                self.pos += 1;
                true
            }) {
                let name = self.parse_group_name()?;
                self.groups += 1;
                self.names.push(Some(name.clone()));
                capture = Some((self.groups, Some(name)));
            } else if self.eat(':') {
                capture = None;
            } else {
                // flags: (?i) (?is-m) (?i:...)
                let mut negate = false;
                let mut any = false;
                loop {
                    let fpos = self.pos;
                    match self.bump() {
                        Some('i') => inner.case_insensitive = !negate,
                        Some('s') => inner.dot_all = !negate,
                        Some('m') => inner.multi_line = !negate,
                        Some('-') if !negate => {
                            negate = true;
                            continue;
                        }
                        Some(')') if any || negate => {
                            *flags = inner;
                            self.depth -= 1;
                            return Ok(None);
                        }
                        Some(':') if any || negate => break,
                        Some(_) => return Err(self.err_at(fpos, "unrecognized flag")),
                        None => return Err(self.err_at(open, "unclosed group")),
                    }
                    any = true;
                }
                capture = None;
            }
        } else {
            self.groups += 1;
            self.names.push(None);
            capture = Some((self.groups, None));
        }
        let node = self.parse_alt(&mut inner)?;
        if !self.eat(')') {
            return Err(self.err_at(open, "unclosed group"));
        }
        self.depth -= 1;
        Ok(Some(match capture {
            Some((index, name)) => Node::Capture {
                index,
                name,
                node: Box::new(node),
            },
            None => node,
        }))
    }

    fn parse_group_name(&mut self) -> Result<String, Error> {
        let start = self.pos;
        let mut name = String::new();
        loop {
            match self.bump() {
                Some('>') => break,
                Some(c) if c.is_ascii_alphanumeric() || c == '_' => name.push(c),
                Some(_) => return Err(self.err_at(self.pos - 1, "invalid character in group name")),
                None => return Err(self.err_at(start, "unclosed group name")),
            }
        }
        if name.is_empty() {
            return Err(self.err_at(start, "empty group name"));
        }
        if name.starts_with(|c: char| c.is_ascii_digit()) {
            return Err(self.err_at(start, "group name cannot start with a digit"));
        }
        if self.names.iter().any(|n| n.as_deref() == Some(name.as_str())) {
            return Err(self.err_at(start, "duplicate group name"));
        }
        Ok(name)
    }

    /// Escapes valid both inside and outside brackets that stand for one character.
    fn parse_char_escape(&mut self, c: char, at: usize) -> Result<char, Error> {
        Ok(match c {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'f' => '\u{C}',
            'v' => '\u{B}',
            'a' => '\u{7}',
            'x' => return self.parse_hex(at),
            c if (c.is_ascii_punctuation() && c != '<' && c != '>') || c == ' ' => c,
            '0'..='9' => {
                return Err(self.err_at(at, "backreferences and octal escapes are not supported"))
            }
            _ => return Err(self.err_at(at, "unrecognized escape sequence")),
        })
    }

    fn parse_hex(&mut self, at: usize) -> Result<char, Error> {
        let digits: String;
        if self.eat('{') {
            let start = self.pos;
            while matches!(self.peek(), Some(c) if c.is_ascii_hexdigit()) {
                self.pos += 1;
            }
            digits = self.chars[start..self.pos].iter().collect();
            if !self.eat('}') || digits.is_empty() || digits.len() > 6 {
                return Err(self.err_at(at, "invalid \\x{...} escape"));
            }
        } else {
            let a = self.bump();
            let b = self.bump();
            match (a, b) {
                (Some(a), Some(b)) if a.is_ascii_hexdigit() && b.is_ascii_hexdigit() => {
                    digits = [a, b].iter().collect();
                }
                _ => return Err(self.err_at(at, "\\x needs two hex digits or \\x{...}")),
            }
        }
        let v = u32::from_str_radix(&digits, 16).unwrap();
        char::from_u32(v).ok_or_else(|| self.err_at(at, "escape is not a Unicode scalar value"))
    }

    fn class_escape(c: char) -> Option<CharClass> {
        Some(match c {
            'd' => CharClass::digit(),
            'D' => CharClass::digit().negate(),
            'w' => CharClass::word(),
            'W' => CharClass::word().negate(),
            's' => CharClass::space(),
            'S' => CharClass::space().negate(),
            _ => return None,
        })
    }

    fn parse_escape(&mut self, flags: &Flags, at: usize) -> Result<Node, Error> {
        let c = self
            .bump()
            .ok_or_else(|| self.err_at(at, "pattern ends with a lone backslash"))?;
        if let Some(cls) = Self::class_escape(c) {
            return Ok(Node::Class(cls));
        }
        let look = match c {
            'A' => Some(Look::StartText),
            'z' => Some(Look::EndText),
            'b' => Some(Look::WordBoundary),
            'B' => Some(Look::NotWordBoundary),
            _ => None,
        };
        if let Some(l) = look {
            return Ok(Node::Look(l));
        }
        let ch = self.parse_char_escape(c, at)?;
        Ok(self.literal(ch, flags))
    }

    fn parse_class(&mut self, flags: &Flags, open: usize) -> Result<CharClass, Error> {
        let negated = self.eat('^');
        let mut ranges: Vec<(char, char)> = Vec::new();
        let mut first = true;
        loop {
            let pos = self.pos;
            let c = match self.bump() {
                None => return Err(self.err_at(open, "unclosed character class")),
                Some(']') if !first => break,
                Some(c) => c,
            };
            first = false;
            // POSIX class [:name:]
            if c == '[' && self.peek() == Some(':') {
                let save = self.pos;
                self.pos += 1;
                let neg = self.eat('^');
                let start = self.pos;
                while matches!(self.peek(), Some(c) if c.is_ascii_lowercase()) {
                    self.pos += 1;
                }
                let name: String = self.chars[start..self.pos].iter().collect();
                if self.eat_str(":]") {
                    let cls = CharClass::posix(&name)
                        .ok_or_else(|| self.err_at(pos, "unknown POSIX class"))?;
                    let cls = if neg { cls.negate() } else { cls };
                    ranges.extend_from_slice(cls.ranges());
                    continue;
                }
                self.pos = save;
            }
            if c == '[' {
                // the regex crate reads this as a nested class; we keep it simple
                return Err(self.err_at(pos, "nested classes are not supported; write \\[ for a literal '['"));
            }
            let lo = if c == '\\' {
                let e = self
                    .bump()
                    .ok_or_else(|| self.err_at(open, "unclosed character class"))?;
                if let Some(cls) = Self::class_escape(e) {
                    ranges.extend_from_slice(cls.ranges());
                    continue;
                }
                self.parse_char_escape(e, pos)?
            } else {
                c
            };
            // a range a-z, unless '-' is the last thing before ']'
            if self.peek() == Some('-') && self.peek_at(1).is_some_and(|n| n != ']') {
                self.pos += 1;
                let hpos = self.pos;
                let h = self.bump().unwrap();
                let hi = if h == '\\' {
                    let e = self
                        .bump()
                        .ok_or_else(|| self.err_at(open, "unclosed character class"))?;
                    if Self::class_escape(e).is_some() {
                        return Err(self.err_at(hpos, "a class like \\d cannot end a range"));
                    }
                    self.parse_char_escape(e, hpos)?
                } else {
                    h
                };
                if hi < lo {
                    return Err(self.err_at(pos, "invalid range: end is before start"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        let mut cls = CharClass::new(ranges);
        if flags.case_insensitive {
            cls = cls.case_fold();
        }
        if negated {
            cls = cls.negate();
        }
        Ok(cls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Node {
        parse(s).unwrap().root
    }

    fn err(s: &str) -> Error {
        parse(s).unwrap_err()
    }

    fn rep(node: Node, min: u32, max: Option<u32>, greedy: bool) -> Node {
        Node::Repeat {
            node: Box::new(node),
            min,
            max,
            greedy,
        }
    }

    #[test]
    fn literals_and_concat() {
        assert_eq!(p("a"), Node::Literal('a'));
        assert_eq!(p("ab"), Node::Concat(vec![Node::Literal('a'), Node::Literal('b')]));
        assert_eq!(p(""), Node::Empty);
        assert_eq!(p("é"), Node::Literal('é'));
    }

    #[test]
    fn alternation_keeps_empty_branches() {
        assert_eq!(
            p("a|b|"),
            Node::Alt(vec![Node::Literal('a'), Node::Literal('b'), Node::Empty])
        );
    }

    #[test]
    fn quantifiers() {
        assert_eq!(p("a*"), rep(Node::Literal('a'), 0, None, true));
        assert_eq!(p("a+?"), rep(Node::Literal('a'), 1, None, false));
        assert_eq!(p("a?"), rep(Node::Literal('a'), 0, Some(1), true));
        assert_eq!(p("a{3}"), rep(Node::Literal('a'), 3, Some(3), true));
        assert_eq!(p("a{2,}"), rep(Node::Literal('a'), 2, None, true));
        assert_eq!(p("a{2,5}?"), rep(Node::Literal('a'), 2, Some(5), false));
        // like the regex crate, empty groups and assertions may be repeated
        assert_eq!(p("(?:)*"), rep(Node::Empty, 0, None, true));
        assert_eq!(p("^+"), rep(Node::Look(Look::StartText), 1, None, true));
    }

    #[test]
    fn groups_are_numbered_left_to_right() {
        let ast = parse("(a)(?:b)(?P<x>c(d))(?<y>e)").unwrap();
        assert_eq!(ast.groups, 4);
        assert_eq!(
            ast.names,
            vec![None, None, Some("x".to_string()), None, Some("y".to_string())]
        );
        match &ast.root {
            Node::Concat(items) => {
                assert!(matches!(&items[0], Node::Capture { index: 1, .. }));
                assert_eq!(items[1], Node::Literal('b'));
                assert!(matches!(&items[2], Node::Capture { index: 2, .. }));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn classes_and_escapes() {
        assert_eq!(p("[a-c]"), Node::Class(CharClass::new(vec![('a', 'c')])));
        assert_eq!(p("[^a]"), Node::Class(CharClass::single('a').negate()));
        assert_eq!(p("[]a]"), Node::Class(CharClass::new(vec![(']', ']'), ('a', 'a')])));
        assert_eq!(p("[a-]"), Node::Class(CharClass::new(vec![('-', '-'), ('a', 'a')])));
        assert_eq!(p("[\\d_]"), Node::Class(CharClass::digit().union(&CharClass::single('_'))));
        assert_eq!(p("[[:digit:]x]"), Node::Class(CharClass::digit().union(&CharClass::single('x'))));
        assert_eq!(p("[[:^digit:]]"), Node::Class(CharClass::digit().negate()));
        assert_eq!(p("[\\[:x]"), Node::Class(CharClass::new(vec![(':', ':'), ('[', '['), ('x', 'x')])));
        assert_eq!(p("[\\x41-\\x{43}]"), Node::Class(CharClass::new(vec![('A', 'C')])));
        assert_eq!(p("[\\]]"), Node::Class(CharClass::single(']')));
        assert_eq!(p("\\d"), Node::Class(CharClass::digit()));
        assert_eq!(p("\\W"), Node::Class(CharClass::word().negate()));
        assert_eq!(p("\\S"), Node::Class(CharClass::space().negate()));
        assert_eq!(p("\\D"), Node::Class(CharClass::digit().negate()));
        assert_eq!(p("\\s"), Node::Class(CharClass::space()));
        assert_eq!(p("\\."), Node::Literal('.'));
        assert_eq!(p("\\n\\t\\r\\f\\v\\a"), Node::Concat(
            ['\n', '\t', '\r', '\u{C}', '\u{B}', '\u{7}'].iter().map(|&c| Node::Literal(c)).collect()
        ));
        assert_eq!(p("\\x{263A}"), Node::Literal('☺'));
    }

    #[test]
    fn dot_and_anchors_follow_flags() {
        assert_eq!(p("."), Node::Class(CharClass::any_but_newline()));
        assert_eq!(p("(?s)."), Node::Class(CharClass::any()));
        assert_eq!(p("^$"), Node::Concat(vec![Node::Look(Look::StartText), Node::Look(Look::EndText)]));
        assert_eq!(p("(?m)^$"), Node::Concat(vec![Node::Look(Look::StartLine), Node::Look(Look::EndLine)]));
        assert_eq!(p("\\A\\z"), Node::Concat(vec![Node::Look(Look::StartText), Node::Look(Look::EndText)]));
        assert_eq!(p("\\b\\B"), Node::Concat(vec![Node::Look(Look::WordBoundary), Node::Look(Look::NotWordBoundary)]));
    }

    #[test]
    fn case_insensitive_flag_is_scoped() {
        let folded_a = Node::Class(CharClass::new(vec![('A', 'A'), ('a', 'a')]));
        assert_eq!(p("(?i)a"), folded_a);
        assert_eq!(p("(?i:a)a"), Node::Concat(vec![folded_a.clone(), Node::Literal('a')]));
        assert_eq!(p("(?i)a(?-i)a"), Node::Concat(vec![folded_a.clone(), Node::Literal('a')]));
        assert_eq!(p("(?i)1"), Node::Literal('1'));
        assert_eq!(parse_with("a", true).unwrap().root, folded_a);
        assert_eq!(p("(?i)[^a]"), Node::Class(CharClass::new(vec![('A', 'A'), ('a', 'a')]).negate()));
        // the flag set inside a group ends with the group
        assert_eq!(
            p("((?i)a)a"),
            Node::Concat(vec![
                Node::Capture { index: 1, name: None, node: Box::new(folded_a) },
                Node::Literal('a')
            ])
        );
        assert_eq!(p("(?ims-s:.)"), Node::Class(CharClass::any_but_newline()));
    }

    #[test]
    fn nullable() {
        assert!(p("a*").nullable());
        assert!(p("a|").nullable());
        assert!(p("(a?)b?").nullable());
        assert!(p("^").nullable());
        assert!(!p("ab*").nullable());
        assert!(!p("[a]{1,2}").nullable());
        assert!(p("(?:a*){2}").nullable());
    }

    #[test]
    fn errors_point_at_the_problem() {
        let e = err("ab(cd");
        assert_eq!(e.pos, 2);
        assert!(e.msg.contains("unclosed group"));
        let shown = e.to_string();
        assert!(shown.contains("ab(cd\n      ^"), "{shown}");
        assert_eq!(err("a)").pos, 1);
        assert_eq!(err("*a").pos, 0);
        assert_eq!(err("a**").pos, 2);
        assert_eq!(err("(|*)").pos, 2);
        assert_eq!(err("[abc").pos, 0);
        assert_eq!(err("[z-a]").pos, 1);
        assert_eq!(err("a{2,1}").pos, 1);
        assert_eq!(err("a{1001}").pos, 1);
        assert_eq!(err("a{x}").pos, 2);
        assert_eq!(err("a{1,x}").pos, 4);
        assert_eq!(err("a{1").pos, 3);
        assert_eq!(err("\\q").pos, 0);
        assert!(err("(a)\\1").msg.contains("backreferences"));
        assert_eq!(err("a\\").pos, 1);
        assert_eq!(err("\\xZZ").pos, 0);
        assert_eq!(err("\\x{110000}").pos, 0);
        assert_eq!(err("\\x{}").pos, 0);
        assert_eq!(err("(?x)").pos, 2);
        assert_eq!(err("(?i").pos, 0);
        assert_eq!(err("(?P<>a)").pos, 4);
        assert_eq!(err("(?P<1a>a)").pos, 4);
        assert_eq!(err("(?P<a-b>x)").pos, 5);
        assert_eq!(err("(?P<ab").pos, 4);
        assert_eq!(err("(?P<a>x)(?P<a>y)").pos, 12);
        assert_eq!(err("[[:nope:]]").pos, 1);
        assert_eq!(err("[[:x]").pos, 1);
        assert_eq!(err("[a[]").pos, 2);
        assert_eq!(err("[a-\\d]").pos, 3);
        assert_eq!(err("[\\").pos, 0);
        assert_eq!(err("[a-\\").pos, 0);
        assert_eq!(err("(a").pos, 0);
        assert!(err(&"(".repeat(300)).msg.contains("deeply"));
    }

    #[test]
    fn pretty_tree() {
        let tree = parse("(?P<y>a|[0-9])+?\\b").unwrap().root.pretty();
        let expected = "\
concat
  repeat {1,inf} lazy
    group 1 <y>
      alternate
        literal 'a'
        class [0-9]
  assert word-boundary
";
        assert_eq!(tree, expected);
        assert_eq!(p("(x)?").pretty(), "repeat {0,1} greedy\n  group 1\n    literal 'x'\n");
        assert_eq!(p("").pretty(), "empty\n");
    }

    #[test]
    fn look_reversal_swaps_ends() {
        assert_eq!(Look::StartText.reversed(), Look::EndText);
        assert_eq!(Look::EndText.reversed(), Look::StartText);
        assert_eq!(Look::StartLine.reversed(), Look::EndLine);
        assert_eq!(Look::EndLine.reversed(), Look::StartLine);
        assert_eq!(Look::WordBoundary.reversed(), Look::WordBoundary);
    }
}
