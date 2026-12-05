//! Property tests: random patterns and texts, checked against the `regex`
//! crate, with every one of our engines.

use proptest::prelude::*;
use tiny_regex::{Engine, RegexBuilder};

/// A pattern in our syntax and the same pattern for the regex crate, whose
/// `\d \w \s \b` are Unicode-aware while ours are ASCII.
#[derive(Clone, Debug)]
struct Pat {
    ours: String,
    theirs: String,
}

fn same(s: &str) -> Pat {
    Pat {
        ours: s.to_string(),
        theirs: s.to_string(),
    }
}

fn leaf() -> impl Strategy<Value = Pat> {
    prop_oneof![
        4 => prop::sample::select(vec!["a", "b", "c", "é", " ", "1"]).prop_map(same),
        1 => Just(same("")),
        2 => prop::sample::select(vec!["[a-c]", "[^b]", "[bé]", ".", "(?s:.)", "[[:alpha:]]"]).prop_map(same),
        1 => Just(Pat { ours: "\\d".into(), theirs: "[0-9]".into() }),
        1 => Just(Pat { ours: "\\w".into(), theirs: "[0-9A-Za-z_]".into() }),
        1 => Just(Pat { ours: "\\s".into(), theirs: "[\\t\\n\\x0B\\x0C\\r ]".into() }),
        1 => Just(Pat { ours: "\\b".into(), theirs: "(?-u:\\b)".into() }),
        1 => Just(Pat { ours: "\\B".into(), theirs: "(?-u:\\B)".into() }),
        1 => prop::sample::select(vec!["^", "$", "(?m:^)", "(?m:$)"]).prop_map(same),
    ]
}

fn pattern() -> impl Strategy<Value = Pat> {
    leaf().prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            3 => prop::collection::vec(inner.clone(), 2..4).prop_map(|v| Pat {
                ours: v.iter().map(|p| p.ours.as_str()).collect(),
                theirs: v.iter().map(|p| p.theirs.as_str()).collect(),
            }),
            2 => prop::collection::vec(inner.clone(), 2..4).prop_map(|v| Pat {
                ours: v.iter().map(|p| p.ours.as_str()).collect::<Vec<_>>().join("|"),
                theirs: v.iter().map(|p| p.theirs.as_str()).collect::<Vec<_>>().join("|"),
            }),
            2 => inner.clone().prop_map(|p| Pat { ours: format!("({})", p.ours), theirs: format!("({})", p.theirs) }),
            3 => (inner.clone(), prop::sample::select(vec!["*", "+", "?", "*?", "+?", "??", "{2}", "{1,3}", "{0,2}?", "{2,}"]))
                .prop_map(|(p, q)| Pat { ours: format!("(?:{}){q}", p.ours), theirs: format!("(?:{}){q}", p.theirs) }),
            1 => inner.clone().prop_map(|p| Pat { ours: format!("(?i:{})", p.ours), theirs: format!("(?i:{})", p.theirs) }),
        ]
    })
}

fn haystack() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::sample::select(vec!['a', 'b', 'c', 'A', 'é', 'É', ' ', '\n', '1', '_']), 0..12)
        .prop_map(|v| v.into_iter().collect())
}

const ENGINES: [Engine; 4] = [Engine::Auto, Engine::Backtrack, Engine::PikeVm, Engine::Dfa];

type Spans = Vec<Option<(usize, usize)>>;

fn oracle_captures(re: &regex::Regex, text: &str) -> Option<Spans> {
    re.captures(text)
        .map(|c| c.iter().map(|m| m.map(|m| (m.start(), m.end()))).collect())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 3000, ..ProptestConfig::default() })]

    #[test]
    fn captures_match_the_regex_crate(p in pattern(), text in haystack()) {
        let want = regex::Regex::new(&p.theirs).unwrap();
        for engine in ENGINES {
            let ours = RegexBuilder::new(&p.ours).engine(engine).build().unwrap();
            let got = ours.captures(&text).map(|c| c.iter().map(|m| m.map(|m| (m.start(), m.end()))).collect::<Spans>());
            prop_assert_eq!(&got, &oracle_captures(&want, &text), "engine {:?} pattern {:?}", engine, p.ours);
            // regex::Regex::is_match can disagree with its own find when
            // (?-u:\B) sits inside a multi-byte character, so compare with find
            prop_assert_eq!(ours.is_match(&text), want.find(&text).is_some());
        }
    }

    #[test]
    fn find_iter_matches_the_regex_crate(p in pattern(), text in haystack()) {
        let want = regex::Regex::new(&p.theirs).unwrap();
        let expected: Vec<_> = want.find_iter(&text).map(|m| (m.start(), m.end())).collect();
        for engine in ENGINES {
            let ours = RegexBuilder::new(&p.ours).engine(engine).build().unwrap();
            let got: Vec<_> = ours.find_iter(&text).map(|m| (m.start(), m.end())).collect();
            prop_assert_eq!(&got, &expected, "engine {:?} pattern {:?}", engine, p.ours);
        }
    }

    #[test]
    fn replace_and_split_match_the_regex_crate(p in pattern(), text in haystack()) {
        let want = regex::Regex::new(&p.theirs).unwrap();
        let ours = RegexBuilder::new(&p.ours).build().unwrap();
        prop_assert_eq!(ours.replace_all(&text, "<$0>"), want.replace_all(&text, "<$0>").into_owned());
        prop_assert_eq!(ours.split(&text), want.split(&text).collect::<Vec<_>>());
    }

    #[test]
    fn find_at_matches_the_regex_crate(p in pattern(), text in haystack(), at in 0usize..14) {
        let want = regex::Regex::new(&p.theirs).unwrap();
        let ours = RegexBuilder::new(&p.ours).build().unwrap();
        let mut at = at.min(text.len());
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        let got = ours.find_at(&text, at).map(|m| (m.start(), m.end()));
        prop_assert_eq!(got, want.find_at(&text, at).map(|m| (m.start(), m.end())));
    }

    #[test]
    fn parser_never_panics(s in "[ab()|*+?{}\\[\\]^$.\\\\0-9,:<>P-]{0,16}") {
        let ours = tiny_regex::Regex::new(&s);
        // anything we accept, the regex crate accepts too
        if ours.is_ok() {
            prop_assert!(regex::Regex::new(&s).is_ok(), "we accepted {:?}", s);
        }
    }
}

#[test]
fn realistic_patterns_on_real_text() {
    let text = "Sherlock Holmes met Dr. John Watson on 1881-03-04 at 221B Baker Street, London.\n\
                Email holmes@bakerst.co.uk or call +44 20 7946 0958. The fee was $12.50.\n";
    let patterns = [
        r"[A-Z][a-z]+ [A-Z][a-z]+",
        r"(\d{4})-(\d{2})-(\d{2})",
        r"(?P<user>[a-z]+)@(?P<host>[a-z.]+)",
        r"\$\d+(?:\.\d\d)?",
        r"\b[0-9]+[A-Z]?\b",
        r"(?m)^\w+",
        r"(?i)baker\s+street",
        r"Holmes|Watson|London",
        r"[^\s]+\.\n\z",
        r"(?m)\.$",
    ];
    for p in patterns {
        let want = regex::Regex::new(p).unwrap();
        for engine in ENGINES {
            let ours = RegexBuilder::new(p).engine(engine).build().unwrap();
            let got: Vec<Spans> = ours
                .captures_iter(text)
                .map(|c| c.iter().map(|m| m.map(|m| (m.start(), m.end()))).collect())
                .collect();
            let expected: Vec<Spans> = want
                .captures_iter(text)
                .map(|c| c.iter().map(|m| m.map(|m| (m.start(), m.end()))).collect())
                .collect();
            assert_eq!(got, expected, "{p} with {engine:?}");
            assert!(!got.is_empty(), "{p} should match something");
        }
    }
}
