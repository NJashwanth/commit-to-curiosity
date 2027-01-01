//! Adya's direct serialization graph (DSG) and anomaly classes.
//!
//! Nodes are committed transactions. For every key the versions are ordered
//! (by commit timestamp unless a test gives the order), starting from the
//! initial unborn version written by `INIT_TXN`. Then:
//!
//! - `Ti -ww-> Tj`: Tj wrote the version right after Ti's.
//! - `Ti -wr-> Tj`: Tj read a version Ti wrote.
//! - `Ti -rw-> Tj`: Ti read a version and Tj wrote the next one (an
//!   anti-dependency). Range reads count for every key in the range, so a
//!   phantom insert is an anti-dependency too.
//!
//! A cycle means no serial order explains the history. Each strongly
//! connected component is put in the most specific class it contains:
//!
//! - **G0** (write cycles): a cycle of ww edges alone.
//! - **G1c** (circular information flow): a cycle of ww and wr edges.
//! - **G-single** (single anti-dependency): a cycle with exactly one rw edge,
//!   such as read skew or a lost update.
//! - **G2**: cycles that need two or more rw edges, such as write skew.
//!
//! **G1a** (aborted reads) is counted separately: a committed transaction
//! read a version whose writer aborted.

use crate::history::{History, Read};
use crate::version::{TxnId, INIT_TXN};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;

/// Edge types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Edge {
    WW,
    WR,
    RW,
}

/// Anomaly classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Anomaly {
    G0,
    G1a,
    G1c,
    GSingle,
    G2,
}

impl fmt::Display for Anomaly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Anomaly::G0 => "G0",
            Anomaly::G1a => "G1a",
            Anomaly::G1c => "G1c",
            Anomaly::GSingle => "G-single",
            Anomaly::G2 => "G2",
        };
        f.write_str(s)
    }
}

/// The dependency graph over committed transactions.
#[derive(Clone, Debug, Default)]
pub struct Dsg {
    /// Transaction id of each node.
    pub ids: Vec<TxnId>,
    /// Outgoing edges per node, deduplicated.
    pub adj: Vec<Vec<(usize, Edge)>>,
    /// Reads of versions whose writer aborted: (reader, writer).
    pub aborted_reads: Vec<(TxnId, TxnId)>,
}

impl Dsg {
    /// Number of edges of each kind: ww, wr, rw.
    pub fn edge_counts(&self) -> [usize; 3] {
        let mut n = [0; 3];
        for out in &self.adj {
            for &(_, e) in out {
                n[e as usize] += 1;
            }
        }
        n
    }

    /// Index of a transaction id.
    pub fn index_of(&self, id: TxnId) -> Option<usize> {
        self.ids.iter().position(|&x| x == id)
    }

    /// True if there is an edge `a -> b` of kind `e`.
    pub fn has_edge(&self, a: TxnId, b: TxnId, e: Edge) -> bool {
        match (self.index_of(a), self.index_of(b)) {
            (Some(a), Some(b)) => self.adj[a].contains(&(b, e)),
            _ => false,
        }
    }
}

/// Per-key version order: the writers, oldest first, after the initial
/// version.
pub type VersionOrder = BTreeMap<Vec<u8>, Vec<TxnId>>;

/// The version order implied by commit timestamps.
pub fn version_order(h: &History) -> VersionOrder {
    let mut writers: BTreeMap<Vec<u8>, Vec<(u64, TxnId)>> = BTreeMap::new();
    for t in h.committed() {
        if let Some(ts) = t.commit {
            for (k, _) in &t.writes {
                writers.entry(k.clone()).or_default().push((ts, t.id));
            }
        }
    }
    writers
        .into_iter()
        .map(|(k, mut v)| {
            v.sort();
            (k, v.into_iter().map(|(_, id)| id).collect())
        })
        .collect()
}

/// Builds the graph with the commit-order version order.
pub fn build(h: &History) -> Dsg {
    build_with(h, &version_order(h))
}

/// Builds the graph with an explicit version order.
pub fn build_with(h: &History, order: &VersionOrder) -> Dsg {
    let committed: Vec<_> = h.committed().collect();
    let index: HashMap<TxnId, usize> = committed.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let aborted: HashSet<TxnId> = h.txns.iter().filter(|t| !t.committed()).map(|t| t.id).collect();
    // Position of each version in its key's order (INIT is position 0).
    let pos: HashMap<&[u8], HashMap<TxnId, usize>> = order
        .iter()
        .map(|(k, ws)| (k.as_slice(), ws.iter().enumerate().map(|(i, &w)| (w, i + 1)).collect()))
        .collect();
    let mut edges: Vec<HashSet<(usize, Edge)>> = vec![HashSet::new(); committed.len()];
    let mut aborted_reads = Vec::new();
    for ws in order.values() {
        for pair in ws.windows(2) {
            if let (Some(&a), Some(&b)) = (index.get(&pair[0]), index.get(&pair[1])) {
                if a != b {
                    edges[a].insert((b, Edge::WW));
                }
            }
        }
    }
    let mut item = |reader: usize, rid: TxnId, key: &[u8], observed: TxnId, edges: &mut Vec<HashSet<(usize, Edge)>>| {
        if observed == rid {
            return;
        }
        if aborted.contains(&observed) {
            aborted_reads.push((rid, observed));
            return;
        }
        let p = if observed == INIT_TXN {
            0
        } else {
            match pos.get(key).and_then(|m| m.get(&observed)) {
                Some(&p) => p,
                None => return,
            }
        };
        if let Some(&w) = index.get(&observed) {
            edges[w].insert((reader, Edge::WR));
        }
        if let Some(next) = order.get(key).and_then(|ws| ws.get(p)) {
            if let Some(&n) = index.get(next) {
                if n != reader {
                    edges[reader].insert((n, Edge::RW));
                }
            }
        }
    };
    for (ri, t) in committed.iter().enumerate() {
        for r in &t.reads {
            match r {
                Read::Item { key, observed } => item(ri, t.id, key, *observed, &mut edges),
                Read::Range { range, observed } => {
                    let seen: HashMap<&[u8], TxnId> = observed.iter().map(|(k, w)| (k.as_slice(), *w)).collect();
                    let keys: Vec<&Vec<u8>> = if range.hi.is_empty() {
                        order.range(range.lo.clone()..).map(|(k, _)| k).collect()
                    } else if range.lo < range.hi {
                        order.range(range.lo.clone()..range.hi.clone()).map(|(k, _)| k).collect()
                    } else {
                        vec![]
                    };
                    for k in keys {
                        let o = seen.get(k.as_slice()).copied().unwrap_or(INIT_TXN);
                        item(ri, t.id, k, o, &mut edges);
                    }
                }
            }
        }
    }
    let adj = edges
        .into_iter()
        .map(|s| {
            let mut v: Vec<_> = s.into_iter().collect();
            v.sort();
            v
        })
        .collect();
    Dsg { ids: committed.iter().map(|t| t.id).collect(), adj, aborted_reads }
}

/// Strongly connected components with more than one node (Tarjan, iterative).
pub fn cycles(g: &Dsg, allowed: &[Edge]) -> Vec<Vec<usize>> {
    let n = g.adj.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut next = 0;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut i)) = work.last_mut() {
            if *i < g.adj[v].len() {
                let (w, e) = g.adj[v][*i];
                *i += 1;
                if !allowed.contains(&e) {
                    continue;
                }
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    work.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                work.pop();
                if let Some(&(p, _)) = work.last() {
                    low[p] = low[p].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut comp = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    if comp.len() > 1 {
                        comp.sort();
                        out.push(comp);
                    }
                }
            }
        }
    }
    out
}

/// Shortest path from `from` to `to` inside `members` using `allowed` edges.
fn path(g: &Dsg, members: &HashSet<usize>, from: usize, to: usize, allowed: &[Edge]) -> Option<Vec<usize>> {
    let mut prev: HashMap<usize, usize> = HashMap::new();
    let mut q = VecDeque::from([from]);
    prev.insert(from, from);
    while let Some(v) = q.pop_front() {
        if v == to {
            let mut p = vec![to];
            let mut c = to;
            while c != from {
                c = prev[&c];
                p.push(c);
            }
            p.reverse();
            return Some(p);
        }
        for &(w, e) in &g.adj[v] {
            if allowed.contains(&e) && members.contains(&w) && !prev.contains_key(&w) {
                prev.insert(w, v);
                q.push_back(w);
            }
        }
    }
    None
}

/// A cycle through a component, as transaction ids.
fn witness(g: &Dsg, comp: &[usize], allowed: &[Edge]) -> Vec<TxnId> {
    let members: HashSet<usize> = comp.iter().copied().collect();
    for &v in comp {
        for &(w, e) in &g.adj[v] {
            if allowed.contains(&e) && members.contains(&w) {
                if let Some(p) = path(g, &members, w, v, allowed) {
                    let mut c = vec![g.ids[v]];
                    c.extend(p[..p.len() - 1].iter().map(|&i| g.ids[i]));
                    return c;
                }
            }
        }
    }
    comp.iter().map(|&i| g.ids[i]).collect()
}

/// The result of checking a history.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub txns: usize,
    pub edges: [usize; 3],
    pub g0: usize,
    pub g1a: usize,
    pub g1c: usize,
    pub g_single: usize,
    pub g2: usize,
    /// Up to three example cycles per class.
    pub examples: Vec<(Anomaly, Vec<TxnId>)>,
}

impl Report {
    /// No anomalies at all.
    pub fn serializable(&self) -> bool {
        self.g0 + self.g1a + self.g1c + self.g_single + self.g2 == 0
    }

    /// Count for one class.
    pub fn count(&self, a: Anomaly) -> usize {
        match a {
            Anomaly::G0 => self.g0,
            Anomaly::G1a => self.g1a,
            Anomaly::G1c => self.g1c,
            Anomaly::GSingle => self.g_single,
            Anomaly::G2 => self.g2,
        }
    }

    fn add(&mut self, a: Anomaly, example: Vec<TxnId>) {
        match a {
            Anomaly::G0 => self.g0 += 1,
            Anomaly::G1a => self.g1a += 1,
            Anomaly::G1c => self.g1c += 1,
            Anomaly::GSingle => self.g_single += 1,
            Anomaly::G2 => self.g2 += 1,
        }
        if self.examples.iter().filter(|(x, _)| *x == a).count() < 3 {
            self.examples.push((a, example));
        }
    }
}

/// Checks a history with the commit-order version order.
pub fn check(h: &History) -> Report {
    check_graph(&build(h))
}

/// Checks a history with an explicit version order.
pub fn check_with(h: &History, order: &VersionOrder) -> Report {
    check_graph(&build_with(h, order))
}

/// Classifies every cycle in a graph.
pub fn check_graph(g: &Dsg) -> Report {
    let mut r = Report { txns: g.ids.len(), edges: g.edge_counts(), ..Report::default() };
    for &(reader, writer) in &g.aborted_reads {
        r.add(Anomaly::G1a, vec![writer, reader]);
    }
    for comp in cycles(g, &[Edge::WW, Edge::WR, Edge::RW]) {
        let members: HashSet<usize> = comp.iter().copied().collect();
        let sub = |allowed: &[Edge]| -> Option<Vec<usize>> {
            let restricted = Dsg {
                ids: g.ids.clone(),
                adj: g
                    .adj
                    .iter()
                    .enumerate()
                    .map(|(v, out)| {
                        if members.contains(&v) {
                            out.iter().filter(|(w, _)| members.contains(w)).copied().collect()
                        } else {
                            vec![]
                        }
                    })
                    .collect(),
                aborted_reads: vec![],
            };
            cycles(&restricted, allowed).into_iter().next()
        };
        if let Some(c) = sub(&[Edge::WW]) {
            r.add(Anomaly::G0, witness(g, &c, &[Edge::WW]));
            continue;
        }
        if let Some(c) = sub(&[Edge::WW, Edge::WR]) {
            r.add(Anomaly::G1c, witness(g, &c, &[Edge::WW, Edge::WR]));
            continue;
        }
        let mut single = None;
        'outer: for &u in &comp {
            for &(v, e) in &g.adj[u] {
                if e == Edge::RW && members.contains(&v) {
                    if let Some(p) = path(g, &members, v, u, &[Edge::WW, Edge::WR]) {
                        let mut c = vec![g.ids[u]];
                        c.extend(p[..p.len() - 1].iter().map(|&i| g.ids[i]));
                        single = Some(c);
                        break 'outer;
                    }
                }
            }
        }
        match single {
            Some(c) => r.add(Anomaly::GSingle, c),
            None => r.add(Anomaly::G2, witness(g, &comp, &[Edge::WW, Edge::WR, Edge::RW])),
        }
    }
    r
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} txns, edges ww={} wr={} rw={}; G0={} G1a={} G1c={} G-single={} G2={}",
            self.txns, self.edges[0], self.edges[1], self.edges[2], self.g0, self.g1a, self.g1c, self.g_single, self.g2
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Outcome, TxnRecord};
    use crate::storage::KeyRange;
    use crate::txn::IsolationLevel;

    /// A committed transaction: reads as (key, observed writer), writes as keys.
    fn t(id: TxnId, commit: u64, reads: &[(&str, TxnId)], writes: &[&str]) -> TxnRecord {
        let mut r = TxnRecord::new(id, IsolationLevel::SnapshotIsolation, 0);
        r.outcome = Outcome::Committed;
        r.commit = Some(commit);
        r.reads = reads.iter().map(|(k, o)| Read::Item { key: k.as_bytes().to_vec(), observed: *o }).collect();
        r.writes = writes.iter().map(|k| (k.as_bytes().to_vec(), false)).collect();
        r
    }

    fn order(pairs: &[(&str, &[TxnId])]) -> VersionOrder {
        pairs.iter().map(|(k, ws)| (k.as_bytes().to_vec(), ws.to_vec())).collect()
    }

    #[test]
    fn serial_history_is_clean() {
        let h = History { txns: vec![t(1, 1, &[], &["x"]), t(2, 2, &[("x", 1)], &["x"]), t(3, 3, &[("x", 2)], &[])] };
        let r = check(&h);
        assert!(r.serializable(), "{r}");
        assert_eq!(r.edges, [1, 2, 0]);
        let g = build(&h);
        assert!(g.has_edge(1, 2, Edge::WW));
        assert!(g.has_edge(2, 3, Edge::WR));
        assert!(!g.has_edge(3, 1, Edge::RW));
        assert!(!g.has_edge(9, 1, Edge::RW));
    }

    #[test]
    fn g0_write_cycle() {
        // T1 and T2 both write x and y, in opposite orders.
        let h = History { txns: vec![t(1, 1, &[], &["x", "y"]), t(2, 2, &[], &["x", "y"])] };
        let r = check_with(&h, &order(&[("x", &[1, 2]), ("y", &[2, 1])]));
        assert_eq!((r.g0, r.g1c, r.g_single, r.g2), (1, 0, 0, 0));
        assert_eq!(r.examples[0].0, Anomaly::G0);
        assert_eq!(r.examples[0].1.len(), 2);
        assert_eq!(r.count(Anomaly::G0), 1);
    }

    #[test]
    fn g1a_aborted_read() {
        let mut bad = t(1, 1, &[], &["x"]);
        bad.outcome = Outcome::Serialization;
        let h = History { txns: vec![bad, t(2, 2, &[("x", 1)], &[])] };
        let r = check(&h);
        assert_eq!(r.g1a, 1);
        assert!(!r.serializable());
    }

    #[test]
    fn g1c_circular_information_flow() {
        // T1 writes x and reads T2's y; T2 writes y and reads T1's x.
        let h = History { txns: vec![t(1, 1, &[("y", 2)], &["x"]), t(2, 2, &[("x", 1)], &["y"])] };
        let r = check(&h);
        assert_eq!((r.g0, r.g1c, r.g_single, r.g2), (0, 1, 0, 0));
        assert_eq!(r.count(Anomaly::G1c), 1);
    }

    #[test]
    fn g_single_read_skew_and_lost_update() {
        // Read skew: T1 reads x before T2, then y after T2.
        let h = History {
            txns: vec![t(1, 1, &[], &["x", "y"]), t(3, 3, &[], &["x", "y"]), t(2, 4, &[("x", 1), ("y", 3)], &[])],
        };
        let r = check(&h);
        assert_eq!((r.g_single, r.g2), (1, 0), "{r}");
        // Lost update: both read x0, both write x.
        let h = History { txns: vec![t(1, 1, &[], &["x"]), t(2, 2, &[("x", 1)], &["x"]), t(3, 3, &[("x", 1)], &["x"])] };
        let r = check(&h);
        assert_eq!(r.count(Anomaly::GSingle), 1, "{r}");
    }

    #[test]
    fn g2_write_skew_and_phantom() {
        // Write skew: both read x and y, each writes one.
        let h = History {
            txns: vec![t(1, 1, &[], &["x", "y"]), t(2, 2, &[("x", 1), ("y", 1)], &["x"]), t(3, 3, &[("x", 1), ("y", 1)], &["y"])],
        };
        let r = check(&h);
        assert_eq!((r.g0, r.g1c, r.g_single, r.g2), (0, 0, 0, 1), "{r}");
        assert_eq!(r.examples[0], (Anomaly::G2, vec![2, 3]));
        // Phantom: each counts a range, finds nothing, and inserts into it.
        let scan = |id: TxnId, commit: u64, key: &str| {
            let mut r = t(id, commit, &[], &[key]);
            r.reads = vec![Read::Range { range: KeyRange::prefix(b"room/"), observed: vec![] }];
            r
        };
        let h = History { txns: vec![scan(1, 1, "room/9am"), scan(2, 2, "room/10am")] };
        let r = check(&h);
        assert_eq!(r.g2, 1, "{r}");
        // A range that saw the insert is fine.
        let mut later = scan(3, 3, "room/11am");
        later.reads = vec![Read::Range {
            range: KeyRange::prefix(b"room/"),
            observed: vec![(b"room/10am".to_vec(), 2), (b"room/9am".to_vec(), 1)],
        }];
        let h = History { txns: vec![t(1, 1, &[], &["room/9am"]), t(2, 2, &[], &["room/10am"]), later] };
        assert!(check(&h).serializable());
        let mut empty = scan(4, 4, "z");
        empty.reads = vec![Read::Range { range: KeyRange::new(b"b", b"a"), observed: vec![] }];
        assert!(check(&History { txns: vec![empty] }).serializable());
    }

    #[test]
    fn display_and_unknown_versions() {
        let h = History { txns: vec![t(1, 1, &[("x", 42)], &[])] };
        let r = check(&h);
        assert!(r.serializable());
        assert!(r.to_string().contains("G-single=0"));
        assert_eq!(Anomaly::GSingle.to_string(), "G-single");
        for a in [Anomaly::G0, Anomaly::G1a, Anomaly::G1c, Anomaly::G2] {
            assert!(!a.to_string().is_empty());
        }
        let mut more = Report::default();
        for _ in 0..5 {
            more.add(Anomaly::G2, vec![1, 2]);
        }
        assert_eq!(more.g2, 5);
        assert_eq!(more.examples.len(), 3);
    }
}
