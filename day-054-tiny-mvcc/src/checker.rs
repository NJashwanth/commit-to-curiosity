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

/// Commit timestamps of committed writers.
fn commit_times(h: &History) -> HashMap<TxnId, u64> {
    h.committed().filter_map(|t| t.commit.map(|c| (t.id, c))).collect()
}

/// The version of `key` a snapshot at `at` saw: the newest writer that had
/// committed by then, or the initial version.
fn visible_at(order: &VersionOrder, ts: &HashMap<TxnId, u64>, key: &[u8], at: u64) -> TxnId {
    // Versions are in commit order, so binary search.
    order
        .get(key)
        .and_then(|ws| {
            let n = ws.partition_point(|w| ts.get(w).is_some_and(|&c| c <= at));
            n.checked_sub(1).map(|i| ws[i])
        })
        .unwrap_or(INIT_TXN)
}

/// Every (key, observed writer) pair a transaction's reads imply, with range
/// reads expanded over every key the history ever wrote in the range.
fn observations(t: &crate::history::TxnRecord, order: &VersionOrder, ts: &HashMap<TxnId, u64>) -> Vec<(Vec<u8>, TxnId)> {
    let mut v = Vec::new();
    for r in &t.reads {
        match r {
            Read::Item { key, observed, at } => {
                let o = if *observed == crate::history::DERIVE { visible_at(order, ts, key, *at) } else { *observed };
                v.push((key.clone(), o));
            }
            Read::Range { range, observed, at } => {
                let seen: HashMap<&[u8], TxnId> = observed.iter().map(|(k, w)| (k.as_slice(), *w)).collect();
                let keys: Vec<&Vec<u8>> = if range.hi.is_empty() {
                    order.range(range.lo.clone()..).map(|(k, _)| k).collect()
                } else if range.lo < range.hi {
                    order.range(range.lo.clone()..range.hi.clone()).map(|(k, _)| k).collect()
                } else {
                    vec![]
                };
                for k in keys {
                    let o = seen.get(k.as_slice()).copied().unwrap_or_else(|| visible_at(order, ts, k, *at));
                    v.push((k.clone(), o));
                }
            }
        }
    }
    v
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
    let ts = commit_times(h);
    for (ri, t) in committed.iter().enumerate() {
        for (key, o) in observations(t, order, &ts) {
            item(ri, t.id, &key, o, &mut edges);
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
        // The component as a graph of its own, re-indexed from 0.
        let local: HashMap<usize, usize> = comp.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let compact = Dsg {
            ids: comp.iter().map(|&v| g.ids[v]).collect(),
            adj: comp
                .iter()
                .map(|&v| g.adj[v].iter().filter_map(|&(w, e)| local.get(&w).map(|&l| (l, e))).collect())
                .collect(),
            aborted_reads: vec![],
        };
        let sub = |allowed: &[Edge]| -> Option<Vec<usize>> {
            cycles(&compact, allowed).into_iter().next().map(|c| c.into_iter().map(|l| comp[l]).collect())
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
        r.reads = reads.iter().map(|(k, o)| Read::Item { key: k.as_bytes().to_vec(), observed: *o, at: 0 }).collect();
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
            r.reads = vec![Read::Range { range: KeyRange::prefix(b"room/"), observed: vec![], at: 0 }];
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
            at: 2,
        }];
        let h = History { txns: vec![t(1, 1, &[], &["room/9am"]), t(2, 2, &[], &["room/10am"]), later] };
        assert!(check(&h).serializable());
        let mut empty = scan(4, 4, "z");
        empty.reads = vec![Read::Range { range: KeyRange::new(b"b", b"a"), observed: vec![], at: 0 }];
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

/// How many serialization-failure aborts were necessary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FalsePositives {
    /// Transactions SSI aborted.
    pub aborted: usize,
    /// Aborts whose transaction, committed at its abort time, would have
    /// closed a cycle: the abort prevented an anomaly.
    pub necessary: usize,
    /// Aborts that did not: the history would have stayed serializable.
    pub unnecessary: usize,
}

impl FalsePositives {
    /// Unnecessary aborts as a share of all SSI aborts.
    pub fn rate(&self) -> f64 {
        if self.aborted == 0 {
            0.0
        } else {
            self.unnecessary as f64 / self.aborted as f64
        }
    }
}

/// For every transaction SSI aborted, asks whether committing it (at the
/// moment it aborted, with the reads it had done and the writes it had
/// staged) would have put it on a cycle of the committed history's graph.
/// Returns `None` if the committed history itself is not serializable.
pub fn false_positives(h: &History) -> Option<FalsePositives> {
    use crate::history::Outcome;
    let order = version_order(h);
    let g = build_with(h, &order);
    let n = g.ids.len();
    // Topological order (Kahn). A cycle means there is nothing to measure.
    let mut indeg = vec![0usize; n];
    for out in &g.adj {
        for &(w, _) in out {
            indeg[w] += 1;
        }
    }
    let mut topo = vec![0usize; n];
    let mut q: VecDeque<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
    let mut seen = 0;
    while let Some(v) = q.pop_front() {
        topo[v] = seen;
        seen += 1;
        for &(w, _) in &g.adj[v] {
            indeg[w] -= 1;
            if indeg[w] == 0 {
                q.push_back(w);
            }
        }
    }
    if seen < n {
        return None;
    }
    let index: HashMap<TxnId, usize> = g.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let commit_ts = commit_times(h);
    // Point readers of each version: (key, writer) -> reader nodes, and
    // every range read with the snapshot it read at. A range read also read
    // keys that never got a committed version (an aborted insert's key).
    let mut readers: HashMap<(Vec<u8>, TxnId), Vec<usize>> = HashMap::new();
    let mut range_reads: Vec<(&crate::storage::KeyRange, u64, HashMap<&[u8], TxnId>, usize)> = Vec::new();
    for t in h.committed() {
        let ri = index[&t.id];
        for r in &t.reads {
            match r {
                Read::Item { key, observed, at } => {
                    let o = if *observed == crate::history::DERIVE { visible_at(&order, &commit_ts, key, *at) } else { *observed };
                    readers.entry((key.clone(), o)).or_default().push(ri);
                }
                Read::Range { range, observed, at } => {
                    let seen = observed.iter().map(|(k, w)| (k.as_slice(), *w)).collect();
                    range_reads.push((range, *at, seen, ri));
                }
            }
        }
    }
    let reads_of = |t: &crate::history::TxnRecord| observations(t, &order, &commit_ts);
    let successor = |key: &[u8], o: TxnId| -> Option<TxnId> {
        let ws = order.get(key)?;
        if o == INIT_TXN {
            return ws.first().copied();
        }
        let p = ws.iter().position(|&w| w == o)?;
        ws.get(p + 1).copied()
    };
    // Range reads grouped by range, so a write only visits the few distinct
    // ranges that contain it.
    let mut by_range: HashMap<&crate::storage::KeyRange, Vec<(u64, &HashMap<&[u8], TxnId>, usize)>> = HashMap::new();
    for (range, at, seen, r) in &range_reads {
        by_range.entry(*range).or_default().push((*at, seen, *r));
    }
    let ranges: Vec<_> = by_range
        .into_iter()
        .map(|(r, mut list)| {
            list.sort_by_key(|x| x.0);
            (r, list)
        })
        .collect();
    // Per-abort marks instead of hash sets: mark[v] == stamp means v is in.
    let mut mark_in = vec![0usize; n];
    let mut mark_seen = vec![0usize; n];
    let mut fp = FalsePositives::default();
    for (stamp, t) in h.txns.iter().filter(|t| t.outcome == Outcome::Serialization).enumerate() {
        let stamp = stamp + 1;
        fp.aborted += 1;
        let mut limit: Option<usize> = None;
        let mut add_in = |v: usize, mark_in: &mut Vec<usize>| {
            if mark_in[v] != stamp {
                mark_in[v] = stamp;
                limit = Some(limit.map_or(topo[v], |l: usize| l.max(topo[v])));
            }
        };
        let mut outs: Vec<usize> = Vec::new();
        for (k, o) in reads_of(t) {
            if o == t.id {
                continue;
            }
            if let Some(&w) = index.get(&o) {
                add_in(w, &mut mark_in);
            }
            if let Some(s) = successor(&k, o).and_then(|s| index.get(&s)) {
                outs.push(*s);
            }
        }
        for (k, _) in &t.writes {
            let ws: &[TxnId] = order.get(k).map(Vec::as_slice).unwrap_or(&[]);
            let split = ws.partition_point(|w| commit_ts[w] <= t.end);
            let prev = if split == 0 { INIT_TXN } else { ws[split - 1] };
            // Range readers saw `prev` if they read between its commit and
            // the next version's.
            let lo = if split == 0 { 0 } else { commit_ts[&prev] };
            let hi = ws.get(split).map_or(u64::MAX, |w| commit_ts[w]);
            if let Some(&p) = index.get(&prev) {
                add_in(p, &mut mark_in);
            }
            for &r in readers.get(&(k.clone(), prev)).map(Vec::as_slice).unwrap_or(&[]) {
                add_in(r, &mut mark_in);
            }
            for (range, list) in &ranges {
                if range.contains(k) {
                    let from = list.partition_point(|x| x.0 < lo);
                    for &(at, seen, r) in &list[from..] {
                        if at >= hi {
                            break;
                        }
                        let o = seen.get(k.as_slice()).copied().unwrap_or(prev);
                        if o == prev {
                            add_in(r, &mut mark_in);
                        }
                    }
                }
            }
            if let Some(next) = ws.get(split).and_then(|w| index.get(w)) {
                outs.push(*next);
            }
        }
        let cyclic = match limit {
            None => false,
            Some(limit) => {
                let mut q: VecDeque<usize> = outs.into_iter().filter(|&a| topo[a] <= limit).collect();
                let mut hit = false;
                while let Some(v) = q.pop_front() {
                    if mark_in[v] == stamp {
                        hit = true;
                        break;
                    }
                    if mark_seen[v] == stamp {
                        continue;
                    }
                    mark_seen[v] = stamp;
                    for &(w, _) in &g.adj[v] {
                        if topo[w] <= limit && mark_seen[w] != stamp {
                            q.push_back(w);
                        }
                    }
                }
                hit
            }
        };
        if cyclic {
            fp.necessary += 1;
        } else {
            fp.unnecessary += 1;
        }
    }
    Some(fp)
}

#[cfg(test)]
mod fp_tests {
    use super::*;
    use crate::history::{Outcome, TxnRecord};
    use crate::txn::IsolationLevel;

    fn rec(id: TxnId, commit: Option<u64>, end: u64, reads: &[(&str, TxnId)], writes: &[&str], outcome: Outcome) -> TxnRecord {
        let mut r = TxnRecord::new(id, IsolationLevel::Serializable, 0);
        r.outcome = outcome;
        r.commit = commit;
        r.end = end;
        r.reads = reads.iter().map(|(k, o)| Read::Item { key: k.as_bytes().to_vec(), observed: *o, at: 0 }).collect();
        r.writes = writes.iter().map(|k| (k.as_bytes().to_vec(), false)).collect();
        r
    }

    #[test]
    fn necessary_and_unnecessary_aborts() {
        // Write skew: T2 committed; T3 read x and y at the start and wanted to
        // write y. Committing it closes T2 -rw-> T3 -rw-> T2: necessary.
        let h = History {
            txns: vec![
                rec(1, Some(1), 1, &[], &["x", "y"], Outcome::Committed),
                rec(2, Some(2), 2, &[("x", 1), ("y", 1)], &["x"], Outcome::Committed),
                rec(3, None, 2, &[("x", 1), ("y", 1)], &["y"], Outcome::Serialization),
            ],
        };
        let fp = false_positives(&h).unwrap();
        assert_eq!((fp.aborted, fp.necessary, fp.unnecessary), (1, 1, 0));
        // T3 only read y: committing it is harmless (it serializes before T2).
        let h = History {
            txns: vec![
                rec(1, Some(1), 1, &[], &["x", "y"], Outcome::Committed),
                rec(2, Some(2), 2, &[("x", 1)], &["x"], Outcome::Committed),
                rec(3, None, 2, &[("y", 1)], &["z"], Outcome::Serialization),
                rec(4, None, 3, &[], &[], Outcome::WriteConflict),
            ],
        };
        let fp = false_positives(&h).unwrap();
        assert_eq!((fp.aborted, fp.necessary, fp.unnecessary), (1, 0, 1));
        assert!((fp.rate() - 1.0).abs() < 1e-9);
        assert_eq!(FalsePositives::default().rate(), 0.0);
        // A non-serializable committed history has nothing to measure.
        let h = History {
            txns: vec![
                rec(1, Some(1), 1, &[], &["x", "y"], Outcome::Committed),
                rec(2, Some(2), 2, &[("x", 1), ("y", 1)], &["x"], Outcome::Committed),
                rec(3, Some(3), 3, &[("x", 1), ("y", 1)], &["y"], Outcome::Committed),
            ],
        };
        assert!(false_positives(&h).is_none());
    }
}
