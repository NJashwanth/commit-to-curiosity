//! Guibas and Stolfi's divide and conquer Delaunay triangulation on the
//! quad-edge structure.
//!
//! Sort the points by x (then y), triangulate the left and right halves
//! recursively, find the lower common tangent, and zip the halves together
//! from the bottom up: at each step the next triangle is the one whose
//! circumcircle is empty, and edges of either half that it invalidates are
//! deleted on the way.

use crate::incremental::Failure;
use crate::mesh::Mesh;
use crate::predicates::{P, Predicates};

const NONE: u32 = u32::MAX;

/// A quad-edge arena. Edge `e` belongs to quad `e / 4`; `e ^ 2` is its
/// reverse and `e + 1 (mod 4)` its dual. Only primal edges carry an origin.
pub struct QuadEdge {
    next: Vec<u32>,
    org: Vec<u32>,
    dead: Vec<bool>,
}

#[inline(always)]
fn rot(e: u32) -> u32 {
    (e & !3) | ((e + 1) & 3)
}
#[inline(always)]
fn sym(e: u32) -> u32 {
    e ^ 2
}
#[inline(always)]
fn invrot(e: u32) -> u32 {
    (e & !3) | ((e + 3) & 3)
}

impl QuadEdge {
    fn with_capacity(n: usize) -> Self {
        QuadEdge {
            next: Vec::with_capacity(12 * n),
            org: Vec::with_capacity(12 * n),
            dead: Vec::with_capacity(3 * n),
        }
    }
    #[inline(always)]
    fn onext(&self, e: u32) -> u32 {
        self.next[e as usize]
    }
    #[inline(always)]
    fn oprev(&self, e: u32) -> u32 {
        rot(self.onext(rot(e)))
    }
    #[inline(always)]
    fn lnext(&self, e: u32) -> u32 {
        rot(self.onext(invrot(e)))
    }
    #[inline(always)]
    fn rprev(&self, e: u32) -> u32 {
        self.onext(sym(e))
    }
    #[inline(always)]
    fn org(&self, e: u32) -> u32 {
        self.org[e as usize]
    }
    #[inline(always)]
    fn dest(&self, e: u32) -> u32 {
        self.org[sym(e) as usize]
    }
    fn make_edge(&mut self, a: u32, b: u32) -> u32 {
        let e = self.next.len() as u32;
        self.next.extend_from_slice(&[e, e + 3, e + 2, e + 1]);
        self.org.extend_from_slice(&[a, NONE, b, NONE]);
        self.dead.push(false);
        e
    }
    fn splice(&mut self, a: u32, b: u32) {
        let alpha = rot(self.onext(a));
        let beta = rot(self.onext(b));
        self.next.swap(a as usize, b as usize);
        self.next.swap(alpha as usize, beta as usize);
    }
    fn connect(&mut self, a: u32, b: u32) -> u32 {
        let e = self.make_edge(self.dest(a), self.org(b));
        let la = self.lnext(a);
        self.splice(e, la);
        self.splice(sym(e), b);
        e
    }
    fn delete(&mut self, e: u32) {
        let o = self.oprev(e);
        self.splice(e, o);
        let s = sym(e);
        let o = self.oprev(s);
        self.splice(s, o);
        self.dead[(e >> 2) as usize] = true;
    }
    /// Number of live edges.
    pub fn edges(&self) -> usize {
        self.dead.iter().filter(|d| !**d).count()
    }
}

struct Dc<'a, Pr: Predicates> {
    pts: &'a [P],
    q: QuadEdge,
    incircle_tests: u64,
    /// Loop iterations left before giving up; only inconsistent (inexact)
    /// predicates can exhaust it.
    budget: u64,
    _pr: std::marker::PhantomData<Pr>,
}

impl<Pr: Predicates> Dc<'_, Pr> {
    #[inline(always)]
    fn p(&self, v: u32) -> P {
        self.pts[v as usize]
    }
    #[inline(always)]
    fn ccw(&self, a: u32, b: u32, c: u32) -> bool {
        Pr::orient(self.p(a), self.p(b), self.p(c)) > 0.0
    }
    #[inline(always)]
    fn rightof(&self, x: u32, e: u32) -> bool {
        self.ccw(x, self.q.dest(e), self.q.org(e))
    }
    #[inline(always)]
    fn leftof(&self, x: u32, e: u32) -> bool {
        self.ccw(x, self.q.org(e), self.q.dest(e))
    }
    #[inline(always)]
    fn tick(&mut self) -> bool {
        if self.budget == 0 {
            return false;
        }
        self.budget -= 1;
        true
    }
    #[inline(always)]
    fn incircle(&mut self, a: u32, b: u32, c: u32, d: u32) -> bool {
        self.incircle_tests += 1;
        Pr::incircle(self.p(a), self.p(b), self.p(c), self.p(d)) > 0.0
    }

    /// Triangulates the sorted vertices `s`, returning the counterclockwise
    /// convex hull edge out of the leftmost vertex and the clockwise one out
    /// of the rightmost.
    fn solve(&mut self, s: &[u32]) -> (u32, u32) {
        let q = &mut self.q;
        if s.len() == 2 {
            let a = q.make_edge(s[0], s[1]);
            return (a, sym(a));
        }
        if s.len() == 3 {
            let a = q.make_edge(s[0], s[1]);
            let b = q.make_edge(s[1], s[2]);
            q.splice(sym(a), b);
            if self.ccw(s[0], s[1], s[2]) {
                self.q.connect(b, a);
                return (a, sym(b));
            } else if self.ccw(s[0], s[2], s[1]) {
                let c = self.q.connect(b, a);
                return (sym(c), c);
            }
            return (a, sym(b));
        }
        let mid = s.len() / 2;
        let (mut ldo, mut ldi) = self.solve(&s[..mid]);
        if self.budget == 0 {
            return (ldo, ldi);
        }
        let (mut rdi, mut rdo) = self.solve(&s[mid..]);
        if self.budget == 0 {
            return (ldo, rdo);
        }
        // lower common tangent
        loop {
            if !self.tick() {
                return (ldo, rdo);
            }
            if self.leftof(self.q.org(rdi), ldi) {
                ldi = self.q.lnext(ldi);
            } else if self.rightof(self.q.org(ldi), rdi) {
                rdi = self.q.rprev(rdi);
            } else {
                break;
            }
        }
        let mut basel = self.q.connect(sym(rdi), ldi);
        if self.q.org(ldi) == self.q.org(ldo) {
            ldo = sym(basel);
        }
        if self.q.org(rdi) == self.q.org(rdo) {
            rdo = basel;
        }
        // merge
        loop {
            if !self.tick() {
                return (ldo, rdo);
            }
            let mut lcand = self.q.onext(sym(basel));
            if self.rightof(self.q.dest(lcand), basel) {
                loop {
                    let nxt = self.q.onext(lcand);
                    let (bd, bo, ld, nd) = (
                        self.q.dest(basel),
                        self.q.org(basel),
                        self.q.dest(lcand),
                        self.q.dest(nxt),
                    );
                    if !self.tick() || !self.incircle(bd, bo, ld, nd) {
                        break;
                    }
                    self.q.delete(lcand);
                    lcand = nxt;
                }
            }
            let mut rcand = self.q.oprev(basel);
            if self.rightof(self.q.dest(rcand), basel) {
                loop {
                    let nxt = self.q.oprev(rcand);
                    let (bd, bo, rd, nd) = (
                        self.q.dest(basel),
                        self.q.org(basel),
                        self.q.dest(rcand),
                        self.q.dest(nxt),
                    );
                    if !self.tick() || !self.incircle(bd, bo, rd, nd) {
                        break;
                    }
                    self.q.delete(rcand);
                    rcand = nxt;
                }
            }
            let lvalid = self.rightof(self.q.dest(lcand), basel);
            let rvalid = self.rightof(self.q.dest(rcand), basel);
            if !lvalid && !rvalid {
                break;
            }
            let take_right = !lvalid || {
                rvalid && {
                    let (a, b, c, d) = (
                        self.q.dest(lcand),
                        self.q.org(lcand),
                        self.q.org(rcand),
                        self.q.dest(rcand),
                    );
                    self.incircle(a, b, c, d)
                }
            };
            basel = if take_right {
                self.q.connect(rcand, sym(basel))
            } else {
                self.q.connect(sym(basel), sym(lcand))
            };
        }
        (ldo, rdo)
    }

    fn triangles(&self) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(2 * self.pts.len());
        for (qi, dead) in self.q.dead.iter().enumerate() {
            if *dead {
                continue;
            }
            for e in [4 * qi as u32, 4 * qi as u32 + 2] {
                let e1 = self.q.lnext(e);
                let e2 = self.q.lnext(e1);
                if self.q.lnext(e2) == e && e < e1 && e < e2 {
                    let (a, b, c) = (self.q.org(e), self.q.org(e1), self.q.org(e2));
                    if self.ccw(a, b, c) {
                        out.push([a, b, c]);
                    }
                }
            }
        }
        out
    }
}

/// Counters from a divide and conquer run.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub edges_made: usize,
    pub edges_alive: usize,
    pub incircle_tests: u64,
}

/// Triangulates `pts` by divide and conquer with the given predicates.
pub fn triangulate_with<Pr: Predicates>(pts: &[P]) -> Result<(Mesh, Stats), Failure> {
    let mut idx: Vec<u32> = (0..pts.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| {
        let (p, q) = (pts[a as usize], pts[b as usize]);
        p[0].total_cmp(&q[0])
            .then(p[1].total_cmp(&q[1]))
            .then(a.cmp(&b))
    });
    idx.dedup_by(|a, b| pts[*a as usize] == pts[*b as usize]);
    let duplicates = pts.len() - idx.len();
    if idx.len() < 3 {
        return Ok((
            Mesh {
                triangles: vec![],
                duplicates,
            },
            Stats::default(),
        ));
    }
    let logn = 64 - (idx.len() as u64).leading_zeros() as u64;
    let budget = (16 * logn + 64) * idx.len() as u64;
    let mut dc = Dc::<Pr> {
        pts,
        q: QuadEdge::with_capacity(idx.len()),
        incircle_tests: 0,
        budget,
        _pr: std::marker::PhantomData,
    };
    dc.solve(&idx);
    if dc.budget == 0 {
        return Err(Failure::Stuck);
    }
    let stats = Stats {
        edges_made: dc.q.dead.len(),
        edges_alive: dc.q.edges(),
        incircle_tests: dc.incircle_tests,
    };
    Ok((
        Mesh {
            triangles: dc.triangles(),
            duplicates,
        },
        stats,
    ))
}

/// Triangulates with exact predicates.
pub fn triangulate(pts: &[P]) -> Mesh {
    triangulate_with::<crate::predicates::Robust>(pts)
        .expect("exact predicates cannot fail")
        .0
}
