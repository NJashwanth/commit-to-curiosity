//! Incremental Delaunay triangulation (Bowyer-Watson) with ghost triangles.
//!
//! Every convex hull edge has a ghost triangle on its outside whose third
//! vertex is a point at infinity. That makes the triangulation a closed
//! surface: every triangle has three neighbours, a point outside the hull
//! lands in a ghost, and inserting it is the same operation as inserting a
//! point inside. A ghost (x, y, inf) "contains p in its circumcircle" when p is
//! strictly to the outside of the hull edge x-y, or on the open segment.
//!
//! Each insertion walks from the last new triangle to the one containing the
//! point, grows the cavity of triangles whose circumcircle contains it
//! strictly, and fills the cavity with a fan of new triangles around it.

use crate::mesh::Mesh;
use crate::order::{Order, insertion_order};
use crate::predicates::{P, Predicates};
use crate::rng::Rng;

pub const INF: u32 = u32::MAX;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Tri {
    /// Counterclockwise vertices; one may be `INF` for a ghost.
    pub v: [u32; 3],
    /// `n[i]` is the neighbour across the edge opposite `v[i]`.
    pub n: [u32; 3],
}

/// Why an insertion failed. With exact predicates none of these can happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The point location walk went round in circles.
    WalkLoop { point: u32 },
    /// The cavity was not a disk star-shaped from the new point.
    BadCavity { point: u32 },
    /// Divide and conquer's merge did not finish within any sane budget.
    Stuck,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub walk_steps: u64,
    pub cavity_triangles: u64,
    pub conflict_tests: u64,
    pub inserted: u64,
    pub duplicates: u64,
}

pub struct Delaunay<'a, Pr: Predicates> {
    pub pts: &'a [P],
    pub tris: Vec<Tri>,
    pub stats: Stats,
    mark: Vec<u32>,
    stamp: u32,
    start_of: Vec<u32>,
    hint: u32,
    rng: Rng,
    cavity: Vec<u32>,
    stack: Vec<u32>,
    boundary: Vec<(u32, u32, u32, u8)>,
    _pr: std::marker::PhantomData<Pr>,
}

#[inline(always)]
fn is_ghost(t: &Tri) -> bool {
    t.v[0] == INF || t.v[1] == INF || t.v[2] == INF
}

impl<'a, Pr: Predicates> Delaunay<'a, Pr> {
    fn new(pts: &'a [P], seed: u64) -> Self {
        Delaunay {
            pts,
            tris: Vec::with_capacity(2 * pts.len() + 8),
            stats: Stats::default(),
            mark: Vec::new(),
            stamp: 0,
            start_of: vec![NONE; pts.len() + 1],
            hint: 0,
            rng: Rng::new(seed ^ 0xD1B5),
            cavity: Vec::new(),
            stack: Vec::new(),
            boundary: Vec::new(),
            _pr: std::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn p(&self, v: u32) -> P {
        self.pts[v as usize]
    }

    /// Does triangle `t` conflict with (contain in its circumcircle) point p?
    #[inline]
    fn conflict(&self, t: u32, p: P) -> bool {
        let tr = &self.tris[t as usize];
        let v = tr.v;
        if let Some(k) = v.iter().position(|&x| x == INF) {
            let x = self.p(v[(k + 1) % 3]);
            let y = self.p(v[(k + 2) % 3]);
            let o = Pr::orient(x, y, p);
            if o > 0.0 {
                return true;
            }
            if o < 0.0 {
                return false;
            }
            // collinear: inside the open segment?
            if x[0] != y[0] {
                (x[0] < p[0] && p[0] < y[0]) || (y[0] < p[0] && p[0] < x[0])
            } else {
                (x[1] < p[1] && p[1] < y[1]) || (y[1] < p[1] && p[1] < x[1])
            }
        } else {
            Pr::incircle(self.p(v[0]), self.p(v[1]), self.p(v[2]), p) > 0.0
        }
    }

    /// Visibility walk from the hint to a triangle containing p (closed), or
    /// to a ghost whose hull edge p is strictly outside of.
    fn locate(&mut self, p: P, point: u32) -> Result<u32, Failure> {
        let mut t = self.hint;
        if is_ghost(&self.tris[t as usize]) {
            if self.conflict(t, p) {
                return Ok(t);
            }
            let tr = self.tris[t as usize];
            let k = tr.v.iter().position(|&x| x == INF).unwrap();
            t = tr.n[k];
        }
        let mut prev = NONE;
        let limit = 4 * self.tris.len() as u64 + 64;
        let mut steps = 0u64;
        'walk: loop {
            steps += 1;
            if steps > limit {
                return Err(Failure::WalkLoop { point });
            }
            let tr = self.tris[t as usize];
            let r = (self.rng.next_u64() >> 40) as usize % 3;
            for k in 0..3 {
                let i = (r + k) % 3;
                let nb = tr.n[i];
                if nb == prev {
                    continue;
                }
                let a = tr.v[(i + 1) % 3];
                let b = tr.v[(i + 2) % 3];
                if Pr::orient(self.p(a), self.p(b), p) < 0.0 {
                    prev = t;
                    t = nb;
                    if is_ghost(&self.tris[t as usize]) {
                        break 'walk;
                    }
                    continue 'walk;
                }
            }
            break;
        }
        self.stats.walk_steps += steps;
        Ok(t)
    }

    fn bootstrap(&mut self, a: u32, b: u32, c: u32) {
        let (b, c) = if Pr::orient(self.p(a), self.p(b), self.p(c)) > 0.0 {
            (b, c)
        } else {
            (c, b)
        };
        // solid 0, ghosts across the edges opposite a, b and c
        self.tris.push(Tri {
            v: [a, b, c],
            n: [1, 2, 3],
        });
        self.tris.push(Tri {
            v: [c, b, INF],
            n: [3, 2, 0],
        });
        self.tris.push(Tri {
            v: [a, c, INF],
            n: [1, 3, 0],
        });
        self.tris.push(Tri {
            v: [b, a, INF],
            n: [2, 1, 0],
        });
        self.hint = 0;
    }

    /// Inserts point `pi`. Returns false if it duplicates an existing vertex.
    fn insert(&mut self, pi: u32) -> Result<bool, Failure> {
        let p = self.p(pi);
        let t0 = self.locate(p, pi)?;
        for &v in &self.tris[t0 as usize].v {
            if v != INF && self.p(v) == p {
                self.stats.duplicates += 1;
                return Ok(false);
            }
        }
        // grow the cavity
        if self.mark.len() < self.tris.len() {
            self.mark.resize(self.tris.len() + 1024, 0);
        }
        if self.stamp >= u32::MAX - 4 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.stamp = 0;
        }
        self.stamp += 2;
        let (inside, outside) = (self.stamp, self.stamp + 1);
        self.cavity.clear();
        self.boundary.clear();
        self.stack.clear();
        self.mark[t0 as usize] = inside;
        self.stack.push(t0);
        while let Some(c) = self.stack.pop() {
            self.cavity.push(c);
            let tr = self.tris[c as usize];
            for i in 0..3 {
                let nb = tr.n[i];
                let m = self.mark[nb as usize];
                let conflicts = if m == inside {
                    continue;
                } else if m == outside {
                    false
                } else {
                    self.stats.conflict_tests += 1;
                    let yes = self.conflict(nb, p);
                    self.mark[nb as usize] = if yes { inside } else { outside };
                    yes
                };
                if conflicts {
                    self.stack.push(nb);
                } else {
                    let back = self.tris[nb as usize]
                        .n
                        .iter()
                        .position(|&x| x == c)
                        .unwrap() as u8;
                    self.boundary
                        .push((tr.v[(i + 1) % 3], tr.v[(i + 2) % 3], nb, back));
                }
            }
        }
        if self.boundary.len() != self.cavity.len() + 2 {
            return Err(Failure::BadCavity { point: pi });
        }
        if Pr::CHECKED {
            for &(u, v, _, _) in &self.boundary {
                if u != INF && v != INF && Pr::orient(self.p(u), self.p(v), p) <= 0.0 {
                    return Err(Failure::BadCavity { point: pi });
                }
            }
        }
        self.stats.cavity_triangles += self.cavity.len() as u64;
        // fill it with a fan around p, reusing the cavity's slots
        let extra = self.tris.len() as u32;
        self.tris.push(Tri {
            v: [0; 3],
            n: [0; 3],
        });
        self.tris.push(Tri {
            v: [0; 3],
            n: [0; 3],
        });
        let n = self.pts.len();
        let slot_of = |j: usize, cavity: &[u32]| {
            if j < cavity.len() {
                cavity[j]
            } else {
                extra + (j - cavity.len()) as u32
            }
        };
        for j in 0..self.boundary.len() {
            let (u, v, outer, back) = self.boundary[j];
            let t = slot_of(j, &self.cavity);
            self.tris[t as usize] = Tri {
                v: [u, v, pi],
                n: [NONE, NONE, outer],
            };
            self.tris[outer as usize].n[back as usize] = t;
            let ui = if u == INF { n } else { u as usize };
            self.start_of[ui] = t;
        }
        for j in 0..self.boundary.len() {
            let t = slot_of(j, &self.cavity);
            let v = self.tris[t as usize].v[1];
            let vi = if v == INF { n } else { v as usize };
            let nb = self.start_of[vi];
            if nb == NONE {
                return Err(Failure::BadCavity { point: pi });
            }
            self.tris[t as usize].n[0] = nb;
            self.tris[nb as usize].n[1] = t;
        }
        for j in 0..self.boundary.len() {
            let t = slot_of(j, &self.cavity);
            let u = self.tris[t as usize].v[0];
            self.start_of[if u == INF { n } else { u as usize }] = NONE;
            if !is_ghost(&self.tris[t as usize]) {
                self.hint = t;
            }
        }
        self.stats.inserted += 1;
        Ok(true)
    }

    /// Solid triangles as index triples.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.tris
            .iter()
            .filter(|t| !is_ghost(t))
            .map(|t| t.v)
            .collect()
    }

    /// Checks the neighbour links: every link is mutual and the shared edge
    /// matches.
    pub fn check_links(&self) -> Result<(), String> {
        for (ti, t) in self.tris.iter().enumerate() {
            for i in 0..3 {
                let nb = &self.tris[t.n[i] as usize];
                let a = t.v[(i + 1) % 3];
                let b = t.v[(i + 2) % 3];
                let j =
                    nb.n.iter()
                        .position(|&x| x as usize == ti)
                        .ok_or(format!("link {ti}->{} not mutual", t.n[i]))?;
                if nb.v[(j + 1) % 3] != b || nb.v[(j + 2) % 3] != a {
                    return Err(format!(
                        "triangles {ti} and {} disagree on their edge",
                        t.n[i]
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Result of an incremental run: the mesh and its counters.
pub struct Output {
    pub mesh: Mesh,
    pub stats: Stats,
}

/// Builds the full structure, ghosts included. Points before the first
/// non-degenerate triple are collinear with the first two (or duplicates) and
/// go in after it. All-collinear input gives an empty structure.
pub fn build<Pr: Predicates>(
    pts: &[P],
    order: Order,
    seed: u64,
) -> Result<Delaunay<'_, Pr>, Failure> {
    let ord = insertion_order(pts, order, seed);
    let mut d = Delaunay::<Pr>::new(pts, seed);
    let Some(&a) = ord.first() else { return Ok(d) };
    let pa = pts[a as usize];
    let Some(ib) = ord.iter().position(|&i| pts[i as usize] != pa) else {
        return Ok(d);
    };
    let b = ord[ib];
    let pb = pts[b as usize];
    let Some(ic) = ord[ib + 1..]
        .iter()
        .position(|&i| Pr::orient(pa, pb, pts[i as usize]) != 0.0)
    else {
        return Ok(d);
    };
    let ic = ic + ib + 1;
    let c = ord[ic];
    d.bootstrap(a, b, c);
    d.stats.inserted = 3;
    for &i in ord[1..ic]
        .iter()
        .filter(|&&i| i != b)
        .chain(ord[ic + 1..].iter())
    {
        d.insert(i)?;
    }
    Ok(d)
}

/// Triangulates `pts` by inserting them in the given order.
pub fn triangulate_with<Pr: Predicates>(
    pts: &[P],
    order: Order,
    seed: u64,
) -> Result<Output, Failure> {
    let d = build::<Pr>(pts, order, seed)?;
    let triangles = d.triangles();
    let duplicates = pts.len() - crate::mesh::distinct_points(pts);
    Ok(Output {
        mesh: Mesh {
            triangles,
            duplicates,
        },
        stats: d.stats,
    })
}

/// Triangulates with exact predicates in BRIO order.
pub fn triangulate(pts: &[P]) -> Mesh {
    triangulate_with::<crate::predicates::Robust>(pts, Order::Brio, 1)
        .expect("exact predicates cannot fail")
        .mesh
}
