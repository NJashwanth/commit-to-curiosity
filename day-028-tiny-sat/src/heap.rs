//! A binary max-heap of variables ordered by VSIDS activity.
//!
//! The activities live in the solver; the heap only stores variables and
//! each variable's position, so a bump can sift one entry up in O(log n).

use crate::lit::Var;

#[derive(Clone, Debug, Default)]
pub struct VarHeap {
    heap: Vec<Var>,
    pos: Vec<i32>,
}

impl VarHeap {
    pub fn new() -> VarHeap {
        VarHeap::default()
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    pub fn contains(&self, v: Var) -> bool {
        (v as usize) < self.pos.len() && self.pos[v as usize] >= 0
    }

    pub fn insert(&mut self, v: Var, act: &[f64]) {
        let vi = v as usize;
        if vi >= self.pos.len() {
            self.pos.resize(vi + 1, -1);
        }
        if self.pos[vi] >= 0 {
            return;
        }
        self.pos[vi] = self.heap.len() as i32;
        self.heap.push(v);
        self.up(self.heap.len() - 1, act);
    }

    /// Call after `act[v]` grew.
    pub fn increased(&mut self, v: Var, act: &[f64]) {
        if self.contains(v) {
            self.up(self.pos[v as usize] as usize, act);
        }
    }

    pub fn pop_max(&mut self, act: &[f64]) -> Option<Var> {
        let top = *self.heap.first()?;
        let last = self.heap.pop().unwrap();
        self.pos[top as usize] = -1;
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last as usize] = 0;
            self.down(0, act);
        }
        Some(top)
    }

    fn up(&mut self, mut i: usize, act: &[f64]) {
        let v = self.heap[i];
        while i > 0 {
            let parent = (i - 1) / 2;
            let pv = self.heap[parent];
            if act[pv as usize] >= act[v as usize] {
                break;
            }
            self.heap[i] = pv;
            self.pos[pv as usize] = i as i32;
            i = parent;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }

    fn down(&mut self, mut i: usize, act: &[f64]) {
        let v = self.heap[i];
        let n = self.heap.len();
        loop {
            let l = 2 * i + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let c = if r < n && act[self.heap[r] as usize] > act[self.heap[l] as usize] { r } else { l };
            let cv = self.heap[c];
            if act[cv as usize] <= act[v as usize] {
                break;
            }
            self.heap[i] = cv;
            self.pos[cv as usize] = i as i32;
            i = c;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn pops_in_activity_order() {
        let mut rng = Rng::new(5);
        let mut act: Vec<f64> = (0..200).map(|_| rng.unit()).collect();
        let mut h = VarHeap::new();
        for v in 0..200 {
            h.insert(v, &act);
            h.insert(v, &act); // duplicate insert is a no-op
        }
        assert_eq!(h.len(), 200);
        // bump a few while inside the heap
        for v in [3u32, 77, 150] {
            act[v as usize] += 10.0 + v as f64;
            h.increased(v, &act);
        }
        let mut prev = f64::INFINITY;
        let mut popped = Vec::new();
        while let Some(v) = h.pop_max(&act) {
            assert!(act[v as usize] <= prev);
            prev = act[v as usize];
            assert!(!h.contains(v));
            popped.push(v);
        }
        assert_eq!(&popped[..3], &[150, 77, 3]);
        assert!(h.is_empty());
        assert_eq!(h.pop_max(&act), None);
        h.increased(5, &act); // not in heap: ignored
        assert!(!h.contains(10_000));
    }
}
