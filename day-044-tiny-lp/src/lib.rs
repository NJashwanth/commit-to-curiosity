//! tiny-lp: linear and mixed-integer programming from scratch.

pub mod check;
pub mod dense;
pub mod gen;
pub mod lpformat;
pub mod lu;
pub mod simplex;
pub mod mip;
pub mod model;
pub mod mps;
pub mod util;

pub use model::{Model, Sense, INF};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
    TimeLimit,
    NodeLimit,
    Numerical,
}

impl Status {
    pub fn name(&self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Unbounded => "unbounded",
            Status::IterationLimit => "iteration limit",
            Status::TimeLimit => "time limit",
            Status::NodeLimit => "node limit",
            Status::Numerical => "numerical trouble",
        }
    }
}
