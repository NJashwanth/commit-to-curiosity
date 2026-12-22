//! tlp: a command-line front end (grows over the next commits).
use tinylp::{dense, mps};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: tlp <file.mps> [info|write]");
        std::process::exit(2);
    }
    let m = mps::read_file(&args[1]).unwrap_or_else(|e| {
        eprintln!("{}", e);
        std::process::exit(1)
    });
    match args.get(2).map(|s| s.as_str()) {
        Some("info") => println!("{} rows, {} columns, {} nonzeros", m.num_rows(), m.num_cols(), m.nnz()),
        Some("write") => print!("{}", mps::write(&m)),
        Some(alg @ ("primal" | "dual" | "auto")) => {
            let opts = tinylp::simplex::LpOptions { algorithm: match alg { "primal" => tinylp::simplex::Algorithm::Primal, "dual" => tinylp::simplex::Algorithm::Dual, _ => tinylp::simplex::Algorithm::Auto }, time_limit: 60.0, verbose: std::env::var("V").is_ok(), ..Default::default() };
            let r = tinylp::simplex::solve(&m.relaxation(), &opts);
            println!("{} {} {} iters {} p1 {} time {:.3} viol {:.1e}", m.name, r.status.name(), r.objective, r.iterations, r.phase1_iterations, r.time, m.max_violation(&r.x));
        }
        Some("mip") => {
            let opts = tinylp::mip::MipOptions { verbose: std::env::var("V").is_ok(), time_limit: 120.0, ..Default::default() };
            let r = tinylp::mip::solve(&m, &opts);
            println!("{} {} {} bound {} nodes {} iters {} time {:.3} root {} cuts {} after {} fixed {}", m.name, r.status.name(), r.objective, r.bound, r.nodes, r.lp_iterations, r.time, r.root_lp, r.cuts, r.root_bound_after_cuts, r.fixed_by_reduced_cost);
        }
        _ => {
            let r = dense::solve(&m.relaxation());
            println!("{}: {} {} ({} pivots)", m.name, r.status.name(), r.objective, r.iterations);
        }
    }
}
