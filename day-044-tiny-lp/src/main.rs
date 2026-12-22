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
        _ => {
            let r = dense::solve(&m.relaxation());
            println!("{}: {} {} ({} pivots)", m.name, r.status.name(), r.objective, r.iterations);
        }
    }
}
