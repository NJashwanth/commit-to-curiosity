fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match tiny_delaunay::cli::run(&args) {
        Ok(out) => print!("{out}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
