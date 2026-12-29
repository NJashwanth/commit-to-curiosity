fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = std::io::stdout();
    if let Err(e) = tiny_kyber::cli::run(&args, &mut out) {
        eprintln!("tiny-kyber: {e}");
        std::process::exit(1);
    }
}
