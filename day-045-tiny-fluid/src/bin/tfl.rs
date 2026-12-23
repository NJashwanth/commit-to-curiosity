fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match tiny_fluid::cli::run(&args) {
        Ok(out) => print!("{}", out),
        Err(e) => {
            eprintln!("tfl: {}", e);
            std::process::exit(2);
        }
    }
}
