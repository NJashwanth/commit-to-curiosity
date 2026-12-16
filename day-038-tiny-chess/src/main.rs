use std::io::{self, BufReader};
use std::sync::{Arc, Mutex};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "uci" {
        tiny_chess::uci::run(BufReader::new(io::stdin()), Arc::new(Mutex::new(io::stdout())));
        return;
    }
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut out = io::stdout().lock();
    let code = tiny_chess::cli::run(&args, &mut input, &mut out);
    std::process::exit(code);
}
