use std::io::IsTerminal;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let open = |name: &str| -> std::io::Result<Box<dyn std::io::Read>> { Ok(Box::new(std::fs::File::open(name)?)) };
    let stdout = std::io::stdout();
    let tty = stdout.is_terminal();
    let code = tiny_regex::cli::run(
        &args,
        &mut std::io::stdin().lock(),
        &open,
        &mut stdout.lock(),
        &mut std::io::stderr(),
        tty,
    );
    std::process::exit(code);
}
