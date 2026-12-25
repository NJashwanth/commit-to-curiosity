//! tzstd: for now, the XXH64 of each file (the hash Zstandard checksums with).

fn main() {
    for p in std::env::args().skip(1) {
        let d = std::fs::read(&p).unwrap_or_else(|e| {
            eprintln!("tzstd: {p}: {e}");
            std::process::exit(1)
        });
        println!("{:016x}  {p}", tiny_zstd::xxhash::xxh64(&d, 0));
    }
}
