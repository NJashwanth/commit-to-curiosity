use tiny_chess::bitboard::tables;
use std::time::Instant;

fn main() {
    let t = Instant::now();
    let tb = tables();
    println!(
        "found 128 magics in {:.1} ms after {} candidates; rook table {} entries, bishop table {}",
        t.elapsed().as_secs_f64() * 1e3,
        tb.magic_candidates,
        tb.rook_table.len(),
        tb.bishop_table.len()
    );
}
