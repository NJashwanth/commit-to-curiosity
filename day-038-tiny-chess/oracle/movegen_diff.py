"""Differential test of tiny-chess move generation against python-chess.

Plays seeded random games (with a bias toward captures, promotions and
checks so that odd positions come up), sends every position's FEN to
`tchess legal`, and compares the set of legal moves and the normalized FEN
(python-chess's X-FEN en passant rule) with python-chess. Then compares
perft(3) on a sample of positions.

    python oracle/movegen_diff.py [--games 400] [--seed 1]
"""
import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "tchess"


def random_positions(games: int, seed: int):
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        b = chess.Board()
        for _ in range(rng.randint(20, 300)):
            moves = list(b.legal_moves)
            if not moves:
                break
            spicy = [m for m in moves if b.is_capture(m) or m.promotion or b.gives_check(m)]
            m = rng.choice(spicy) if spicy and rng.random() < 0.35 else rng.choice(moves)
            b.push(m)
            out.append(b.fen(en_passant="xfen"))
            if b.is_insufficient_material():
                break
    return out


def perft(b: chess.Board, d: int) -> int:
    if d == 1:
        return b.legal_moves.count()
    n = 0
    for m in b.legal_moves:
        b.push(m)
        n += perft(b, d - 1)
        b.pop()
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--perft-sample", type=int, default=150)
    args = ap.parse_args()

    fens = random_positions(args.games, args.seed)
    t = time.time()
    res = subprocess.run([str(BIN), "legal"], input="\n".join(fens) + "\n",
                         capture_output=True, text=True, check=True)
    lines = res.stdout.splitlines()
    assert len(lines) == len(fens)
    mismatches = 0
    stats = {"castles": 0, "en_passant": 0, "promotions": 0, "checks": 0, "mates": 0}
    for fen, line in zip(fens, lines):
        b = chess.Board(fen)
        want = sorted(m.uci() for m in b.legal_moves)
        got_fen, got_moves = line.split("|")
        got = got_moves.split() if got_moves else []
        stats["castles"] += sum(b.is_castling(m) for m in b.legal_moves)
        stats["en_passant"] += sum(b.is_en_passant(m) for m in b.legal_moves)
        stats["promotions"] += sum(m.promotion is not None for m in b.legal_moves)
        stats["checks"] += b.is_check()
        stats["mates"] += b.is_checkmate()
        if got != want or got_fen != b.fen(en_passant="xfen"):
            mismatches += 1
            if mismatches <= 5:
                print("MISMATCH", fen, "\n  ours  ", got_fen, got, "\n  theirs", want)
    print(f"{len(fens)} positions from {args.games} random games, {mismatches} mismatches "
          f"({time.time() - t:.1f} s)")
    print("legal moves seen: " + ", ".join(f"{k} {v}" for k, v in stats.items()))

    rng = random.Random(args.seed + 1)
    sample = rng.sample(fens, min(args.perft_sample, len(fens)))
    bad = 0
    total = 0
    for fen in sample:
        out = subprocess.run([str(BIN), "perft", "3", *fen.split()],
                             capture_output=True, text=True, check=True).stdout
        ours = int(out.split("=")[1].split()[0])
        theirs = perft(chess.Board(fen), 3)
        total += theirs
        if ours != theirs:
            bad += 1
            print("PERFT MISMATCH", fen, ours, theirs)
    print(f"perft(3) on {len(sample)} sampled positions: {total} nodes, {bad} mismatches")
    return 1 if mismatches or bad else 0


if __name__ == "__main__":
    sys.exit(main())
