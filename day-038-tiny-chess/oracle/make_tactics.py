"""Builds a tactics suite with Stockfish as the oracle.

Stockfish at a low skill level plays games from the 24 bench openings; every
third position from move 6 on is analysed by full-strength Stockfish to
depth 14 with two lines. Four worker processes each take a quarter of the
games and a quarter of the target size. A position joins the suite when the best move is
a forced mate in at most 5, or when it is at least 150 centipawns better than
any other move while the position is not already decided (|score| <= 400).
The suite is written to oracle/tactics.epd as "FEN; bm <uci>; kind <mate|only>".

    python oracle/make_tactics.py [--limit 200] [--workers 4]
"""
import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from openings import OPENINGS  # noqa: E402

SF = "/usr/games/stockfish"
OUT = Path(__file__).resolve().parent / "tactics.epd"


def collect(job):
    worker, workers, limit = job
    rng = random.Random(38 + worker)
    player = chess.engine.SimpleEngine.popen_uci(SF)
    player.configure({"Skill Level": 3, "Threads": 1})
    judge = chess.engine.SimpleEngine.popen_uci(SF)
    judge.configure({"Threads": 1, "Hash": 64})
    suite, seen = [], set()
    game = worker
    while len(suite) < limit and game < 400:
        b = chess.Board()
        for san in OPENINGS[game % len(OPENINGS)].split():
            b.push_san(san)
        game += workers
        while not b.is_game_over() and b.ply() < 160 and len(suite) < limit:
            r = player.play(b, chess.engine.Limit(time=0.01))
            b.push(r.move)
            if b.ply() < 12 or b.ply() % 3 or b.is_game_over() or b.epd() in seen:
                continue
            seen.add(b.epd())
            infos = judge.analyse(b, chess.engine.Limit(depth=14), multipv=2)
            if len(infos) < 2:
                continue
            s1, s2 = infos[0]["score"].relative, infos[1]["score"].relative
            best = infos[0]["pv"][0]
            if s1.is_mate() and 0 < s1.mate() <= 5 and not (s2.is_mate() and s2.mate() > 0):
                kind = "mate"
            elif not s1.is_mate() and not s2.is_mate() and abs(s1.score()) <= 400 \
                    and s1.score() - s2.score() >= 150:
                kind = "only"
            else:
                continue
            # Random play gives many near-identical positions; thin them out.
            if kind == "only" and rng.random() < 0.15:
                continue
            suite.append((f"{b.fen()}; bm {best.uci()}; kind {kind}", game))
            print(f"w{worker} {len(suite):3d} {kind:4s} {b.fen()} {b.san(best)}", flush=True)
    player.quit()
    judge.quit()
    return suite, game


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    w = args.workers
    jobs = [(i, w, args.limit // w) for i in range(w)]
    with ProcessPoolExecutor(w) as ex:
        parts = list(ex.map(collect, jobs))
    suite = [line for part, _ in parts for line, _ in part]
    games = sum(len({g for _, g in part}) for part, _ in parts)
    mates = sum("kind mate" in s for s in suite)
    OUT.write_text("\n".join(suite) + "\n")
    print(f"{len(suite)} positions ({mates} mates, {len(suite) - mates} only-moves) "
          f"from {games} games -> {OUT.name}")


if __name__ == "__main__":
    main()
