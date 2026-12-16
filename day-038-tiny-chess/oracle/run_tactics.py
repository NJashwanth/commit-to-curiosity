"""Scores tiny-chess configurations on the Stockfish-built tactics suite.

Each configuration gets the same fixed think time per position; a position
counts as solved when the engine's move is Stockfish's best move (for mates,
any move that keeps a forced mate of the same or shorter length is also
accepted, checked by Stockfish).

    python oracle/run_tactics.py [--ms 200] [--workers 4]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "tchess")
SF = "/usr/games/stockfish"
SUITE = Path(__file__).resolve().parent / "tactics.epd"

CONFIGS = {
    "full": {},
    "no TT": {"TT": False},
    "no null move": {"NullMove": False},
    "no LMR": {"LMR": False},
    "no killers/history": {"Killers": False, "History": False},
    "no quiescence": {"Quiescence": False},
    "bare alpha-beta": {"TT": False, "NullMove": False, "LMR": False, "Killers": False,
                        "History": False, "Aspiration": False, "CheckExtension": False},
    "material eval": {"Eval": "Material"},
}


def load():
    out = []
    for line in SUITE.read_text().splitlines():
        fen, bm, kind = [x.strip() for x in line.split(";")]
        out.append((fen, bm.split()[1], kind.split()[1]))
    return out


def solve(job):
    name, ms, items = job
    def start():
        e = chess.engine.SimpleEngine.popen_uci(BIN, timeout=10)
        e.configure(CONFIGS[name])
        return e

    eng = start()
    sf = chess.engine.SimpleEngine.popen_uci(SF, timeout=10)
    res = []
    for fen, bm, kind in items:
        b = chess.Board(fen)
        try:
            r = eng.play(b, chess.engine.Limit(time=ms / 1000), info=chess.engine.INFO_ALL, game=object())
        except (chess.engine.EngineError, TimeoutError) as e:
            print(f"engine error on {fen}: {e!r}; restarting", file=sys.stderr, flush=True)
            eng.close()
            eng = start()
            r = eng.play(b, chess.engine.Limit(time=ms / 1000), info=chess.engine.INFO_ALL, game=object())
        ok = r.move.uci() == bm
        if not ok and kind == "mate":
            want = sf.analyse(b, chess.engine.Limit(depth=16, time=5))["score"].relative.mate()
            b.push(r.move)
            got = sf.analyse(b, chess.engine.Limit(depth=16, time=5))["score"].relative
            ok = got.is_mate() and got.mate() is not None and -got.mate() <= want - 1 and got.mate() <= 0
        depth = r.info.get("depth", 0)
        res.append((kind, ok, depth))
    eng.quit()
    sf.quit()
    return name, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    suite = load()
    chunks = [suite[i::4] for i in range(4)]
    jobs = [(name, args.ms, c) for name in CONFIGS for c in chunks]
    results = {name: [] for name in CONFIGS}
    with ProcessPoolExecutor(args.workers) as ex:
        for name, res in ex.map(solve, jobs):
            results[name] += res
    n_mate = sum(1 for s in suite if s[2] == "mate")
    n_only = len(suite) - n_mate
    print(f"| Configuration | Solved ({len(suite)}) | Mates ({n_mate}) | Only-moves ({n_only}) | Mean depth |")
    print("|---|---:|---:|---:|---:|")
    for name, res in results.items():
        tot = sum(ok for _, ok, _ in res)
        mates = sum(ok for k, ok, _ in res if k == "mate")
        only = sum(ok for k, ok, _ in res if k == "only")
        depth = sum(d for _, _, d in res) / len(res)
        print(f"| {name} | {tot} ({100 * tot / len(res):.1f}%) | {mates} | {only} | {depth:.1f} |")


if __name__ == "__main__":
    sys.exit(main())
