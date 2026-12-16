"""Plays matches between tiny-chess configurations, and against Stockfish
limited to a set Elo, and reports scores with Elo differences.

Every pairing plays each of the 24 openings in bench/openings.py once with
each color. Games end by the rules (python-chess claims threefold and
fifty-move draws) or are adjudicated a draw at 240 plies.

    python bench/match.py ablations [--ms 40] [--workers 4]
    python bench/match.py stockfish [--ms 100] [--elos 1320,1600,1900]
"""
import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openings import OPENINGS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target" / "release" / "tchess")
SF = "/usr/games/stockfish"
GAMES = ROOT / "bench" / "games"

ABLATIONS = {
    "no TT": {"TT": False},
    "no null move": {"NullMove": False},
    "no LMR": {"LMR": False},
    "no killers/history": {"Killers": False, "History": False},
    "no quiescence": {"Quiescence": False},
    "material eval": {"Eval": "Material"},
    "bare alpha-beta": {"TT": False, "NullMove": False, "LMR": False, "Killers": False,
                        "History": False, "Aspiration": False, "CheckExtension": False},
}


def open_engine(spec):
    kind, opts = spec
    eng = chess.engine.SimpleEngine.popen_uci(BIN if kind == "tiny" else SF, timeout=10)
    eng.configure(opts)
    return eng


def play_game(job):
    a_spec, b_spec, opening, a_white, ms = job
    a, b = open_engine(a_spec), open_engine(b_spec)
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    white, black = (a, b) if a_white else (b, a)
    gid = object()  # a new game object makes python-chess send ucinewgame
    while not board.is_game_over(claim_draw=True) and board.ply() < 240:
        eng = white if board.turn == chess.WHITE else black
        r = eng.play(board, chess.engine.Limit(time=ms / 1000), game=gid)
        board.push(r.move)
    a.quit()
    b.quit()
    res = board.result(claim_draw=True)
    if res == "*":
        res = "1/2-1/2"
    a_score = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
    if not a_white:
        a_score = 1.0 - a_score
    game = chess.pgn.Game.from_board(board)
    game.headers["Result"] = res
    return a_score, str(game), board.ply()


def elo(score: float, n: int, wins: int, draws: int, losses: int):
    s = min(max(score, 1e-3), 1 - 1e-3)
    d = -400 * math.log10(1 / s - 1)
    var = (wins * (1 - s) ** 2 + draws * (0.5 - s) ** 2 + losses * s ** 2) / n
    se = math.sqrt(var / n)
    lo = min(max(s - 1.96 * se, 1e-3), 1 - 1e-3)
    hi = min(max(s + 1.96 * se, 1e-3), 1 - 1e-3)
    return d, -400 * math.log10(1 / lo - 1), -400 * math.log10(1 / hi - 1)


def run_pairing(label, a_spec, b_spec, ms, workers):
    jobs = [(a_spec, b_spec, o, w, ms) for o in OPENINGS for w in (True, False)]
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(play_game, jobs))
    scores = [r[0] for r in results]
    wins, draws = scores.count(1.0), scores.count(0.5)
    losses = len(scores) - wins - draws
    total = sum(scores) / len(scores)
    d, lo, hi = elo(total, len(scores), wins, draws, losses)
    GAMES.mkdir(exist_ok=True)
    safe = label.replace(" ", "_").replace("/", "-")
    (GAMES / f"{safe}.pgn").write_text("\n\n".join(r[1] for r in results) + "\n")
    plies = sum(r[2] for r in results) / len(results)
    if wins == len(scores) or losses == len(scores):
        diff = "too lopsided to measure"
    else:
        diff = f"{d:+.0f} [{lo:+.0f}, {hi:+.0f}]"
    print(f"| {label} | {wins}-{draws}-{losses} | {100 * total:.1f}% | {diff} | {plies:.0f} |", flush=True)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ablations", "stockfish"])
    ap.add_argument("--ms", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--elos", default="1320,1600,1900")
    args = ap.parse_args()
    print(f"| Full engine vs | W-D-L | Score | Elo difference [95%] | Mean plies |")
    print("|---|---|---:|---|---:|")
    full = ("tiny", {})
    if args.what == "ablations":
        for name, opts in ABLATIONS.items():
            run_pairing(name, full, ("tiny", opts), args.ms, args.workers)
    else:
        for e in args.elos.split(","):
            sf = ("sf", {"UCI_LimitStrength": True, "UCI_Elo": int(e), "Threads": 1, "Hash": 16})
            run_pairing(f"Stockfish 16 at UCI_Elo {e}", full, sf, args.ms, args.workers)


if __name__ == "__main__":
    main()
