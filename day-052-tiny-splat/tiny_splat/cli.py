"""Command line: fetch a scene (more commands arrive as the pipeline grows)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__

LEGO_HELP = ("NeRF Synthetic is distributed by the NeRF authors as nerf_synthetic.zip on Google "
             "Drive. Download it and pass --src path/to/nerf_synthetic.zip (or the lego folder), "
             "or use --scene toybox for the built-in procedural scene.")


def _scene_dir(args) -> Path:
    return Path(args.data) if args.data else Path("data") / args.scene


def cmd_fetch(args) -> int:
    out = _scene_dir(args)
    if args.scene == "toybox":
        from .scene import generate
        counts = (args.train, args.val, args.test)
        generate(out, args.res, counts, seed=args.seed)
        print(f"wrote procedural scene toybox at {args.res}x{args.res} to {out}")
        return 0
    if not args.src:
        print(f"error: no source for scene '{args.scene}'. {LEGO_HELP}", file=sys.stderr)
        return 2
    from .data import prepare_scene
    src = Path(args.src)
    if src.is_dir() and (src / args.scene / "transforms_train.json").exists():
        src = src / args.scene
    prepare_scene(src, out, args.res)
    print(f"wrote {args.scene} at {args.res}x{args.res} to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tiny_splat", description="3D Gaussian Splatting in NumPy")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")

    f = sub.add_parser("fetch", help="prepare a scene at a given resolution")
    f.add_argument("--scene", default="toybox")
    f.add_argument("--res", type=int, default=100)
    f.add_argument("--src", help="nerf_synthetic.zip or a scene folder")
    f.add_argument("--data", help="output folder (default data/<scene>)")
    f.add_argument("--train", type=int, default=100)
    f.add_argument("--val", type=int, default=25)
    f.add_argument("--test", type=int, default=200)
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(func=cmd_fetch)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        parser.print_help()
        return 1
    return args.func(args)
