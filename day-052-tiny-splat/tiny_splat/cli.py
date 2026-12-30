"""Command line entry point."""

from __future__ import annotations

import argparse

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tiny_splat", description="3D Gaussian Splatting in NumPy")
    p.add_argument("--version", action="version", version=__version__)
    p.add_subparsers(dest="cmd")  # commands arrive as the pipeline grows
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        parser.print_help()
        return 1
    return args.func(args)
