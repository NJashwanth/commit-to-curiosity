"""tqr: make, read and explain QR codes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from . import decode as dec, experiments as ex, matrix as mx, qr, render, scan, tables


def _make(args) -> qr.QRCode:
    return qr.make(args.text, args.level, args.version, args.mode, args.mask, not args.no_boost, eci=args.eci)


def cmd_encode(args) -> int:
    q = _make(args)
    summary = f"version {q.version} ({q.size}x{q.size}), level {q.level}, mask {q.mask}, " \
              f"{q.plan.payload_bits} data bits of {tables.data_codewords(q.version, q.level) * 8}"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".svg":
            out.write_text(render.to_svg(q.modules, args.scale, args.border))
        elif out.suffix == ".txt":
            out.write_text(render.to_text(q.modules, invert=args.invert) + "\n")
        else:
            render.to_image(q.modules, args.scale, args.border).save(out)
        print(f"wrote {out}: {summary}")
    else:
        print(render.to_text(q.modules, invert=args.invert))
        print(summary)
    return 0


def cmd_decode(args) -> int:
    img = Image.open(args.image)
    try:
        r = scan.scan(img)
    except dec.DecodeError as e:
        print(f"no QR code read: {e}", file=sys.stderr)
        return 1
    d = r.decoded
    print(d.text)
    if args.verbose:
        print(f"version {d.version}, level {d.level}, mask {d.mask}, {d.errors} errors and {d.erasures} "
              f"erasures corrected, binarization {r.method}{', mirrored' if d.mirrored else ''}", file=sys.stderr)
    if args.debug:
        scan.debug_overlay(img, r).save(args.debug)
        print(f"wrote {args.debug}", file=sys.stderr)
    return 0


def cmd_explain(args) -> int:
    q = _make(args)
    p = q.plan
    print(f"{args.text!r}\n")
    print(f"version {q.version} ({q.size}x{q.size} modules), level {q.level}")
    print("segments:")
    for s in p.segments:
        label = s.text if s.mode.name != "ECI" else s.text
        print(f"  {s.mode.name.lower():<13} {s.num_chars:>4} chars  {s.bit_length(q.version):>5} bits  {label[:40]!r}")
    cap = tables.data_codewords(q.version, q.level) * 8
    print(f"  {p.payload_bits} bits used of {cap} ({cap - p.payload_bits} left for terminator and padding)")
    sizes, nsym = tables.block_sizes(q.version, q.level)
    print(f"blocks: {len(sizes)} x (data {', '.join(map(str, sorted(set(sizes))))} + {nsym} check bytes), "
          f"each fixes {nsym // 2} bad bytes or {nsym} known-bad ones")
    for i, (b, e) in enumerate(zip(p.blocks[:3], p.ecc[:3])):
        print(f"  block {i + 1}: data {bytes(b[:10]).hex(' ')}{' ...' if len(b) > 10 else ''}")
        print(f"           check {bytes(e[:10]).hex(' ')}{' ...' if len(e) > 10 else ''}")
    if len(p.blocks) > 3:
        print(f"  ... {len(p.blocks) - 3} more blocks")
    print(f"format bits {mx.format_bits(q.level, q.mask):015b}" +
          (f", version bits {mx.version_bits(q.version):018b}" if q.version >= 7 else ""))
    if q.penalties:
        print("mask penalties (runs, 2x2 blocks, finder-like, balance):")
        for k, pen in enumerate(q.penalties):
            mark = "  <- chosen" if k == q.mask else ""
            print(f"  mask {k}: {sum(pen):>5} = {pen[0]:>4} + {pen[1]:>4} + {pen[2]:>4} + {pen[3]:>3}{mark}")
    print()
    print(render.to_text(q.modules))
    return 0


def cmd_verify(args) -> int:
    r = ex.verify(args.cases, args.seed)
    n = r["cases"]
    print(f"{n} random symbols (versions {r['versions'][0]}-{r['versions'][1]}, all levels and masks, four alphabets)")
    print(f"  matrix identical to Nayuki's qrcodegen: {r['identical_qrcodegen']}/{n}")
    print(f"  mask penalty equal to segno's scoring:  {r['penalty_equal_segno']}/{n}")
    print(f"  tiny-qr decodes its own matrix:         {r['self_decode']}/{n}")
    print(f"  zxing-cpp reads tiny-qr's PNG:          {r['zxing_reads_ours']}/{n}")
    print(f"  OpenCV reads tiny-qr's PNG:             {r['opencv_reads_ours']}/{n}")
    print(f"  tiny-qr reads segno's PNG:              {r['ours_reads_segno']}/{n}")
    print(f"  segno wrote an extra 0x00 pad byte in   {r['segno_pad_quirk']}/{n} (bit stream ended on a byte boundary)")
    if r["missing"]:
        print(f"  not installed, counted as 0: {', '.join(r['missing'])}")
    print(f"  {r['seconds']:.1f} s")
    return 0


def cmd_robustness(args) -> int:
    r = ex.robustness(args.per_kind, args.seed)
    n = r["per_kind"]
    print(f"read rate on simulated camera pictures ({n} per row, 10 to 300 characters, 3 to 6 px modules)")
    print(f"  {'distortion':<14} {'tiny-qr':>8} {'zxing-cpp':>10} {'opencv':>8}")
    totals = {"tiny-qr": 0, "zxing-cpp": 0, "opencv": 0}
    for kind, row in r["rows"].items():
        cells = []
        for k in ("tiny-qr", "zxing-cpp", "opencv"):
            v = row[k]
            cells.append("-" if v is None else f"{v}/{n}")
            totals[k] += v or 0
        print(f"  {kind:<14} {cells[0]:>8} {cells[1]:>10} {cells[2]:>8}")
    total = n * len(r["rows"])
    print(f"  {'total':<14} {totals['tiny-qr']:>4}/{total} {totals['zxing-cpp']:>6}/{total} {totals['opencv']:>4}/{total}")
    s = r["seconds"]
    print(f"  time: tiny-qr {s['tiny-qr']:.1f} s, zxing-cpp {s['zxing-cpp']:.1f} s, opencv {s['opencv']:.1f} s")
    return 0


def cmd_damage(args) -> int:
    r = ex.damage(args.trials, version=args.version, seed=args.seed)
    print(f"read rate after one square blot (version {r['version']}, same text at every level, {r['trials']} trials each)")
    print("  blot area " + "".join(f"{f:>7.0%}" for f in r["fractions"]))
    for level in tables.LEVELS:
        cells = "".join(f"{r['table'][(level, f)][0]:>7.0%}" for f in r["fractions"])
        print(f"  level {level}   {cells}   (nominal {tables.LEVEL_RECOVERY[level]:.0%})")
    if r["table"][("L", r["fractions"][0])][1] is not None:
        print("  zxing-cpp on the same pictures:")
        for level in tables.LEVELS:
            cells = "".join(f"{r['table'][(level, f)][1]:>7.0%}" for f in r["fractions"])
            print(f"  level {level}   {cells}")
    return 0


def cmd_bench(args) -> int:
    print(f"{'version':>7} {'modules':>8} {'bytes':>6} {'encode':>9} {'decode':>9} {'scan':>9}")
    for row in ex.bench(args.repeats):
        print(f"{row['version']:>7} {row['size']:>5}^2 {row['bytes']:>6} {row['encode_ms']:>7.1f}ms "
              f"{row['decode_ms']:>7.1f}ms {row['scan_ms']:>7.1f}ms")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tqr", description="QR codes from scratch: encode, decode, explain")
    sub = p.add_subparsers(dest="cmd", required=True)

    def symbol_args(sp):
        sp.add_argument("text")
        sp.add_argument("-l", "--level", default="M", choices=list("LMQH"))
        sp.add_argument("-v", "--version", type=int)
        sp.add_argument("--mode", default="optimal",
                        choices=["auto", "optimal", "numeric", "alphanumeric", "byte", "kanji"])
        sp.add_argument("--mask", type=int, choices=range(8))
        sp.add_argument("--no-boost", action="store_true", help="keep the level asked for")
        sp.add_argument("--eci", type=int, help="ECI assignment, e.g. 26 for UTF-8")

    e = sub.add_parser("encode", help="make a QR code (PNG, SVG, text, or the terminal)")
    symbol_args(e)
    e.add_argument("-o", "--output")
    e.add_argument("--scale", type=int, default=8)
    e.add_argument("--border", type=int, default=4)
    e.add_argument("--invert", action="store_true", help="light modules on a dark terminal")
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", help="read a QR code from a picture")
    d.add_argument("image")
    d.add_argument("--debug", help="write an overlay showing what was found")
    d.add_argument("-V", "--verbose", action="store_true")
    d.set_defaults(func=cmd_decode)

    x = sub.add_parser("explain", help="show every step of encoding")
    symbol_args(x)
    x.set_defaults(func=cmd_explain)

    v = sub.add_parser("verify", help="compare with qrcodegen, segno, zxing-cpp and OpenCV")
    v.add_argument("--cases", type=int, default=300)
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("robustness", help="read rate on simulated camera pictures")
    r.add_argument("--per-kind", type=int, default=30)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=cmd_robustness)

    g = sub.add_parser("damage", help="read rate after a blot, per error correction level")
    g.add_argument("--trials", type=int, default=20)
    g.add_argument("--version", type=int, default=7)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_damage)

    b = sub.add_parser("bench", help="encode, decode and scan timings")
    b.add_argument("--repeats", type=int, default=3)
    b.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
