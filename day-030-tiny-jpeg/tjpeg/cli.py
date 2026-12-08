"""tjpeg: command line for the tiny-jpeg codec."""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import decoder, encoder
from .explain import format_trace, trace_block
from .images import IMAGES
from .metrics import bits_per_pixel, psnr

PILLOW_SUB = {"444": 0, "422": 1, "420": 2}
MARKER_NAMES = {
    0xD8: "SOI", 0xD9: "EOI", 0xC0: "SOF0 baseline", 0xC1: "SOF1 extended", 0xC2: "SOF2 progressive",
    0xC4: "DHT", 0xDB: "DQT", 0xDD: "DRI", 0xDA: "SOS", 0xFE: "COM",
}


def load_image(spec: str, size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """A built-in image name (scene, gradient, checker, noise) or a path Pillow can read."""
    if spec in IMAGES:
        return IMAGES[spec](size[1], size[0])
    im = Image.open(spec)
    return np.asarray(im.convert("L" if im.mode in ("L", "1", "I;16") else "RGB"))


def pillow_encode(arr: np.ndarray, quality: int, subsampling: str, **kw) -> bytes:
    buf = io.BytesIO()
    extra = {}
    if arr.ndim == 3:
        extra["subsampling"] = PILLOW_SUB[subsampling]
    if kw.get("restart_interval"):
        extra["restart_marker_blocks"] = kw["restart_interval"]
    Image.fromarray(arr).save(
        buf, "JPEG", quality=quality, optimize=kw.get("optimize", False),
        progressive=kw.get("progressive", False), **extra,
    )
    return buf.getvalue()


def pillow_decode(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data))
    return np.asarray(im.convert("L" if im.mode == "L" else "RGB"))


def _size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    return int(w), int(h or w)


def cmd_encode(args) -> int:
    img = load_image(args.input, args.size)
    opts = dict(optimize=args.optimize, progressive=args.progressive, restart_interval=args.restart)
    t0 = time.perf_counter()
    data = encoder.encode(img, args.quality, args.subsampling, **opts)
    ms = (time.perf_counter() - t0) * 1000
    Path(args.output).write_bytes(data)
    back = decoder.decode(data)
    print(f"{args.output}: {len(data):,} bytes, {bits_per_pixel(len(data), img):.3f} bpp, "
          f"PSNR {psnr(img, back):.2f} dB, encoded in {ms:.0f} ms")
    if args.check:
        same = data == pillow_encode(img, args.quality, args.subsampling, **opts)
        print("Pillow (libjpeg-turbo) writes " + ("the identical file" if same else "a different file"))
        return 0 if same else 1
    return 0


def cmd_decode(args) -> int:
    data = Path(args.input).read_bytes()
    t0 = time.perf_counter()
    img = decoder.decode(data, fancy=not args.box, max_scans=args.scans)
    ms = (time.perf_counter() - t0) * 1000
    Image.fromarray(img).save(args.output)
    print(f"{args.output}: {img.shape[1]}x{img.shape[0]}, decoded in {ms:.0f} ms")
    if args.check:
        same = np.array_equal(img, pillow_decode(data))
        print("Pillow decodes " + ("identical pixels" if same else "different pixels"))
        return 0 if same else 1
    return 0


def cmd_inspect(args) -> int:
    data = Path(args.input).read_bytes()
    jf = decoder.parse(data, decode_scans=False)
    f = jf.frame
    print(f"{args.input}: {len(data):,} bytes, {f.width}x{f.height}, "
          f"{MARKER_NAMES.get(jf.sof, hex(jf.sof))}, {len(jf.scans)} scan(s)")
    for c in f.components:
        print(f"  component {c.cid}: sampling {c.h}x{c.v}, {c.width}x{c.height} samples, "
              f"{c.bw}x{c.bh} blocks, quant table {c.tq}")
    if jf.restart_interval:
        print(f"  restart interval: {jf.restart_interval} MCUs")
    print("markers:")
    for off, m, length in jf.markers:
        name = MARKER_NAMES.get(m, f"APP{m - 0xE0}" if 0xE0 <= m <= 0xEF else hex(m))
        print(f"  {off:>8}  {name:<17} {length or ''}")
    for tq, table in sorted(jf.qtables.items()):
        print(f"quant table {tq} ({jf.qprecision[tq]}-bit), first row: {table[:8].tolist()}")
    for kind, tables in (("DC", jf.dc_tables), ("AC", jf.ac_tables)):
        for th, t in sorted(tables.items()):
            lengths = [n for _, n in t.codes.values()]
            print(f"Huffman {kind}{th}: {len(t.values)} symbols, code lengths {min(lengths)}..{max(lengths)}")
    print("scans:")
    for s in jf.scans:
        band = "DC" if s.ss == 0 else f"AC {s.ss}-{s.se}"
        approx = f"bits {s.al}+" if s.ah == 0 else f"refine bit {s.al}"
        if not f.progressive:
            band, approx = "all 64 coefficients", ""
        print(f"  components {s.comps}: {band} {approx}".rstrip() + f", {s.nbytes:,} bytes, {s.segments} segment(s)")
    return 0


def cmd_explain(args) -> int:
    img = load_image(args.image, args.size)
    print(format_trace(trace_block(img, args.bx, args.by, args.quality)))
    return 0


def _verify_cases(quick: bool):
    from .images import scene

    color = scene(97, 131)
    gray = color[:, :, 1].copy()
    qualities = range(1, 101, 9) if quick else range(1, 101)
    modes = [{}, {"optimize": True}, {"progressive": True}]
    for mode in modes:
        for sub in PILLOW_SUB:
            for q in qualities:
                yield color, q, sub, mode
        for q in qualities:
            yield gray, q, "444", mode


def cmd_verify(args) -> int:
    enc_same = dec_same = total = 0
    failures = []
    t0 = time.perf_counter()
    for img, q, sub, mode in _verify_cases(args.quick):
        total += 1
        ours = encoder.encode(img, q, sub, **mode)
        theirs = pillow_encode(img, q, sub, **mode)
        enc_same += ours == theirs
        dec_same += bool(np.array_equal(decoder.decode(theirs), pillow_decode(theirs)))
        if ours != theirs and len(failures) < 5:
            failures.append((img.shape, q, sub, mode))
    secs = time.perf_counter() - t0
    print(f"{total} settings (qualities, 4:4:4 / 4:2:2 / 4:2:0 / gray, baseline / optimized / progressive)")
    print(f"  encoder: {enc_same}/{total} files byte-identical to Pillow (libjpeg-turbo)")
    print(f"  decoder: {dec_same}/{total} of Pillow's files decoded to identical pixels")
    print(f"  {secs:.1f} s")
    for f in failures:
        print("  differs:", f)
    return 0 if enc_same == dec_same == total else 1


def _time(fn, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def cmd_bench(args) -> int:
    img = load_image(args.image, args.size)
    print(f"{args.image} {img.shape[1]}x{img.shape[0]}")
    print(f"{'quality':>7}  {'4:2:0 bytes':>11} {'bpp':>6} {'PSNR':>6}   {'4:4:4 bytes':>11} {'bpp':>6} {'PSNR':>6}")
    rows = []
    for q in args.qualities:
        row = [q]
        for sub in ("420", "444"):
            data = encoder.encode(img, q, sub)
            row += [len(data), bits_per_pixel(len(data), img), psnr(img, decoder.decode(data))]
        rows.append(row)
        print(f"{q:>7}  {row[1]:>11,} {row[2]:>6.3f} {row[3]:>6.2f}   {row[4]:>11,} {row[5]:>6.3f} {row[6]:>6.2f}")
    base = len(encoder.encode(img, 75))
    opt = len(encoder.encode(img, 75, optimize=True))
    prog = len(encoder.encode(img, 75, progressive=True))
    print(f"\nquality 75, 4:2:0: standard tables {base:,} bytes, optimized {opt:,} "
          f"({100 * (opt - base) / base:+.1f}%), progressive {prog:,} ({100 * (prog - base) / base:+.1f}%)")
    data = encoder.encode(img, 75)
    pdata = encoder.encode(img, 75, progressive=True)
    times = {
        "encode baseline": (_time(lambda: encoder.encode(img, 75)), _time(lambda: pillow_encode(img, 75, "420"))),
        "encode progressive": (
            _time(lambda: encoder.encode(img, 75, progressive=True)),
            _time(lambda: pillow_encode(img, 75, "420", progressive=True)),
        ),
        "decode baseline": (_time(lambda: decoder.decode(data)), _time(lambda: pillow_decode(data))),
        "decode progressive": (_time(lambda: decoder.decode(pdata)), _time(lambda: pillow_decode(pdata))),
    }
    print(f"\n{'':<19}{'tiny-jpeg':>11}{'Pillow':>10}{'ratio':>8}")
    for name, (ours, theirs) in times.items():
        print(f"{name:<19}{ours:>9.0f}ms{theirs:>8.1f}ms{ours / theirs:>7.0f}x")
    return 0


def _save(img: Image.Image, path: str) -> None:
    """Write a sheet as PNG, or as JPEG with this codec when the name ends in .jpg."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if Path(path).suffix.lower() in (".jpg", ".jpeg"):
        Path(path).write_bytes(encoder.encode(np.asarray(img.convert("RGB")), 90))
    else:
        img.save(path)


def _label(img: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + 18), "white")
    out.paste(img.convert("RGB"), (0, 18))
    ImageDraw.Draw(out).text((4, 3), text, fill="black")
    return out


def cmd_scans(args) -> int:
    img = load_image(args.image, args.size)
    data = encoder.encode(img, args.quality, progressive=True)
    jf = decoder.parse(data, decode_scans=False)
    sos = [off for off, m, _ in jf.markers if m == 0xDA]
    ends = sos[1:] + [len(data)]
    frames = []
    print(f"progressive {args.image} at quality {args.quality}: {len(data):,} bytes, {len(jf.scans)} scans")
    for n, s in enumerate(jf.scans, 1):
        out = decoder.decode(data, max_scans=n)
        band = "DC" if s.ss == 0 else f"AC {s.ss}-{s.se}"
        if s.ah:
            what = f"{band}, refine bit {s.al}"
        else:
            what = f"{band}, all bits" if s.al == 0 else f"{band}, top bits (>> {s.al})"
        comps = "+".join({1: "Y", 2: "Cb", 3: "Cr"}.get(c, str(c)) for c in s.comps)
        pct = 100 * ends[n - 1] / len(data)
        score = psnr(img, out)
        print(f"  after scan {n:>2} ({comps:<7} {what:<22}): {pct:5.1f}% of the file, PSNR {score:5.2f} dB")
        frames.append(_label(Image.fromarray(out), f"scan {n}: {pct:.0f}% of bytes, {score:.1f} dB"))
    if args.output:
        cols = 5
        w, h = frames[0].size
        sheet = Image.new("RGB", (cols * w, -(-len(frames) // cols) * h), "white")
        for i, fr in enumerate(frames):
            sheet.paste(fr, ((i % cols) * w, (i // cols) * h))
        _save(sheet, args.output)
        print(f"wrote {args.output}")
    return 0


def cmd_quality(args) -> int:
    img = load_image(args.image, args.size)
    x, y, w, h = args.crop
    tiles = []
    for q in args.qualities:
        data = encoder.encode(img, q)
        crop = decoder.decode(data)[y : y + h, x : x + w]
        tile = Image.fromarray(crop).resize((w * args.zoom, h * args.zoom), Image.NEAREST)
        tiles.append(_label(tile, f"q{q}: {len(data):,} bytes"))
        print(f"quality {q:>3}: {len(data):>8,} bytes, PSNR {psnr(img, decoder.decode(data)):.2f} dB")
    if args.output:
        sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * t.width, 0))
        _save(sheet, args.output)
        print(f"wrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tjpeg", description="A JPEG codec from scratch, bit-exact with libjpeg-turbo.")
    sub = p.add_subparsers(dest="command", required=True)

    def image_args(sp, default="scene"):
        sp.add_argument("--image", default=default, help="built-in image (scene, gradient, checker, noise) or a file")
        sp.add_argument("--size", type=_size, default=(512, 512), help="size of a built-in image, WxH")

    e = sub.add_parser("encode", help="encode an image (or a built-in one) to JPEG")
    e.add_argument("input")
    e.add_argument("output")
    e.add_argument("-q", "--quality", type=int, default=75)
    e.add_argument("-s", "--subsampling", choices=["444", "422", "420", "440", "411"], default="420")
    e.add_argument("--optimize", action="store_true", help="optimal Huffman tables")
    e.add_argument("--progressive", action="store_true")
    e.add_argument("--restart", type=int, default=0, help="restart interval in MCUs")
    e.add_argument("--size", type=_size, default=(512, 512))
    e.add_argument("--check", action="store_true", help="compare with Pillow's file byte for byte")
    e.set_defaults(fn=cmd_encode)

    d = sub.add_parser("decode", help="decode a JPEG to PNG")
    d.add_argument("input")
    d.add_argument("output")
    d.add_argument("--box", action="store_true", help="box chroma upsampling instead of fancy")
    d.add_argument("--scans", type=int, default=None, help="stop after this many scans")
    d.add_argument("--check", action="store_true", help="compare with Pillow's pixels")
    d.set_defaults(fn=cmd_decode)

    i = sub.add_parser("inspect", help="list a JPEG's markers, tables and scans")
    i.add_argument("input")
    i.set_defaults(fn=cmd_inspect)

    x = sub.add_parser("explain", help="trace one 8x8 block through the codec")
    image_args(x)
    x.add_argument("--bx", type=int, default=50, help="block column")
    x.add_argument("--by", type=int, default=18, help="block row")
    x.add_argument("-q", "--quality", type=int, default=50)
    x.set_defaults(fn=cmd_explain)

    v = sub.add_parser("verify", help="compare against Pillow over every quality and mode")
    v.add_argument("--quick", action="store_true", help="every 9th quality only")
    v.set_defaults(fn=cmd_verify)

    b = sub.add_parser("bench", help="size, PSNR and speed")
    image_args(b)
    b.add_argument("--qualities", type=int, nargs="+", default=[10, 25, 50, 75, 90, 95, 100])
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser("scans", help="show a progressive file refining scan by scan")
    image_args(s)
    s.add_argument("-q", "--quality", type=int, default=80)
    s.add_argument("-o", "--output", default=None, help="contact sheet PNG")
    s.set_defaults(fn=cmd_scans)

    q = sub.add_parser("quality", help="zoomed crops at several qualities")
    image_args(q)
    q.add_argument("--qualities", type=int, nargs="+", default=[5, 15, 40, 90])
    q.add_argument("--crop", type=int, nargs=4, default=[168, 352, 96, 72], metavar=("X", "Y", "W", "H"))
    q.add_argument("--zoom", type=int, default=3)
    q.add_argument("-o", "--output", default=None)
    q.set_defaults(fn=cmd_quality)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, OSError) as exc:
        print(f"tjpeg: error: {exc}", file=sys.stderr)
        return 2
