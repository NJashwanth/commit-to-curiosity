"""Checks against other implementations and the measurements in the README.

The oracles are optional: anything not installed is reported as skipped.
"""

from __future__ import annotations

import io
import random
import time

import numpy as np

from . import decode as dec, matrix as mx, photo, qr, render, scan, segments as seg, tables


def _try_import(name: str):
    try:
        return __import__(name)
    except ImportError:  # pragma: no cover - depends on what is installed
        return None


POOLS = {
    "numeric": "0123456789",
    "alphanumeric": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:",
    "latin": "abcdefghijklmnopqrstuvwxyz,.!?-éü ",
    "utf8": "aé✓z€ ",
}


def random_case(rnd: random.Random, max_len: int = 400):
    kind = rnd.choice(list(POOLS))
    text = "".join(rnd.choice(POOLS[kind]) for _ in range(rnd.randint(1, max_len)))
    return text, rnd.choice("LMQH")


def _nayuki(qrcodegen, text: str, level: str, version: int, mask: int) -> np.ndarray:
    s = seg.single_segment(text)
    Q = qrcodegen.QrSegment
    if s.mode is seg.Mode.NUMERIC:
        segs = [Q.make_numeric(text)]
    elif s.mode is seg.Mode.ALPHANUMERIC:
        segs = [Q.make_alphanumeric(text)]
    else:
        segs = [Q.make_bytes(seg.text_bytes(text)[0])]
    E = qrcodegen.QrCode.Ecc
    ecc = {"L": E.LOW, "M": E.MEDIUM, "Q": E.QUARTILE, "H": E.HIGH}[level]
    c = qrcodegen.QrCode.encode_segments(segs, ecc, version, version, mask, False)
    n = c.get_size()
    return np.array([[c.get_module(x, y) for x in range(n)] for y in range(n)], np.uint8)


def verify(cases: int = 300, seed: int = 0) -> dict:
    """Byte-identical matrices, matching penalty scores, and cross-decoding."""
    rnd = random.Random(seed)
    qrcodegen, segno, zxingcpp, cv2 = (_try_import(n) for n in ("qrcodegen", "segno", "zxingcpp", "cv2"))
    se = __import__("segno.encoder").encoder if segno else None
    out = {"cases": cases, "identical_qrcodegen": 0, "penalty_equal_segno": 0, "self_decode": 0,
           "zxing_reads_ours": 0, "opencv_reads_ours": 0, "ours_reads_segno": 0, "segno_pad_quirk": 0,
           "versions": set(), "missing": [n for n, m in (("qrcodegen", qrcodegen), ("segno", segno),
                                                          ("zxing-cpp", zxingcpp), ("opencv", cv2)) if m is None]}
    det = cv2.QRCodeDetector() if cv2 else None
    start = time.perf_counter()
    for _ in range(cases):
        text, level = random_case(rnd)
        mask = rnd.randrange(8)
        q = qr.make(text, level, mask=mask, boost=False)
        out["versions"].add(q.version)
        if qrcodegen and np.array_equal(_nayuki(qrcodegen, text, level, q.version, mask), q.modules):
            out["identical_qrcodegen"] += 1
        if se and mx.penalty(q.modules) == se.mask_scores([bytearray(r) for r in q.modules], q.size, q.size):
            out["penalty_equal_segno"] += 1
        if dec.decode_matrix(q.modules).text == text:
            out["self_decode"] += 1
        img = render.to_image(q.modules, scale=4)
        if zxingcpp and [r.text for r in zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode)] == [text]:
            out["zxing_reads_ours"] += 1
        if det is not None:
            s, _, _ = det.detectAndDecode(np.asarray(img))
            out["opencv_reads_ours"] += s == text
        if segno:
            s = segno.make(text, error=level, boost_error=False, micro=False)
            sm = np.array([list(r) for r in s.matrix], np.uint8)
            if scan.scan(render.to_image(sm, scale=4)).text == text:
                out["ours_reads_segno"] += 1
            bits = seg.total_bits([seg.single_segment(text)], s.version)
            cap = tables.data_codewords(s.version, level) * 8
            end = bits + min(4, cap - bits)
            out["segno_pad_quirk"] += end % 8 == 0 and end < cap
    out["seconds"] = time.perf_counter() - start
    out["versions"] = (min(out["versions"]), max(out["versions"]))
    return out


DISTORTIONS = ("clean", "rotation", "perspective", "blur", "noise", "low contrast", "uneven light", "everything")


def distortion(kind: str, rnd: random.Random) -> dict:
    kw: dict = {}
    if kind == "rotation":
        kw["angle"] = rnd.uniform(0, 360)
    elif kind == "perspective":
        kw.update(tilt=rnd.uniform(0.15, 0.4), angle=rnd.uniform(-30, 30))
    elif kind == "blur":
        kw["blur"] = rnd.uniform(1, 2.5)
    elif kind == "noise":
        kw["noise"] = rnd.uniform(20, 50)
    elif kind == "low contrast":
        kw.update(contrast=rnd.uniform(0.15, 0.35), noise=5)
    elif kind == "uneven light":
        kw["gradient"] = rnd.uniform(0.5, 0.85)
    elif kind == "everything":
        kw.update(angle=rnd.uniform(0, 360), tilt=rnd.uniform(0, 0.3), blur=rnd.uniform(0, 1.5),
                  noise=rnd.uniform(0, 20), gradient=rnd.uniform(0, 0.6), contrast=rnd.uniform(0.4, 1))
    return kw


def robustness(per_kind: int = 30, seed: int = 0) -> dict:
    """Read rate of tiny-qr, zxing-cpp and OpenCV on simulated camera pictures."""
    rnd = random.Random(seed)
    zxingcpp, cv2 = _try_import("zxingcpp"), _try_import("cv2")
    det = cv2.QRCodeDetector() if cv2 else None
    rows = {k: {"tiny-qr": 0, "zxing-cpp": None if not zxingcpp else 0, "opencv": None if not cv2 else 0}
            for k in DISTORTIONS}
    secs = {"tiny-qr": 0.0, "zxing-cpp": 0.0, "opencv": 0.0}
    for i in range(per_kind * len(DISTORTIONS)):
        kind = DISTORTIONS[i % len(DISTORTIONS)]
        text = "".join(rnd.choice("abcdefghij0123456789 ") for _ in range(rnd.randint(10, 300)))
        q = qr.make(text, rnd.choice("LMQH"))
        img = photo.photograph(q.modules, scale=rnd.choice([3, 4, 5, 6]), seed=i, **distortion(kind, rnd))
        t = time.perf_counter()
        try:
            rows[kind]["tiny-qr"] += scan.scan(img).text == text
        except dec.DecodeError:
            pass
        secs["tiny-qr"] += time.perf_counter() - t
        if zxingcpp:
            t = time.perf_counter()
            rows[kind]["zxing-cpp"] += any(r.text == text for r in zxingcpp.read_barcodes(img))
            secs["zxing-cpp"] += time.perf_counter() - t
        if det is not None:
            t = time.perf_counter()
            try:
                s, _, _ = det.detectAndDecode(np.asarray(img))
            except Exception:  # pragma: no cover - OpenCV raises on some degenerate inputs
                s = ""
            rows[kind]["opencv"] += s == text
            secs["opencv"] += time.perf_counter() - t
    return {"per_kind": per_kind, "rows": rows, "seconds": secs}


def damage(trials: int = 20, fractions=(0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28), version: int = 7, seed: int = 0) -> dict:
    """Read rate after one square blot covers part of the symbol, per level.

    Every level carries the same text (sized to fit level H at this version),
    so only the share of check bytes differs.
    """
    rnd = random.Random(seed)
    zxingcpp = _try_import("zxingcpp")
    n_chars = tables.data_codewords(version, "H") - 2  # byte mode header takes 2 bytes
    table: dict = {}
    for level in tables.LEVELS:
        for frac in fractions:
            ok = zx = 0
            for t in range(trials):
                text = "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n_chars))
                q = qr.make(text, level, version=version, boost=False)
                dirty = photo.stain(q.modules, frac, seed=rnd.randrange(1 << 30))
                img = render.to_image(dirty, scale=4)
                try:
                    ok += scan.scan(img).text == text
                except dec.DecodeError:
                    pass
                if zxingcpp:
                    zx += any(r.text == text for r in zxingcpp.read_barcodes(img))
            table[(level, frac)] = (ok / trials, zx / trials if zxingcpp else None)
    return {"version": version, "trials": trials, "fractions": list(fractions), "table": table}


def bench(repeats: int = 3) -> list[dict]:
    rows = []
    for v in (1, 10, 25, 40):
        n = tables.data_codewords(v, "M") - 3
        text = "".join(random.Random(v).choice("abcdefghij") for _ in range(n))
        t = time.perf_counter()
        for _ in range(repeats):
            q = qr.make(text, "M", version=v, boost=False)
        enc = (time.perf_counter() - t) / repeats
        t = time.perf_counter()
        for _ in range(repeats):
            dec.decode_matrix(q.modules)
        de = (time.perf_counter() - t) / repeats
        img = render.to_image(q.modules, scale=4)
        t = time.perf_counter()
        for _ in range(repeats):
            scan.scan(img)
        sc = (time.perf_counter() - t) / repeats
        rows.append({"version": v, "size": q.size, "bytes": n, "encode_ms": enc * 1e3,
                     "decode_ms": de * 1e3, "scan_ms": sc * 1e3, "pixels": img.size[0]})
    return rows


def png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
