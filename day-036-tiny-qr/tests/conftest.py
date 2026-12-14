import random

import numpy as np
import pytest


def random_text(rnd: random.Random, kind: str, n: int) -> str:
    pools = {
        "numeric": "0123456789",
        "alphanumeric": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:",
        "latin": "abcdefghijklmnopqrstuvwxyz,.!?-éü ",
        "utf8": "aé✓z€ ",
    }
    return "".join(rnd.choice(pools[kind]) for _ in range(n))


def nayuki_matrix(text, level, version, mask):
    """The same symbol from Nayuki's qrcodegen (segments built the same way)."""
    qrcodegen = pytest.importorskip("qrcodegen")
    from tqr import segments as seg

    s = seg.single_segment(text)
    if s.mode is seg.Mode.NUMERIC:
        segs = [qrcodegen.QrSegment.make_numeric(text)]
    elif s.mode is seg.Mode.ALPHANUMERIC:
        segs = [qrcodegen.QrSegment.make_alphanumeric(text)]
    else:
        segs = [qrcodegen.QrSegment.make_bytes(seg.text_bytes(text)[0])]
    ecc = {"L": qrcodegen.QrCode.Ecc.LOW, "M": qrcodegen.QrCode.Ecc.MEDIUM,
           "Q": qrcodegen.QrCode.Ecc.QUARTILE, "H": qrcodegen.QrCode.Ecc.HIGH}[level]
    q = qrcodegen.QrCode.encode_segments(segs, ecc, version, version, mask, False)
    n = q.get_size()
    return np.array([[q.get_module(x, y) for x in range(n)] for y in range(n)], np.uint8)
