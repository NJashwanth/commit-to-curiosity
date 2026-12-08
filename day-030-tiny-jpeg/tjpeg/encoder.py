"""A JPEG encoder that reproduces libjpeg-turbo's output byte for byte.

Pipeline: RGB -> YCbCr (fixed point) -> edge padding and chroma downsampling ->
level shift -> islow forward DCT -> reciprocal quantization -> zigzag ->
run-length symbols -> Huffman codes (standard or optimized tables) -> markers.
Baseline sequential and progressive (libjpeg's default scan script) are supported.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .bitio import BitWriter
from .color import downsample, pad_edges, rgb_to_ycbcr
from .dct import fdct_islow, quantize
from .frame import Component, Frame, mcu_order
from .huffman import HuffmanTable, magnitude_bits, optimal_table
from .tables import (
    STD_AC_CHROMINANCE,
    STD_AC_LUMINANCE,
    STD_DC_CHROMINANCE,
    STD_DC_LUMINANCE,
    SUBSAMPLING,
    ZIGZAG,
    quant_tables,
)

SOI, EOI, SOF0, SOF1, SOF2, DHT, DQT, DRI, SOS, APP0 = (
    0xD8, 0xD9, 0xC0, 0xC1, 0xC2, 0xC4, 0xDB, 0xDD, 0xDA, 0xE0,
)


@dataclass(frozen=True)
class Scan:
    """One scan of a progressive script: components, spectral band Ss..Se, approximation bits Ah/Al."""

    comps: tuple[int, ...]
    ss: int
    se: int
    ah: int
    al: int


def simple_progression(ncomps: int) -> list[Scan]:
    """libjpeg's jpeg_simple_progression script (what Pillow's progressive=True uses)."""
    allc = tuple(range(ncomps))
    if ncomps == 3:
        return [
            Scan(allc, 0, 0, 0, 1),
            Scan((0,), 1, 5, 0, 2),
            Scan((2,), 1, 63, 0, 1),
            Scan((1,), 1, 63, 0, 1),
            Scan((0,), 6, 63, 0, 2),
            Scan((0,), 1, 63, 2, 1),
            Scan(allc, 0, 0, 1, 0),
            Scan((2,), 1, 63, 1, 0),
            Scan((1,), 1, 63, 1, 0),
            Scan((0,), 1, 63, 1, 0),
        ]
    scans = [Scan(allc, 0, 0, 0, 1)]
    scans += [Scan((c,), 1, 5, 0, 2) for c in allc]
    scans += [Scan((c,), 6, 63, 0, 2) for c in allc]
    scans += [Scan((c,), 1, 63, 2, 1) for c in allc]
    scans += [Scan(allc, 0, 0, 1, 0)]
    scans += [Scan((c,), 1, 63, 1, 0) for c in allc]
    return scans


def _segment(marker: int, body: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(body) + 2) + body


def _component_blocks(plane: np.ndarray, frame: Frame, c: Component, qtable: np.ndarray) -> np.ndarray:
    """Pad, downsample, transform and quantize one component -> (bh, bw, 64) coefficients."""
    fh, fv = frame.hmax // c.h, frame.vmax // c.v
    rows = -(-frame.height // frame.vmax) * frame.vmax
    full = pad_edges(plane, rows, c.bw * 8 * fh)
    samples = pad_edges(downsample(full, fh, fv), c.bh * 8, c.bw * 8)
    blocks = samples.reshape(c.bh, 8, c.bw, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8) - 128
    return quantize(fdct_islow(blocks), qtable).reshape(c.bh, c.bw, 64)


def _with_dummy_blocks(coefs: np.ndarray, frame: Frame, c: Component) -> np.ndarray:
    """Pad to whole MCUs with libjpeg's dummy blocks: zero AC, DC copied from a neighbour."""
    out = np.zeros((frame.mcuy * c.v, frame.mcux * c.h, 64), dtype=np.int64)
    out[: c.bh, : c.bw] = coefs
    out[: c.bh, c.bw :, 0] = coefs[:, -1:, 0]
    for r in range(c.bh, out.shape[0]):
        for m in range(frame.mcux):
            out[r, m * c.h : (m + 1) * c.h, 0] = out[r - 1, m * c.h + c.h - 1, 0]
    return out


def prepare(
    image: np.ndarray, quality: int = 75, subsampling: str = "420"
) -> tuple[Frame, list[np.ndarray]]:
    """Everything up to the entropy coder: a frame whose components hold quantized coefficients."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    lum, chrom = quant_tables(quality)
    if arr.ndim == 2:
        planes = [arr.astype(np.int64)]
        comps = [Component(1, 1, 1, 0)]
        qtables = [lum]
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if subsampling not in SUBSAMPLING:
            raise ValueError(f"subsampling must be one of {sorted(SUBSAMPLING)}")
        planes = list(rgb_to_ycbcr(arr))
        (yh, yv), _, _ = SUBSAMPLING[subsampling]
        comps = [Component(1, yh, yv, 0, 0, 0), Component(2, 1, 1, 1, 1, 1), Component(3, 1, 1, 1, 1, 1)]
        qtables = [lum, chrom]
    else:
        raise ValueError("image must be HxW grayscale or HxWx3 RGB")
    height, width = arr.shape[:2]
    if not (0 < width < 65536 and 0 < height < 65536):
        raise ValueError("image dimensions must be 1..65535")
    frame = Frame(width, height, comps)
    for plane, c in zip(planes, comps):
        coefs = _component_blocks(plane, frame, c, qtables[c.tq])
        c.coefs = _with_dummy_blocks(coefs, frame, c) if len(comps) > 1 else coefs
    return frame, qtables


# ---------------------------------------------------------------- entropy coding
# An event is (table key, symbol, extra bits, number of extra bits). Keys 0..3 are DC
# tables, 4..7 AC tables. A key of -1 is a restart marker; -2 is raw bits with no symbol.

def _dc_bits(diff: int) -> tuple[int, int, int]:
    nbits = magnitude_bits(diff)
    return nbits, (diff if diff >= 0 else diff - 1) & ((1 << nbits) - 1), nbits


def _sequential_events(frame: Frame, comps: list[Component], restart: int):
    blocks, owner, per_mcu = mcu_order(frame, comps)
    zz = blocks[:, ZIGZAG]
    ac = zz[:, 1:]
    nzb, nzk = np.nonzero(ac)
    vals = ac[nzb, nzk].tolist()
    nzk = (nzk + 1).tolist()
    starts = np.searchsorted(nzb, np.arange(len(zz) + 1)).tolist()
    dcs = zz[:, 0].tolist()
    owner = owner.tolist()
    dkeys = [c.td for c in comps]
    akeys = [4 + c.ta for c in comps]
    last = [0] * len(comps)
    mcu = 0
    rst = 0
    for b in range(len(zz)):
        if b % per_mcu == 0:
            if restart and mcu and mcu % restart == 0:
                yield (-1, rst, 0, 0)
                rst = (rst + 1) & 7
                last = [0] * len(comps)
            mcu += 1
        ci = owner[b]
        diff = dcs[b] - last[ci]
        last[ci] = dcs[b]
        yield (dkeys[ci],) + _dc_bits(diff)
        akey = akeys[ci]
        prev = 0
        for j in range(starts[b], starts[b + 1]):
            k = nzk[j]
            v = vals[j]
            run = k - prev - 1
            while run > 15:
                yield (akey, 0xF0, 0, 0)
                run -= 16
            nbits = magnitude_bits(v)
            yield (akey, (run << 4) | nbits, (v if v >= 0 else v - 1) & ((1 << nbits) - 1), nbits)
            prev = k
        if prev < 63:
            yield (akey, 0x00, 0, 0)


class _ProgressiveScanCoder:
    """Port of libjpeg's jcphuff.c for one scan: EOB runs and buffered correction bits."""

    MAX_CORR_BITS = 1000

    def __init__(self, scan: Scan, key: int):
        self.scan = scan
        self.key = key
        self.eobrun = 0
        self.be: list[int] = []
        self.events: list[tuple[int, int, int, int]] = []

    def emit_eobrun(self) -> None:
        if self.eobrun > 0:
            nbits = self.eobrun.bit_length() - 1
            self.events.append((self.key, nbits << 4, self.eobrun & ((1 << nbits) - 1), nbits))
            self.eobrun = 0
            self.events.extend((-2, 0, bit, 1) for bit in self.be)
            self.be = []

    def ac_first(self, block: list[int]) -> None:
        s = self.scan
        r = 0
        for k in range(s.ss, s.se + 1):
            temp = block[k]
            if temp == 0:
                r += 1
                continue
            if temp < 0:
                temp = (-temp) >> s.al
                temp2 = ~temp
            else:
                temp >>= s.al
                temp2 = temp
            if temp == 0:
                r += 1
                continue
            self.emit_eobrun()
            while r > 15:
                self.events.append((self.key, 0xF0, 0, 0))
                r -= 16
            nbits = temp.bit_length()
            self.events.append((self.key, (r << 4) + nbits, temp2 & ((1 << nbits) - 1), nbits))
            r = 0
        if r > 0:
            self.eobrun += 1
            if self.eobrun == 0x7FFF:
                self.emit_eobrun()

    def ac_refine(self, block: list[int]) -> None:
        s = self.scan
        absvalues = [0] * 64
        eob = 0
        for k in range(s.ss, s.se + 1):
            temp = abs(block[k]) >> s.al
            absvalues[k] = temp
            if temp == 1:
                eob = k
        r = 0
        br: list[int] = []
        for k in range(s.ss, s.se + 1):
            temp = absvalues[k]
            if temp == 0:
                r += 1
                continue
            while r > 15 and k <= eob:
                self.emit_eobrun()
                self.events.append((self.key, 0xF0, 0, 0))
                r -= 16
                self.events.extend((-2, 0, bit, 1) for bit in br)
                br = []
            if temp > 1:
                br.append(temp & 1)
                continue
            self.emit_eobrun()
            self.events.append((self.key, (r << 4) + 1, 0 if block[k] < 0 else 1, 1))
            self.events.extend((-2, 0, bit, 1) for bit in br)
            br = []
            r = 0
        if r > 0 or br:
            self.eobrun += 1
            self.be.extend(br)
            if self.eobrun == 0x7FFF or len(self.be) > self.MAX_CORR_BITS - 64 + 1:
                self.emit_eobrun()


def _progressive_events(frame: Frame, scan: Scan, restart: int) -> list[tuple[int, int, int, int]]:
    comps = [frame.components[i] for i in scan.comps]
    blocks, owner, per_mcu = mcu_order(frame, comps)
    zz = blocks[:, ZIGZAG]
    if scan.ss == 0:  # DC scans, possibly interleaved
        events = []
        last = [0] * len(comps)
        rst = 0
        dc = zz[:, 0].tolist()
        owner = owner.tolist()
        for b in range(len(zz)):
            if restart and b and b % (restart * per_mcu) == 0:
                events.append((-1, rst, 0, 0))
                rst = (rst + 1) & 7
                last = [0] * len(comps)
            if scan.ah == 0:
                v = dc[b] >> scan.al
                diff = v - last[owner[b]]
                last[owner[b]] = v
                events.append((comps[owner[b]].td,) + _dc_bits(diff))
            else:
                events.append((-2, 0, (dc[b] >> scan.al) & 1, 1))
        return events
    coder = _ProgressiveScanCoder(scan, 4 + comps[0].ta)
    step = coder.ac_first if scan.ah == 0 else coder.ac_refine
    rst = 0
    rows = zz.tolist()
    for b, row in enumerate(rows):
        if restart and b and b % restart == 0:
            coder.emit_eobrun()
            coder.events.append((-1, rst, 0, 0))
            rst = (rst + 1) & 7
        step(row)
    coder.emit_eobrun()
    return coder.events


def _count(events, keys: set[int]) -> dict[int, list[int]]:
    freq = {k: [0] * 256 for k in keys}
    for key, sym, _, _ in events:
        if key >= 0:
            freq[key][sym] += 1
    return freq


def _write_events(events, tables: dict[int, HuffmanTable], out: bytearray) -> None:
    w = BitWriter(out)
    codes = {k: t.codes for k, t in tables.items()}
    write = w.write
    for key, sym, bits, nbits in events:
        if key >= 0:
            code, size = codes[key][sym]
            write(code, size)
            if nbits:
                write(bits, nbits)
        elif key == -2:
            write(bits, nbits)
        else:
            w.marker(0xD0 + sym)
    w.flush()


STANDARD_TABLES = {
    0: HuffmanTable(*STD_DC_LUMINANCE),
    1: HuffmanTable(*STD_DC_CHROMINANCE),
    4: HuffmanTable(*STD_AC_LUMINANCE),
    5: HuffmanTable(*STD_AC_CHROMINANCE),
}


def _dht(tables: dict[int, HuffmanTable], keys: list[int], sent: set[int]) -> bytes:
    out = b""
    for key in keys:
        if key in sent:
            continue
        sent.add(key)
        out += _segment(DHT, tables[key].segment(key >> 2, key & 3))
    return out


def _sos(comps: list[Component], ss: int, se: int, ah: int, al: int, progressive: bool) -> bytes:
    body = bytes([len(comps)])
    for c in comps:
        td, ta = c.td, c.ta
        if progressive:  # unused selectors are written as 0, as libjpeg does
            if ss == 0:
                ta = 0
                if ah:
                    td = 0
            else:
                td = 0
        body += bytes([c.cid, (td << 4) | ta])
    return _segment(SOS, body + bytes([ss, se, (ah << 4) | al]))


def encode(
    image: np.ndarray,
    quality: int = 75,
    subsampling: str = "420",
    optimize: bool = False,
    progressive: bool = False,
    restart_interval: int = 0,
) -> bytes:
    """Encode an HxW (grayscale) or HxWx3 (RGB) uint8 array as a JFIF JPEG.

    `restart_interval` is in MCUs (0 = none). Progressive files always use optimized
    Huffman tables, like libjpeg-turbo.
    """
    frame, qtables = prepare(image, quality, subsampling)
    out = bytearray(b"\xff\xd8")
    out += _segment(APP0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    for i, q in enumerate(qtables):
        out += _segment(DQT, bytes([i]) + bytes(int(v) for v in q[ZIGZAG]))
    body = struct.pack(">BHHB", 8, frame.height, frame.width, len(frame.components))
    for c in frame.components:
        body += bytes([c.cid, (c.h << 4) | c.v, c.tq])
    out += _segment(SOF2 if progressive else SOF0, body)
    comps = frame.components
    if not progressive:
        events = list(_sequential_events(frame, comps, restart_interval))
        if optimize:
            keys = {c.td for c in comps} | {4 + c.ta for c in comps}
            freq = _count(events, keys)
            tables = {k: optimal_table(freq[k]) for k in sorted(keys)}
        else:
            tables = STANDARD_TABLES
        order = []
        for c in comps:
            order += [c.td, 4 + c.ta]
        out += _dht(tables, order, set())
        if restart_interval:
            out += _segment(DRI, struct.pack(">H", restart_interval))
        out += _sos(comps, 0, 63, 0, 0, False)
        _write_events(events, tables, out)
    else:
        dri_sent = False
        for scan in simple_progression(len(comps)):
            scomps = [comps[i] for i in scan.comps]
            events = _progressive_events(frame, scan, restart_interval)
            keys = []
            if scan.ss == 0 and scan.ah == 0:
                keys = list(dict.fromkeys(c.td for c in scomps))
            elif scan.ss > 0:
                keys = [4 + scomps[0].ta]
            freq = _count(events, set(keys))
            tables = {k: optimal_table(freq[k]) for k in keys}
            order = []
            for c in scomps:
                if scan.ss == 0 and scan.ah == 0:
                    order.append(c.td)
                if scan.se:
                    order.append(4 + c.ta)
            out += _dht(tables, order, set())
            if restart_interval and not dri_sent:
                out += _segment(DRI, struct.pack(">H", restart_interval))
                dri_sent = True
            out += _sos(scomps, scan.ss, scan.se, scan.ah, scan.al, True)
            _write_events(events, tables, out)
    out += b"\xff\xd9"
    return bytes(out)
