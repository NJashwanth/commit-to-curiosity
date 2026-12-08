"""A JPEG decoder for baseline, extended sequential and progressive Huffman files.

It parses markers, decodes every scan into one coefficient array per component, then
runs libjpeg-turbo's islow IDCT, fancy upsampling and fixed-point color conversion,
so its pixels match what Pillow (libjpeg-turbo) returns for the same file.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from .bitio import BitReader, extend, split_entropy_data
from .color import pad_edges, upsample, ycbcr_to_rgb
from .dct import idct_islow
from .frame import Component, Frame, block_index
from .huffman import HuffmanTable
from .tables import ZIGZAG


class JPEGError(ValueError):
    """Raised for malformed or unsupported files."""


@dataclass
class ScanInfo:
    comps: list[int]
    ss: int
    se: int
    ah: int
    al: int
    segments: int
    nbytes: int


@dataclass
class JPEGFile:
    """Everything parsed from a file, plus the decoded coefficients."""

    frame: Frame | None = None
    sof: int = 0
    qtables: dict[int, np.ndarray] = field(default_factory=dict)
    qprecision: dict[int, int] = field(default_factory=dict)
    dc_tables: dict[int, HuffmanTable] = field(default_factory=dict)
    ac_tables: dict[int, HuffmanTable] = field(default_factory=dict)
    restart_interval: int = 0
    scans: list[ScanInfo] = field(default_factory=list)
    markers: list[tuple[int, int, int]] = field(default_factory=list)  # (offset, marker, length)
    jfif: dict | None = None
    adobe_transform: int | None = None
    comments: list[bytes] = field(default_factory=list)


def _decode_huff(reader: BitReader, lookup: list[int]) -> int:
    entry = lookup[reader.peek16()]
    if entry == 0:
        raise JPEGError("invalid Huffman code")
    reader.pos += entry >> 8
    return entry & 0xFF


class _ScanDecoder:
    def __init__(self, jf: JPEGFile, comps: list[Component], ss: int, se: int, ah: int, al: int):
        self.jf = jf
        self.comps = comps
        self.ss, self.se, self.ah, self.al = ss, se, ah, al
        self.zz = ZIGZAG.tolist()

    def run(self, segments: list[bytes]) -> None:
        jf = self.jf
        frame = jf.frame
        blocks = block_index(frame, self.comps)
        per_mcu = 1 if len(self.comps) == 1 else sum(c.h * c.v for c in self.comps)
        n_mcu = len(blocks) // per_mcu
        interval = jf.restart_interval or n_mcu
        progressive = frame.progressive
        if not progressive and (self.ss, self.se, self.ah, self.al) != (0, 63, 0, 0):
            raise JPEGError("sequential scan must cover 0..63 with no approximation")
        if progressive and self.ss > 0 and len(self.comps) != 1:
            raise JPEGError("progressive AC scans must have one component")
        if progressive and self.ss == 0 and self.se != 0:
            raise JPEGError("progressive DC scans must have Se = 0")
        if self.ss == 0 and self.ah == 0:
            for c in self.comps:
                if c.td not in jf.dc_tables:
                    raise JPEGError(f"missing DC table {c.td}")
        if self.se > 0:
            for c in self.comps:
                if c.ta not in jf.ac_tables:
                    raise JPEGError(f"missing AC table {c.ta}")
        if progressive:
            if self.ss == 0:
                step = self._dc_first if self.ah == 0 else self._dc_refine
            else:
                step = self._ac_first if self.ah == 0 else self._ac_refine
        else:
            step = self._sequential
        seg = 0
        for start in range(0, n_mcu, interval):
            data = segments[seg] if seg < len(segments) else b""
            seg += 1
            reader = BitReader(data)
            self.pred = [0] * len(self.comps)
            self.eobrun = 0
            for b in range(start * per_mcu, min(start + interval, n_mcu) * per_mcu):
                ci, r, q = blocks[b]
                step(reader, ci, self.comps[ci].coefs[r, q])

    def _receive(self, reader: BitReader, s: int) -> int:
        return extend(reader.read(s), s)

    def _sequential(self, reader: BitReader, ci: int, block: np.ndarray) -> None:
        c = self.comps[ci]
        s = _decode_huff(reader, self.jf.dc_tables[c.td].lookup)
        self.pred[ci] += self._receive(reader, s)
        vals = [0] * 64
        vals[0] = self.pred[ci]
        lookup = self.jf.ac_tables[c.ta].lookup
        zz = self.zz
        k = 1
        while k < 64:
            rs = _decode_huff(reader, lookup)
            r, s = rs >> 4, rs & 15
            if s:
                k += r
                if k > 63:
                    raise JPEGError("AC coefficient index past 63")
                vals[zz[k]] = self._receive(reader, s)
                k += 1
            elif r == 15:
                k += 16
            else:
                break
        block[:] = vals

    def _dc_first(self, reader: BitReader, ci: int, block: np.ndarray) -> None:
        c = self.comps[ci]
        s = _decode_huff(reader, self.jf.dc_tables[c.td].lookup)
        self.pred[ci] += self._receive(reader, s)
        block[0] = self.pred[ci] << self.al

    def _dc_refine(self, reader: BitReader, ci: int, block: np.ndarray) -> None:
        if reader.read(1):
            block[0] |= 1 << self.al

    def _ac_first(self, reader: BitReader, ci: int, block: np.ndarray) -> None:
        if self.eobrun > 0:
            self.eobrun -= 1
            return
        lookup = self.jf.ac_tables[self.comps[ci].ta].lookup
        zz = self.zz
        k = self.ss
        while k <= self.se:
            rs = _decode_huff(reader, lookup)
            r, s = rs >> 4, rs & 15
            if s:
                k += r
                if k > 63:
                    raise JPEGError("AC coefficient index past 63")
                block[zz[k]] = self._receive(reader, s) * (1 << self.al)
            elif r == 15:
                k += 15
            else:
                self.eobrun = (1 << r) - 1
                if r:
                    self.eobrun += reader.read(r)
                break
            k += 1

    def _ac_refine(self, reader: BitReader, ci: int, block: np.ndarray) -> None:
        """Port of libjpeg's decode_mcu_AC_refine (successive approximation, later passes)."""
        p1 = 1 << self.al
        m1 = -1 << self.al
        zz = self.zz
        se = self.se
        k = self.ss
        if self.eobrun == 0:
            lookup = self.jf.ac_tables[self.comps[ci].ta].lookup
            while k <= se:
                rs = _decode_huff(reader, lookup)
                r, s = rs >> 4, rs & 15
                if s:
                    s = p1 if reader.read(1) else m1
                elif r != 15:
                    self.eobrun = 1 << r
                    if r:
                        self.eobrun += reader.read(r)
                    break
                while k <= se:
                    pos = zz[k]
                    coef = int(block[pos])
                    if coef != 0:
                        if reader.read(1) and (coef & p1) == 0:
                            block[pos] = coef + (p1 if coef >= 0 else m1)
                    else:
                        r -= 1
                        if r < 0:
                            break
                    k += 1
                if s and k <= se:
                    block[zz[k]] = s
                k += 1
        if self.eobrun > 0:
            while k <= se:
                pos = zz[k]
                coef = int(block[pos])
                if coef != 0 and reader.read(1) and (coef & p1) == 0:
                    block[pos] = coef + (p1 if coef >= 0 else m1)
                k += 1
            self.eobrun -= 1


def _u16(data: bytes, i: int) -> int:
    return struct.unpack_from(">H", data, i)[0]


def parse(data: bytes, decode_scans: bool = True, max_scans: int | None = None) -> JPEGFile:
    """Parse a JPEG file; with `decode_scans`, entropy-decode scans into coefficients.

    `max_scans` stops decoding after that many scans, which shows what a progressive
    file looks like partway through downloading.
    """
    data = bytes(data)
    if data[:2] != b"\xff\xd8":
        raise JPEGError("not a JPEG file (no SOI marker)")
    jf = JPEGFile()
    jf.markers.append((0, 0xD8, 0))
    i = 2
    n = len(data)
    while True:
        while i < n and data[i] != 0xFF:
            i += 1  # tolerate garbage between segments
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            raise JPEGError("unexpected end of file (no EOI marker)")
        marker = data[i]
        i += 1
        if marker == 0xD9:
            jf.markers.append((i - 2, marker, 0))
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if i + 2 > n:
            raise JPEGError("truncated marker segment")
        length = _u16(data, i)
        body = data[i + 2 : i + length]
        if len(body) != length - 2:
            raise JPEGError("truncated marker segment")
        jf.markers.append((i - 2, marker, length))
        i += length
        if marker == 0xDB:
            _parse_dqt(jf, body)
        elif marker == 0xC4:
            _parse_dht(jf, body)
        elif marker in (0xC0, 0xC1, 0xC2):
            _parse_sof(jf, marker, body)
        elif marker in (0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            raise JPEGError(f"unsupported frame type SOF{marker - 0xC0} (lossless, hierarchical or arithmetic)")
        elif marker == 0xDD:
            jf.restart_interval = _u16(body, 0)
        elif marker == 0xDA:
            decode_this = decode_scans and (max_scans is None or len(jf.scans) < max_scans)
            i = _parse_sos(jf, body, data, i, decode_this)
        elif marker == 0xE0 and body[:5] == b"JFIF\x00":
            jf.jfif = {
                "version": f"{body[5]}.{body[6]:02d}",
                "units": body[7],
                "density": (_u16(body, 8), _u16(body, 10)),
            }
        elif marker == 0xEE and body[:5] == b"Adobe" and len(body) >= 12:
            jf.adobe_transform = body[11]
        elif marker == 0xFE:
            jf.comments.append(body)
    if jf.frame is None:
        raise JPEGError("no frame header")
    return jf


def _parse_dqt(jf: JPEGFile, body: bytes) -> None:
    i = 0
    while i < len(body):
        pq, tq = body[i] >> 4, body[i] & 15
        i += 1
        if pq:
            vals = struct.unpack_from(">64H", body, i)
            i += 128
        else:
            vals = list(body[i : i + 64])
            i += 64
        if len(vals) != 64:
            raise JPEGError("truncated quantization table")
        table = np.zeros(64, dtype=np.int64)
        table[ZIGZAG] = vals
        jf.qtables[tq] = table
        jf.qprecision[tq] = 16 if pq else 8


def _parse_dht(jf: JPEGFile, body: bytes) -> None:
    i = 0
    while i < len(body):
        tc, th = body[i] >> 4, body[i] & 15
        bits = list(body[i + 1 : i + 17])
        count = sum(bits)
        values = list(body[i + 17 : i + 17 + count])
        if len(bits) != 16 or len(values) != count:
            raise JPEGError("truncated Huffman table")
        i += 17 + count
        (jf.ac_tables if tc else jf.dc_tables)[th] = HuffmanTable(bits, values)


def _parse_sof(jf: JPEGFile, marker: int, body: bytes) -> None:
    if jf.frame is not None:
        raise JPEGError("more than one frame header")
    precision, height, width, ncomp = struct.unpack_from(">BHHB", body, 0)
    if precision != 8:
        raise JPEGError(f"{precision}-bit samples are not supported")
    if height == 0 or width == 0:
        raise JPEGError("image has no rows or columns (DNL is not supported)")
    comps = []
    for k in range(ncomp):
        cid, hv, tq = body[6 + 3 * k : 9 + 3 * k]
        if not (1 <= hv >> 4 <= 4 and 1 <= hv & 15 <= 4):
            raise JPEGError("sampling factors must be 1..4")
        comps.append(Component(cid, hv >> 4, hv & 15, tq))
    jf.sof = marker
    jf.frame = Frame(width, height, comps, progressive=marker == 0xC2)
    jf.frame.allocate()


def _parse_sos(jf: JPEGFile, body: bytes, data: bytes, i: int, decode: bool) -> int:
    if jf.frame is None:
        raise JPEGError("scan before frame header")
    ns = body[0]
    comps = []
    for k in range(ns):
        cid, t = body[1 + 2 * k : 3 + 2 * k]
        try:
            c = jf.frame.component(cid)
        except ValueError as exc:
            raise JPEGError(str(exc)) from None
        c.td, c.ta = t >> 4, t & 15
        comps.append(c)
    ss, se, a = body[1 + 2 * ns : 4 + 2 * ns]
    segments, end = split_entropy_data(data, i)
    jf.scans.append(ScanInfo([c.cid for c in comps], ss, se, a >> 4, a & 15, len(segments), end - i))
    if decode:
        _ScanDecoder(jf, comps, ss, se, a >> 4, a & 15).run(segments)
    return end


def component_planes(jf: JPEGFile) -> list[np.ndarray]:
    """Inverse DCT every component, cropped to its real (downsampled) size."""
    planes = []
    for c in jf.frame.components:
        if c.tq not in jf.qtables:
            raise JPEGError(f"missing quantization table {c.tq}")
        coefs = c.coefs[: c.bh, : c.bw].reshape(-1, 8, 8)
        pixels = idct_islow(coefs, jf.qtables[c.tq])
        plane = pixels.reshape(c.bh, c.bw, 8, 8).transpose(0, 2, 1, 3).reshape(c.bh * 8, c.bw * 8)
        planes.append(plane[: c.height, : c.width])
    return planes


def to_pixels(jf: JPEGFile, fancy: bool = True) -> np.ndarray:
    """Upsample and color-convert decoded coefficients into an HxW or HxWx3 uint8 array."""
    frame = jf.frame
    planes = component_planes(jf)
    full = []
    for plane, c in zip(planes, frame.components):
        fh, fv = frame.hmax // c.h, frame.vmax // c.v
        if frame.hmax % c.h or frame.vmax % c.v:
            raise JPEGError("non-integral sampling ratios are not supported")
        up = upsample(plane, fh, fv, fancy)
        full.append(pad_edges(up, frame.height, frame.width))
    if len(full) == 1:
        return full[0].astype(np.uint8)
    if len(full) == 3:
        ids = [c.cid for c in frame.components]
        is_rgb = jf.adobe_transform == 0 or (jf.jfif is None and jf.adobe_transform is None and ids == [82, 71, 66])
        if is_rgb:
            return np.stack(full, axis=-1).astype(np.uint8)
        return ycbcr_to_rgb(*full)
    raise JPEGError(f"{len(full)}-component images are not supported")


def decode(data: bytes, fancy: bool = True, max_scans: int | None = None) -> np.ndarray:
    """Decode a JPEG file to an HxW (grayscale) or HxWx3 (RGB) uint8 array."""
    return to_pixels(parse(data, max_scans=max_scans), fancy)
