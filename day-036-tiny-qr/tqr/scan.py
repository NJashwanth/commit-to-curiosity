"""Finding and reading a QR code in a picture.

The pipeline a phone camera app runs, in plain NumPy:

1. Binarize: a global Otsu threshold, or a local mean threshold for uneven light.
2. Find the three finder patterns. Along every row, look for five runs in
   the ratio 1:1:3:1:1 (dark, light, dark, light, dark). Each hit is checked
   again along its column and once more along its row through the refined
   centre; hits that agree are merged.
3. Pick the three finders that form the best right isosceles triangle and
   name them: the corner opposite the longest side is top-left, and the sign
   of a cross product tells top-right from bottom-left (so mirror images and
   any rotation work).
4. Estimate the size from the finder spacing, then search for the
   bottom-right alignment pattern near where an affine map puts it.
5. Fit a homography from four points (three finder centres and the alignment
   pattern) and sample every module centre. Modules whose brightness sits
   close to the threshold are marked uncertain, and become Reed-Solomon
   erasures if their codeword fails.
6. For version 7 and up, read the version blocks and resample if the size
   guess was off. Then hand the matrix to the matrix decoder.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from . import decode as dec, matrix as mx, tables


class NotFound(dec.DecodeError):
    """No readable QR code in the picture."""


# ---- binarization -------------------------------------------------------------------


def to_gray(image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        a = image.astype(np.float32)
        if a.ndim == 3:
            a = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
        return a
    return np.asarray(image.convert("L"), np.float32)


def otsu_threshold(gray: np.ndarray) -> float:
    hist = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    between[~np.isfinite(between)] = 0
    return float(np.argmax(between)) + 0.5


def box_mean(gray: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window via an integral image, edges clamped."""
    h, w = gray.shape
    ii = np.pad(gray.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(h) - radius, 0, h)
    y1 = np.clip(np.arange(h) + radius + 1, 0, h)
    x0 = np.clip(np.arange(w) - radius, 0, w)
    x1 = np.clip(np.arange(w) + radius + 1, 0, w)
    s = ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / area


def threshold_map(gray: np.ndarray, method: str) -> np.ndarray:
    """Per-pixel threshold: a pixel darker than this is a dark module."""
    if method == "otsu":
        return np.full(gray.shape, otsu_threshold(gray), np.float32)
    if method == "adaptive":
        radius = max(8, min(gray.shape) // 16)
        local = box_mean(gray, radius)
        spread = float(np.percentile(gray, 95) - np.percentile(gray, 5))
        # in flat areas the local mean equals the pixel; the offset keeps them light
        return (local - max(4.0, 0.06 * spread)).astype(np.float32)
    raise ValueError(f"unknown binarization {method!r}")


# ---- finder patterns ----------------------------------------------------------------


@dataclass
class Finder:
    x: float
    y: float
    module: float
    count: int = 1
    strong: int = 0  # hits that also passed both diagonal checks


def _runs(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starts, lengths and colours of the runs in a boolean line."""
    edges = np.flatnonzero(line[1:] != line[:-1]) + 1
    starts = np.concatenate(([0], edges))
    lengths = np.diff(np.concatenate((starts, [len(line)])))
    return starts, lengths, line[starts]


def _ratio_ok(lens, tol: float = 0.6) -> bool:
    total = float(sum(lens))
    if total < 7:
        return False
    m = total / 7
    v = m * tol
    return (abs(lens[0] - m) < v and abs(lens[1] - m) < v and abs(lens[2] - 3 * m) < 3 * v
            and abs(lens[3] - m) < v and abs(lens[4] - m) < v)


def _cross_check(line: np.ndarray, idx: int) -> tuple[float, float] | None:
    """Check 1:1:3:1:1 around idx along a line; return (centre, module size)."""
    if not 0 <= idx < len(line) or not line[idx]:
        return None
    starts, lengths, colours = _runs(line)
    k = int(np.searchsorted(starts, idx, side="right") - 1)
    if k < 2 or k + 2 >= len(lengths):
        return None
    lens = lengths[k - 2 : k + 3]
    if not colours[k - 2] or colours[k - 1] or not _ratio_ok(lens, 0.7):
        return None
    return starts[k] + lengths[k] / 2.0, float(lens.sum()) / 7


def _diagonal_ok(dark: np.ndarray, cx: float, cy: float, slope: int) -> bool:
    h, w = dark.shape
    x0, y0 = int(cx), int(cy)
    reach = min(x0, y0 if slope > 0 else h - 1 - y0, w - 1 - x0, h - 1 - y0 if slope > 0 else y0)
    t = np.arange(-reach, reach + 1)
    if slope > 0:
        t = t[(y0 + t >= 0) & (y0 + t < h) & (x0 + t >= 0) & (x0 + t < w)]
        line = dark[y0 + t, x0 + t]
    else:
        t = t[(y0 - t >= 0) & (y0 - t < h) & (x0 + t >= 0) & (x0 + t < w)]
        line = dark[y0 - t, x0 + t]
    return _cross_check(line, int(np.searchsorted(t, 0))) is not None


def find_finders(dark: np.ndarray, row_step: int = 1) -> list[Finder]:
    h, w = dark.shape
    hits: list[Finder] = []
    for y in range(0, h, row_step):
        starts, lengths, colours = _runs(dark[y])
        if len(lengths) < 5:
            continue
        L = lengths.astype(np.float64)
        win = np.lib.stride_tricks.sliding_window_view(L, 5)
        first_dark = colours[: len(win)]
        m = win.sum(1) / 7
        v = 0.6 * m
        ok = (first_dark & (np.abs(win[:, 0] - m) < v) & (np.abs(win[:, 1] - m) < v)
              & (np.abs(win[:, 2] - 3 * m) < 3 * v) & (np.abs(win[:, 3] - m) < v)
              & (np.abs(win[:, 4] - m) < v) & (win.sum(1) >= 7))
        for k in np.flatnonzero(ok):
            cx = starts[k + 2] + lengths[k + 2] / 2.0
            vert = _cross_check(dark[:, int(cx)], y)
            if vert is None:
                continue
            cy, mv = vert
            horiz = _cross_check(dark[int(cy)], int(cx))
            if horiz is None:
                continue
            cx, mh = horiz
            # concentric squares keep the 1:1:3:1:1 ratio along any line through
            # the centre, so both diagonals must show it too (data rarely does)
            strong = int(_diagonal_ok(dark, cx, cy, 1) and _diagonal_ok(dark, cx, cy, -1))
            hits.append(Finder(cx, cy, (mv + mh) / 2, 1, strong))
    return _cluster(hits)


def _cluster(hits: list[Finder]) -> list[Finder]:
    clusters: list[Finder] = []
    for f in hits:
        for c in clusters:
            if math.hypot(c.x - f.x, c.y - f.y) < 2.5 * max(c.module, f.module) and \
                    0.5 < c.module / f.module < 2:
                n = c.count
                c.x = (c.x * n + f.x) / (n + 1)
                c.y = (c.y * n + f.y) / (n + 1)
                c.module = (c.module * n + f.module) / (n + 1)
                c.count += 1
                c.strong += f.strong
                break
        else:
            clusters.append(Finder(f.x, f.y, f.module, 1, f.strong))
    clusters.sort(key=lambda c: -c.count)
    return clusters


def choose_triple(finders: list[Finder]) -> tuple[Finder, Finder, Finder] | None:
    """Best (top-left, top-right, bottom-left) by shape, or None."""
    strong = [f for f in finders if f.strong >= 1]
    pool = strong if len(strong) >= 3 else ([f for f in finders if f.count >= 2] or finders)
    pool = pool[:12]
    best, best_score = None, math.inf
    for trio in itertools.combinations(pool, 3):
        mods = [f.module for f in trio]
        if max(mods) / min(mods) > 2.0:
            continue
        # corner = vertex opposite the longest side
        sides = []
        for i in range(3):
            a, b = trio[(i + 1) % 3], trio[(i + 2) % 3]
            sides.append((math.hypot(a.x - b.x, a.y - b.y), i))
        sides.sort()
        (s1, _), (s2, _), (hyp, corner) = sides
        if s1 < 7 * min(mods):
            continue
        a, b = trio[(corner + 1) % 3], trio[(corner + 2) % 3]
        c = trio[corner]
        cosang = ((a.x - c.x) * (b.x - c.x) + (a.y - c.y) * (b.y - c.y)) / (s1 * s2)
        if abs(cosang) > 0.6:  # corner angle outside about 53..127 degrees
            continue
        score = abs(s1 - s2) / s2 + abs(cosang) + abs(hyp / math.hypot(s1, s2) - 1) \
            + (max(mods) / min(mods) - 1) - 0.01 * sum(f.count for f in trio)
        if score < best_score:
            best_score = score
            cross = (a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x)
            best = (c, a, b) if cross > 0 else (c, b, a)
    return best


# ---- geometry -----------------------------------------------------------------------


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with dst ~ H @ src for four point pairs (direct linear transform)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64))
    return np.append(h, 1).reshape(3, 3)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _module_along(dark: np.ndarray, f: Finder, g: Finder) -> float | None:
    """Module size of finder f measured on the line towards finder g.

    Run lengths along rows are stretched by 1/cos(angle) when the symbol is
    rotated; along the line between two finders they are true.
    """
    h, w = dark.shape
    d = np.array([g.x - f.x, g.y - f.y])
    d /= np.hypot(*d)
    reach = 6 * f.module
    t = np.arange(-reach, reach, 0.25)
    pts = np.array([f.x, f.y]) + t[:, None] * d
    xi = np.clip(pts[:, 0].astype(int), 0, w - 1)
    yi = np.clip(pts[:, 1].astype(int), 0, h - 1)
    line = dark[yi, xi]
    res = _cross_check(line, len(t) // 2)
    return None if res is None else res[1] * 0.25


def estimate_dimension(tl: Finder, tr: Finder, bl: Finder, dark: np.ndarray | None = None) -> int:
    def module(f: Finder, g: Finder) -> float:
        if dark is not None:
            a, b = _module_along(dark, f, g), _module_along(dark, g, f)
            if a and b:
                return (a + b) / 2
        return (f.module + g.module) / 2

    top = math.hypot(tr.x - tl.x, tr.y - tl.y) / module(tl, tr)
    left = math.hypot(bl.x - tl.x, bl.y - tl.y) / module(tl, bl)
    dim = int(round((top + left) / 2)) + 7
    return dim + {0: 1, 1: 0, 2: -1, 3: 2}[dim % 4]


_ALIGN = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 1, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]], bool)


def _sample(gray: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples at (x, y) points, clamped to the image."""
    h, w = gray.shape
    x = np.clip(pts[:, 0] - 0.5, 0, w - 1.001)
    y = np.clip(pts[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    g = gray
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
            + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)


def find_alignment(dark: np.ndarray, tl: Finder, tr: Finder, bl: Finder, dim: int):
    """Image position of the bottom-right alignment pattern, or None.

    The affine guess drifts under perspective, so the search widens (4, 8,
    then 14 modules) and tries the pattern at a few scales, using the finder
    sizes to guess how big modules are down in that corner.
    """
    u = np.array([tr.x - tl.x, tr.y - tl.y]) / (dim - 7)  # one module along a row
    v = np.array([bl.x - tl.x, bl.y - tl.y]) / (dim - 7)  # one module down a column
    # modules near the bottom-right are sized like bl's horizontally and tr's vertically
    u_far = u * (bl.module / tl.module)
    v_far = v * (tr.module / tl.module)
    est = np.array([tl.x, tl.y]) + (dim - 10) * (u + v)
    est_far = np.array([tr.x + bl.x - tl.x, tr.y + bl.y - tl.y]) - 3 * (u_far + v_far)
    module = float(np.hypot(*u) + np.hypot(*v)) / 2
    grid = np.array([(j - 2, i - 2) for i in range(5) for j in range(5)], np.float64)
    pattern = _ALIGN.ravel()
    h, w = dark.shape
    for reach in (4, 8, 14):
        radius = max(4.0, reach * module)
        steps = np.arange(-radius, radius + 0.01, max(0.5, module / 3))
        offs = np.array([(dx, dy) for dy in steps for dx in steps])
        best_score, best = -1, None
        for centre0 in (est, est_far):
            for su, sv in ((u, v), (u_far, v_far), (0.85 * u_far, 0.85 * v_far), (1.15 * u_far, 1.15 * v_far)):
                centres = centre0 + offs
                pts = centres[:, None, :] + grid[None, :, 0:1] * su + grid[None, :, 1:2] * sv
                xi = np.clip(pts[..., 0].astype(int), 0, w - 1)
                yi = np.clip(pts[..., 1].astype(int), 0, h - 1)
                score = (dark[yi, xi] == pattern).sum(1)
                top = int(score.max())
                if top > best_score:
                    best_score = top
                    good = centres[score == top]
                    # among equal scores take the cluster nearest the estimate
                    near = good[np.argsort(np.hypot(*(good - centre0).T))[: max(1, len(good) // 2 + 1)]]
                    best = near.mean(0)
        if best_score >= 24:
            return best
    return None


@dataclass
class Grid:
    dim: int
    H: np.ndarray  # module coordinates -> image coordinates
    tl: Finder
    tr: Finder
    bl: Finder
    alignment: np.ndarray | None


def fit_grid(dark: np.ndarray, tl: Finder, tr: Finder, bl: Finder, dim: int) -> Grid:
    src = [(3.5, 3.5), (dim - 3.5, 3.5), (3.5, dim - 3.5)]
    dst = [(tl.x, tl.y), (tr.x, tr.y), (bl.x, bl.y)]
    align = find_alignment(dark, tl, tr, bl, dim) if dim > 21 else None
    if align is not None:
        src.append((dim - 6.5, dim - 6.5))
        dst.append(tuple(align))
    else:  # parallelogram completion (affine)
        src.append((dim - 3.5, dim - 3.5))
        dst.append((tr.x + bl.x - tl.x, tr.y + bl.y - tl.y))
    return Grid(dim, homography(np.array(src), np.array(dst)), tl, tr, bl, align)


def sample_grid(gray: np.ndarray, thresh: np.ndarray, grid: Grid, invert: bool = False):
    """Module matrix and an uncertainty mask from the module centres."""
    n = grid.dim
    jj, ii = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    pts = apply_h(grid.H, np.c_[jj.ravel(), ii.ravel()])
    g = _sample(gray, pts)
    t = _sample(thresh, pts)
    dark = g < t
    if invert:
        dark = ~dark
    spread = float(np.percentile(g, 90) - np.percentile(g, 10)) or 1.0
    uncertain = np.abs(g - t) < 0.12 * spread
    return dark.reshape(n, n).astype(np.uint8), uncertain.reshape(n, n)


# ---- the whole pipeline -------------------------------------------------------------


@dataclass
class ScanResult:
    decoded: dec.Decoded
    corners: np.ndarray  # image positions of the symbol's four outer corners (TL, TR, BR, BL)
    finders: tuple[Finder, Finder, Finder]
    alignment: np.ndarray | None
    method: str
    attempts: int = 1
    grid: Grid | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        return self.decoded.text


def scan(image, methods: tuple[str, ...] = ("otsu", "adaptive"), try_inverted: bool = True) -> ScanResult:
    """Find and decode one QR code in a PIL image or array."""
    gray = to_gray(image)
    attempts = 0
    last_err: Exception = NotFound("no finder patterns found")
    for method in methods:
        thresh = threshold_map(gray, method)
        for invert in (False, True) if try_inverted else (False,):
            dark = gray < thresh
            if invert:
                dark = ~dark
            finders = find_finders(dark)
            trio = choose_triple(finders)
            if trio is None:
                if len(finders) < 3:
                    last_err = NotFound(f"found {len(finders)} finder pattern(s), need 3")
                continue
            tl, tr, bl = trio
            first = estimate_dimension(tl, tr, bl, dark)
            tried = set()
            for dim in (first, first - 4, first + 4):
                if not 21 <= dim <= 177 or dim in tried:
                    continue
                tried.add(dim)
                attempts += 1
                grid = fit_grid(dark, tl, tr, bl, dim)
                m, unc = sample_grid(gray, thresh, grid, invert)
                if dim >= 45:  # the version blocks can correct a wrong size guess
                    v = dec.read_version(m)
                    true_dim = tables.size(v)
                    if true_dim != dim and true_dim not in tried:
                        tried.add(true_dim)
                        grid = fit_grid(dark, tl, tr, bl, true_dim)
                        m, unc = sample_grid(gray, thresh, grid, invert)
                try:
                    d = dec.decode_matrix(m, unc)
                except dec.DecodeError as e:
                    last_err = e
                    continue
                n = grid.dim
                corners = apply_h(grid.H, np.array([(0, 0), (n, 0), (n, n), (0, n)], np.float64))
                label = method + (" inverted" if invert else "")
                return ScanResult(d, corners, (tl, tr, bl), grid.alignment, label, attempts, grid)
    raise last_err if isinstance(last_err, dec.DecodeError) else NotFound(str(last_err))


def debug_overlay(image, result: ScanResult) -> Image.Image:
    """The picture with the found outline, finders, alignment pattern and sample points."""
    img = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)).convert("RGB")
    d = ImageDraw.Draw(img)
    c = [tuple(p) for p in result.corners]
    d.line(c + [c[0]], fill=(0, 200, 0), width=3)
    for f, colour in zip(result.finders, ((255, 0, 0), (0, 128, 255), (255, 160, 0))):
        r = 3.5 * f.module
        d.ellipse((f.x - r, f.y - r, f.x + r, f.y + r), outline=colour, width=3)
    if result.alignment is not None:
        x, y = result.alignment
        d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(200, 0, 200), width=3)
    if result.grid is not None:
        n = result.grid.dim
        jj, ii = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
        for x, y in apply_h(result.grid.H, np.c_[jj.ravel(), ii.ravel()]):
            d.point((x, y), fill=(255, 0, 0))
    return img
