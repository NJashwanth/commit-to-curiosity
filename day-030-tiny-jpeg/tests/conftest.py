import io

import numpy as np
import pytest
from PIL import Image


def pillow_encode(arr, **kwargs) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", **kwargs)
    return buf.getvalue()


def pillow_decode(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data))
    return np.asarray(im.convert("L" if im.mode == "L" else "RGB"))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def textured(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Gradients plus noise: every block has some AC energy."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.stack([(xx * 4) % 256, (yy * 5) % 256, ((xx + yy) * 3) % 256], -1).astype(np.float64)
    return np.clip(a * 0.6 + rng.random(a.shape) * 100, 0, 255).astype(np.uint8)
