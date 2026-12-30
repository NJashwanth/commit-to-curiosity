import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tiny_splat.camera import Camera, look_at  # noqa: E402


def make_camera(eye=(3.0, 0.5, 1.0), w=40, h=36, fx=40.0, fy=42.0):
    R, t = look_at(eye, (0.0, 0.0, 0.0))
    return Camera(w, h, fx, fy, w / 2.0, h / 2.0, R, t)


@pytest.fixture
def camera():
    return make_camera()
