"""NeRF Synthetic (Blender) scene loader.

A scene directory holds transforms_{train,val,test}.json with camera_angle_x
and, per frame, a file_path (no extension) and a 4x4 camera-to-world
transform_matrix in Blender's OpenGL axes, next to RGBA PNGs. Images are
composited over a white background, as in the 3DGS paper's synthetic setup.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import Camera

SPLITS = ("train", "val", "test")


@dataclass
class View:
    camera: Camera
    image: np.ndarray  # (H, W, 3) in [0, 1], composited on white
    name: str


def composite_white(rgba: np.ndarray) -> np.ndarray:
    rgb, a = rgba[..., :3], rgba[..., 3:4]
    return rgb * a + (1.0 - a)


def load_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGBA"), dtype=np.float64) / 255.0
    return arr


def load_split(scene_dir, split: str = "train") -> list[View]:
    scene_dir = Path(scene_dir)
    meta = json.loads((scene_dir / f"transforms_{split}.json").read_text())
    angle = float(meta["camera_angle_x"])
    views = []
    for frame in meta["frames"]:
        fp = frame["file_path"]
        path = scene_dir / (fp if fp.endswith(".png") else fp + ".png")
        rgba = load_png(path)
        h, w = rgba.shape[:2]
        cam = Camera.from_blender(np.array(frame["transform_matrix"]), w, h, angle)
        views.append(View(cam, composite_white(rgba), Path(fp).name))
    return views


def area_downsample(rgba: np.ndarray, res: int) -> np.ndarray:
    """Box-filter an RGBA image to res x res with premultiplied alpha."""
    h, w = rgba.shape[:2]
    if h == res and w == res:
        return rgba
    if h % res or w % res:
        im = Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA")
        return np.asarray(im.resize((res, res), Image.BOX), dtype=np.float64) / 255.0
    fy, fx = h // res, w // res
    pre = rgba.copy()
    pre[..., :3] *= pre[..., 3:4]
    pre = pre.reshape(res, fy, res, fx, 4).mean(axis=(1, 3))
    a = pre[..., 3:4]
    pre[..., :3] = np.where(a > 0, pre[..., :3] / np.maximum(a, 1e-12), 0.0)
    return pre


def save_png(path, rgba_or_rgb: np.ndarray) -> None:
    arr = (np.clip(rgba_or_rgb, 0, 1) * 255).round().astype(np.uint8)
    mode = "RGBA" if arr.shape[-1] == 4 else "RGB"
    Image.fromarray(arr, mode).save(path)


def prepare_scene(src, out_dir, res: int) -> Path:
    """Copy a NeRF Synthetic scene (a folder or a .zip holding one) at res x res."""
    src = Path(src)
    out_dir = Path(out_dir)
    tmp = None
    if src.suffix == ".zip":
        tmp = out_dir.parent / (out_dir.name + "_unzip")
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        found = [p.parent for p in tmp.rglob("transforms_train.json")]
        if not found:
            raise FileNotFoundError("no transforms_train.json inside the zip")
        src = found[0]
    if not (src / "transforms_train.json").exists():
        raise FileNotFoundError(f"{src} is not a NeRF Synthetic scene folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        mf = src / f"transforms_{split}.json"
        if not mf.exists():
            continue
        meta = json.loads(mf.read_text())
        frames = []
        (out_dir / split).mkdir(exist_ok=True)
        for i, frame in enumerate(meta["frames"]):
            fp = frame["file_path"]
            img = load_png(src / (fp if fp.endswith(".png") else fp + ".png"))
            name = f"{split}/r_{i}"
            save_png(out_dir / (name + ".png"), area_downsample(img, res))
            frames.append({"file_path": name, "transform_matrix": frame["transform_matrix"]})
        (out_dir / f"transforms_{split}.json").write_text(
            json.dumps({"camera_angle_x": meta["camera_angle_x"], "frames": frames}, indent=1))
    if tmp is not None:
        shutil.rmtree(tmp)
    return out_dir
