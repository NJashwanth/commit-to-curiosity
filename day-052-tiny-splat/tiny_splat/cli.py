"""Command line: fetch, train, render, orbit and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__

LEGO_HELP = ("NeRF Synthetic is distributed by the NeRF authors as nerf_synthetic.zip on Google "
             "Drive. Download it and pass --src path/to/nerf_synthetic.zip (or the lego folder), "
             "or use --scene toybox for the built-in procedural scene.")


def _scene_dir(args) -> Path:
    return Path(args.data) if args.data else Path("data") / args.scene


def cmd_fetch(args) -> int:
    out = _scene_dir(args)
    if args.scene == "toybox":
        from .scene import generate
        counts = (args.train, args.val, args.test)
        generate(out, args.res, counts, seed=args.seed)
        print(f"wrote procedural scene toybox at {args.res}x{args.res} to {out}")
        return 0
    if not args.src:
        print(f"error: no source for scene '{args.scene}'. {LEGO_HELP}", file=sys.stderr)
        return 2
    from .data import prepare_scene
    src = Path(args.src)
    if src.is_dir() and (src / args.scene / "transforms_train.json").exists():
        src = src / args.scene
    prepare_scene(src, out, args.res)
    print(f"wrote {args.scene} at {args.res}x{args.res} to {out}")
    return 0


def cmd_train(args) -> int:
    from .train import TrainConfig, train
    cfg = TrainConfig(iters=args.iters, n_init=args.n_init, seed=args.seed,
                      grad_threshold=args.grad_threshold, max_gaussians=args.max_gaussians,
                      log_every=args.log_every)
    if args.iters < 3000:  # keep the schedule proportional for short runs
        scale = args.iters / 3000
        cfg.sh_every = max(1, int(1000 * scale))
        cfg.densify_from = max(1, int(500 * scale))
        cfg.densify_until = max(2, int(2000 * scale))
        cfg.densify_every = max(1, int(100 * scale))
        cfg.opacity_reset_every = max(1, int(1000 * scale))
    g, _ = train(_scene_dir(args), args.out, cfg)
    print(f"saved {len(g)} Gaussians to {args.out}")
    return 0


def _view(run_info: dict, spec: str):
    from .data import load_split
    split, _, idx = spec.partition(":")
    views = load_split(run_info["scene"], split)
    return views[int(idx or 0)]


def cmd_render(args) -> int:
    from .data import save_png
    from .raster import render
    from .train import load_run
    g, info = load_run(args.run)
    v = _view(info, args.view)
    img = render(g, v.camera, sh_degree=info["sh_degree"]).image
    if args.side_by_side:
        img = np.concatenate([v.image, img], axis=1)
    save_png(args.out, img)
    print(f"wrote {args.out}")
    return 0


def cmd_orbit(args) -> int:
    from .camera import orbit_cameras
    from .data import load_split
    from .raster import render
    from .train import load_run
    g, info = load_run(args.run)
    ref = load_split(info["scene"], "test")[0].camera
    radius = float(np.linalg.norm(ref.center))
    cams = orbit_cameras(args.frames, radius, args.elevation, ref.width, ref.height,
                         2 * np.arctan(ref.tan_fovx))
    frames = []
    for cam in cams:
        img = np.clip(render(g, cam, sh_degree=info["sh_degree"]).image, 0, 1)
        im = Image.fromarray((img * 255).round().astype(np.uint8))
        frames.append(im.resize((im.width * args.scale, im.height * args.scale), Image.NEAREST))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=args.ms, loop=0)
    print(f"wrote {args.out} ({len(frames)} frames)")
    return 0


def cmd_eval(args) -> int:
    from .data import load_split
    from .train import evaluate, load_run
    g, info = load_run(args.run)
    views = load_split(info["scene"], args.split)
    if args.limit:
        views = views[:args.limit]
    res = evaluate(g, views, info["sh_degree"])
    res["gaussians"] = len(g)
    out = Path(args.run) / f"eval_{args.split}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"{args.split}: PSNR {res['psnr']:.2f} dB  SSIM {res['ssim']:.4f}  "
          f"over {res['views']} views, {len(g)} Gaussians")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tiny_splat", description="3D Gaussian Splatting in NumPy")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")

    f = sub.add_parser("fetch", help="prepare a scene at a given resolution")
    f.add_argument("--scene", default="toybox")
    f.add_argument("--res", type=int, default=100)
    f.add_argument("--src", help="nerf_synthetic.zip or a scene folder")
    f.add_argument("--data", help="output folder (default data/<scene>)")
    f.add_argument("--train", type=int, default=100)
    f.add_argument("--val", type=int, default=25)
    f.add_argument("--test", type=int, default=200)
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(func=cmd_fetch)

    t = sub.add_parser("train", help="optimize Gaussians on the train split")
    t.add_argument("--scene", default="toybox")
    t.add_argument("--data", help="scene folder (default data/<scene>)")
    t.add_argument("--iters", type=int, default=3000)
    t.add_argument("--n-init", type=int, default=5000)
    t.add_argument("--grad-threshold", type=float, default=0.0002)
    t.add_argument("--max-gaussians", type=int, default=40000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("render", help="render one dataset view")
    r.add_argument("run")
    r.add_argument("--view", default="test:0", help="split:index, e.g. test:0")
    r.add_argument("--side-by-side", action="store_true", help="ground truth left, render right")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_render)

    o = sub.add_parser("orbit", help="render a turntable GIF")
    o.add_argument("run")
    o.add_argument("--frames", type=int, default=60)
    o.add_argument("--elevation", type=float, default=30.0)
    o.add_argument("--scale", type=int, default=2)
    o.add_argument("--ms", type=int, default=60)
    o.add_argument("--out", required=True)
    o.set_defaults(func=cmd_orbit)

    e = sub.add_parser("eval", help="PSNR and SSIM on a split")
    e.add_argument("run")
    e.add_argument("--split", default="test")
    e.add_argument("--limit", type=int, default=0)
    e.set_defaults(func=cmd_eval)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        parser.print_help()
        return 1
    return args.func(args)
