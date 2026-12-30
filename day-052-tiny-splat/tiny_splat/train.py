"""The 3DGS optimization loop: render a random training view, compute
(1 - 0.2) L1 + 0.2 D-SSIM, backpropagate by hand, take an Adam step, and
every so often densify, prune and reset opacities."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .adam import Adam, exp_lr
from .backward import render_backward
from .data import View, load_split
from .densify import DensifyStats, densify_and_prune, prune_only, reset_opacity
from .gaussians import Gaussians, random_init
from .losses import loss_and_grad, psnr, ssim
from .raster import render


@dataclass
class TrainConfig:
    iters: int = 3000
    n_init: int = 5000
    bbox: float = 1.3
    sh_every: int = 1000
    max_sh_degree: int = 3
    densify_from: int = 500
    densify_until: int = 2000
    densify_every: int = 100
    opacity_reset_every: int = 1000
    grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    max_gaussians: int = 40000
    lambda_dssim: float = 0.2
    lr_means: float = 0.00016
    lr_means_final: float = 0.0000016
    lr_sh: float = 0.0025
    lr_opacity: float = 0.05
    lr_scales: float = 0.005
    lr_quats: float = 0.001
    seed: int = 0
    log_every: int = 100
    extra: dict = field(default_factory=dict)


def scene_extent(views: list[View]) -> float:
    """3DGS's cameras_extent: 1.1 x the largest camera distance from their mean."""
    centers = np.stack([v.camera.center for v in views])
    return float(1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())


def train(scene_dir, out_dir, cfg: TrainConfig, log=print) -> tuple[Gaussians, list]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    views = load_split(scene_dir, "train")
    extent = scene_extent(views)
    rng = np.random.default_rng(cfg.seed)
    g = random_init(cfg.n_init, [-cfg.bbox] * 3, [cfg.bbox] * 3, rng)
    sh_lr = np.full((1, 16, 1), cfg.lr_sh / 20.0)
    sh_lr[0, 0, 0] = cfg.lr_sh
    lrs = {"means": cfg.lr_means * extent, "log_scales": cfg.lr_scales, "quats": cfg.lr_quats,
           "opacity_logits": cfg.lr_opacity, "sh": sh_lr}
    opt = Adam(g.params(), lrs)
    stats = DensifyStats.zeros(len(g))
    history = []
    t0 = time.perf_counter()
    order = []
    for it in range(1, cfg.iters + 1):
        opt.lrs["means"] = exp_lr(it, cfg.lr_means * extent, cfg.lr_means_final * extent, cfg.iters)
        degree = min(cfg.max_sh_degree, (it - 1) // cfg.sh_every)
        if not order:
            order = list(rng.permutation(len(views)))
        view = views[order.pop()]
        r = render(g, view.camera, sh_degree=degree, keep=True, dtype=np.float32)
        loss, dimg = loss_and_grad(r.image, view.image, cfg.lambda_dssim)
        grads = render_backward(dimg, g, view.camera, r)
        if it < cfg.densify_until:
            stats.add(grads["mean2d"], r.proj.radius, r.proj.radius > 0,
                      view.camera.width, view.camera.height)
        g.set_params(opt.step(g.params(), grads))

        if it < cfg.densify_until:
            if it > cfg.densify_from and it % cfg.densify_every == 0:
                size = 20 if it > cfg.opacity_reset_every else None
                g, rep = densify_and_prune(g, opt, stats, cfg.grad_threshold, extent, rng,
                                           cfg.percent_dense, max_screen_radius=size,
                                           max_gaussians=cfg.max_gaussians)
                stats = DensifyStats.zeros(len(g))
                log(f"  densify @ {it}: +{rep['cloned']} cloned, {rep['split']} split, "
                    f"-{rep['pruned']} pruned -> {rep['total']}")
            if it % cfg.opacity_reset_every == 0 or it == cfg.densify_from:
                reset_opacity(g, opt)
        elif it % cfg.densify_every == 0:
            g = prune_only(g, opt)

        if it % cfg.log_every == 0 or it == 1 or it == cfg.iters:
            el = time.perf_counter() - t0
            p = psnr(r.image, view.image)
            history.append({"iter": it, "loss": loss, "psnr": p, "gaussians": len(g),
                            "sh_degree": degree, "seconds": el})
            log(f"iter {it:5d}  loss {loss:.4f}  psnr {p:5.2f}  gaussians {len(g):6d}  "
                f"sh {degree}  {el:7.1f}s")
    g.save(out_dir / "gaussians.npz")
    info = {"scene": str(Path(scene_dir).resolve()), "config": asdict(cfg), "extent": extent,
            "seconds": time.perf_counter() - t0, "sh_degree": min(cfg.max_sh_degree, (cfg.iters - 1) // cfg.sh_every)}
    (out_dir / "run.json").write_text(json.dumps(info, indent=1))
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return g, history


def load_run(run_dir) -> tuple[Gaussians, dict]:
    run_dir = Path(run_dir)
    return Gaussians.load(run_dir / "gaussians.npz"), json.loads((run_dir / "run.json").read_text())


def evaluate(g: Gaussians, views: list[View], sh_degree: int = 3) -> dict:
    ps, ss = [], []
    for v in views:
        img = np.clip(render(g, v.camera, sh_degree=sh_degree).image, 0, 1)
        ps.append(psnr(img, v.image))
        ss.append(ssim(img, v.image))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "views": len(views),
            "psnr_per_view": ps}
