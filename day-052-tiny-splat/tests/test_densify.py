import numpy as np

from tiny_splat.adam import Adam
from tiny_splat.densify import DensifyStats, densify_and_prune, prune_only, reset_opacity
from tiny_splat.gaussians import Gaussians, inverse_sigmoid


def make(n=6):
    means = np.arange(n * 3, dtype=float).reshape(n, 3)
    log_scales = np.log(np.full((n, 3), 0.005))
    log_scales[3:] = np.log(0.5)        # the last half are "large"
    quats = np.tile([1.0, 0, 0, 0], (n, 1))
    logits = np.full(n, float(inverse_sigmoid(0.5)))
    sh = np.random.default_rng(0).normal(size=(n, 16, 3))
    return Gaussians(means, log_scales, quats, logits, sh)


def opt_for(g):
    return Adam(g.params(), {k: 0.1 for k in g.params()})


def test_stats_accumulate_in_ndc():
    st = DensifyStats.zeros(3)
    grad = np.array([[1.0, 0.0], [0.0, 2.0], [5.0, 5.0]])
    vis = np.array([True, True, False])
    st.add(grad, np.array([3, 4, 9]), vis, 100, 50)
    st.add(grad, np.array([1, 6, 9]), vis, 100, 50)
    assert np.allclose(st.average(), [50.0, 50.0, 0.0])
    assert st.max_radius.tolist() == [3, 6, 0]


def test_clone_small_split_large_and_bookkeeping():
    g = make()
    opt = opt_for(g)
    opt.step(g.params(), {k: np.ones_like(v) for k, v in g.params().items()})
    st = DensifyStats.zeros(6)
    st.grad_accum[:] = [1, 0, 0, 1, 1, 0]
    st.denom[:] = 1
    rng = np.random.default_rng(0)
    out, rep = densify_and_prune(g, opt, st, grad_threshold=0.5, extent=1.0, rng=rng)
    assert rep["cloned"] == 1 and rep["split"] == 2 and rep["pruned"] == 0
    assert len(out) == 6 + 1 + 4 - 2 == rep["total"]
    for k in ("m", "v"):
        for name, arr in getattr(opt, k).items():
            assert arr.shape[0] == len(out), name
    # originals of split Gaussians (3 and 4) are gone, their halves are smaller
    assert not any(np.allclose(m, g.means[3]) for m in out.means)
    small = out.scales[-4:]
    assert np.allclose(small, 0.5 / 1.6)
    assert np.allclose(out.sh[-4:-2], g.sh[3])
    # the clone is an exact copy of Gaussian 0
    assert np.allclose(out.means[4], g.means[0]) and np.allclose(out.means[0], g.means[0])
    # new rows start with fresh moments
    assert np.all(opt.m["means"][-5:] == 0)


def test_split_samples_lie_near_the_parent():
    g = make(2)
    g.log_scales[:] = np.log([0.3, 0.05, 0.05])
    g.quats[:] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # long axis turned to world y
    st = DensifyStats.zeros(2)
    st.grad_accum[:] = 1
    st.denom[:] = 1
    out, _ = densify_and_prune(g, opt_for(g), st, 0.5, 1.0, np.random.default_rng(1))
    offs = out.means - np.repeat(g.means, 2, axis=0)
    assert np.abs(offs[:, 1]).max() > np.abs(offs[:, 0]).max()


def test_prune_transparent_and_oversized():
    g = make()
    g.opacity_logits[1] = inverse_sigmoid(0.001)
    st = DensifyStats.zeros(6)
    st.max_radius[2] = 50
    opt = opt_for(g)
    out, rep = densify_and_prune(g, opt, st, 1.0, 1.0, np.random.default_rng(0),
                                 max_screen_radius=20, max_world_scale=0.4)
    # 1 is transparent, 2 is too big on screen, 3..5 are larger than 0.4 x extent
    assert len(out) == 1 and rep["pruned"] == 5
    assert opt.m["sh"].shape[0] == 1


def test_max_gaussians_cap():
    g = make()
    st = DensifyStats.zeros(6)
    st.grad_accum[:] = [3, 2, 1, 3, 2, 1]
    st.denom[:] = 1
    out, rep = densify_and_prune(g, opt_for(g), st, 0.5, 1.0, np.random.default_rng(0),
                                 max_gaussians=8)
    assert rep["cloned"] + rep["split"] == 2 and rep["cloned"] == 2 and len(out) == 8


def test_prune_only_and_reset_opacity():
    g = make()
    g.opacity_logits[0] = inverse_sigmoid(0.001)
    opt = opt_for(g)
    opt.step(g.params(), {k: np.ones_like(v) for k, v in g.params().items()})
    g = prune_only(g, opt)
    assert len(g) == 5 and opt.m["means"].shape[0] == 5
    g.opacity_logits[0] = inverse_sigmoid(0.001)
    reset_opacity(g, opt)
    assert np.all(g.opacities <= 0.01 + 1e-9) and np.isclose(g.opacities[0], 0.001)
    assert np.all(opt.m["opacity_logits"] == 0)
