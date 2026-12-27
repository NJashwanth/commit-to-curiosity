import numpy as np
import pytest

from tinymamba.autograd import Tensor, cross_entropy, gradcheck
from tinymamba.mamba_block import MambaBlock, MambaConfig, MambaLM


def small_cfg(**kw):
    base = dict(vocab_size=11, d_model=4, n_layers=2, d_state=2, expand=2, d_conv=3)
    base.update(kw)
    return MambaConfig(**base)


def test_config_defaults():
    cfg = MambaConfig(vocab_size=65, d_model=96)
    assert cfg.dt_rank == 6 and cfg.d_inner == 192
    assert cfg.to_dict()["kind"] == "mamba"


@pytest.mark.parametrize("disc", ["zoh", "euler"])
def test_block_gradcheck_every_parameter(disc):
    cfg = small_cfg(discretization=disc)
    rng = np.random.default_rng(3)
    block = MambaBlock(cfg, rng)
    x = Tensor(rng.normal(size=(2, 5, cfg.d_model)))
    w = rng.normal(size=(2, 5, cfg.d_model))
    params = block.parameters()
    assert len(params) == 10
    gradcheck(lambda: (block(x) * w).sum(), [x] + params, rtol=1e-5, atol=1e-7)


def test_lm_loss_gradcheck():
    cfg = small_cfg(n_layers=1)
    model = MambaLM(cfg, seed=4)
    rng = np.random.default_rng(4)
    idx = rng.integers(0, cfg.vocab_size, size=(2, 6))
    tgt = rng.integers(0, cfg.vocab_size, size=(2, 6))
    gradcheck(lambda: cross_entropy(model(idx), tgt), model.parameters(), atol=1e-8)


def test_parallel_and_recurrent_modes_agree():
    cfg = MambaConfig(vocab_size=30, d_model=16, n_layers=2, d_state=8)
    model = MambaLM(cfg, seed=5)
    idx = np.random.default_rng(5).integers(0, 30, size=(3, 200))
    lp = model(idx, mode="parallel").data
    lr = model(idx, mode="recurrent").data
    assert np.abs(lp - lr).max() < 1e-6


def test_step_by_step_generation_matches_full_forward():
    cfg = MambaConfig(vocab_size=20, d_model=12, n_layers=2, d_state=4, d_conv=4)
    model = MambaLM(cfg, seed=6)
    idx = np.random.default_rng(6).integers(0, 20, size=(2, 17))
    full = model(idx).data
    state = model.init_state(2)
    before = MambaLM.state_bytes(state)
    steps = []
    for t in range(17):
        logits, state = model.step(idx[:, t], state)
        steps.append(logits)
    np.testing.assert_allclose(np.stack(steps, 1), full, atol=1e-10)
    assert MambaLM.state_bytes(state) == before  # constant-size state


def test_model_is_causal():
    cfg = MambaConfig(vocab_size=20, d_model=8, n_layers=2, d_state=4)
    model = MambaLM(cfg, seed=7)
    idx = np.random.default_rng(7).integers(0, 20, size=(1, 30))
    a = model(idx).data
    idx2 = idx.copy()
    idx2[0, 18:] = (idx2[0, 18:] + 1) % 20
    b = model(idx2).data
    np.testing.assert_array_equal(a[:, :18], b[:, :18])
    assert not np.allclose(a[:, 18:], b[:, 18:])


def test_initialisation():
    cfg = MambaConfig(vocab_size=10, d_model=32, n_layers=1, d_state=16)
    mixer = MambaLM(cfg, seed=0).layers[0].mixer
    dt = np.logaddexp(0, mixer.dt_proj.bias.data)
    assert dt.min() >= cfg.dt_min * 0.999 and dt.max() <= cfg.dt_max * 1.001
    np.testing.assert_allclose(-np.exp(mixer.A_log.data[0]), -np.arange(1, 17))


def test_float32_model_runs_in_float32():
    cfg = MambaConfig(vocab_size=10, d_model=8, n_layers=1, d_state=4)
    model = MambaLM(cfg, seed=0, dtype=np.float32)
    out = model(np.zeros((1, 5), dtype=int))
    assert out.dtype == np.float32
