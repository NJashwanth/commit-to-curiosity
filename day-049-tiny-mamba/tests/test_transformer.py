import numpy as np
import pytest

from tinymamba.autograd import Tensor, cross_entropy, gradcheck
from tinymamba.transformer import (Attention, TransformerBlock, TransformerConfig, TransformerLM,
                                   apply_rope, config_for_budget, count_params, rope_tables)


def test_config_validation():
    with pytest.raises(ValueError):
        TransformerConfig(10, d_model=10, n_heads=4)
    with pytest.raises(ValueError):
        TransformerConfig(10, d_model=12, n_heads=4)  # head dim 3 is odd
    cfg = TransformerConfig(10, d_model=16, n_heads=4)
    assert cfg.head_dim == 4 and cfg.to_dict()["kind"] == "transformer"


def test_rope_preserves_norm_and_encodes_relative_position():
    rng = np.random.default_rng(0)
    q = rng.normal(size=8)
    k = rng.normal(size=8)
    cos, sin = rope_tables(20, 8, 10000.0)
    qr = apply_rope(Tensor(np.tile(q, (20, 1))), cos, sin).data
    kr = apply_rope(Tensor(np.tile(k, (20, 1))), cos, sin).data
    np.testing.assert_allclose(np.linalg.norm(qr, axis=1), np.linalg.norm(q))
    # <q at i, k at j> depends only on i - j
    assert abs(qr[5] @ kr[2] - qr[15] @ kr[12]) < 1e-12
    w = rng.normal(size=(20, 8))
    x = Tensor(rng.normal(size=(20, 8)))
    gradcheck(lambda: (apply_rope(x, cos, sin) * w).sum(), [x])


def test_block_gradcheck_every_parameter():
    cfg = TransformerConfig(vocab_size=9, d_model=8, n_layers=1, n_heads=2, mlp_ratio=2)
    rng = np.random.default_rng(1)
    block = TransformerBlock(cfg, rng)
    x = Tensor(rng.normal(size=(2, 5, 8)))
    w = rng.normal(size=(2, 5, 8))
    gradcheck(lambda: (block(x) * w).sum(), [x] + block.parameters(), atol=1e-7)


def test_lm_loss_gradcheck():
    cfg = TransformerConfig(vocab_size=7, d_model=4, n_layers=1, n_heads=1, mlp_ratio=2)
    model = TransformerLM(cfg, seed=2)
    rng = np.random.default_rng(2)
    idx = rng.integers(0, 7, size=(2, 5))
    tgt = rng.integers(0, 7, size=(2, 5))
    gradcheck(lambda: cross_entropy(model(idx), tgt), model.parameters(), atol=1e-8)


def test_attention_is_causal():
    cfg = TransformerConfig(vocab_size=15, d_model=16, n_layers=2, n_heads=4)
    model = TransformerLM(cfg, seed=3)
    idx = np.random.default_rng(3).integers(0, 15, size=(2, 20))
    a = model(idx).data
    idx2 = idx.copy()
    idx2[:, 11:] = (idx2[:, 11:] + 3) % 15
    b = model(idx2).data
    np.testing.assert_allclose(a[:, :11], b[:, :11], atol=1e-12)
    assert not np.allclose(a[:, 11:], b[:, 11:])


def test_kv_cache_generation_matches_full_forward():
    cfg = TransformerConfig(vocab_size=15, d_model=16, n_layers=2, n_heads=4)
    model = TransformerLM(cfg, seed=4)
    idx = np.random.default_rng(4).integers(0, 15, size=(2, 13))
    full = model(idx).data
    state = model.init_state(2)
    assert TransformerLM.state_bytes(state) == 0
    outs = []
    for t in range(13):
        logits, state = model.step(idx[:, t], state)
        outs.append(logits)
    np.testing.assert_allclose(np.stack(outs, 1), full, atol=1e-10)
    # the cache holds K and V for every token seen
    assert TransformerLM.state_bytes(state) == 2 * 2 * 2 * 13 * 16 * 8


def test_param_count_and_budget_match():
    cfg = TransformerConfig(vocab_size=65, d_model=32, n_layers=2, n_heads=4)
    assert count_params(cfg) == TransformerLM(cfg).num_parameters()
    target = 150_000
    best = config_for_budget(65, target, n_layers=3, heads=(4,))
    n = count_params(best)
    for ratio in (2, 3, 4):
        for d in range(8, 400, 8):
            other = count_params(TransformerConfig(65, d, 3, 4, ratio))
            assert abs(n - target) <= abs(other - target)
    assert abs(n - target) / target < 0.05


def test_attention_step_cache_shapes():
    cfg = TransformerConfig(vocab_size=5, d_model=8, n_layers=1, n_heads=2)
    att = Attention(cfg, np.random.default_rng(0))
    cache = {"k": None, "v": None, "len": 0}
    for _ in range(3):
        att.step(np.ones((1, 8)), cache)
    assert cache["k"].shape == (1, 2, 3, 4) and cache["len"] == 3
