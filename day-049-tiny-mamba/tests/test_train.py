import math

import numpy as np
import pytest

from tinymamba.autograd import Tensor, cross_entropy
from tinymamba.data import CharTokenizer, get_batch, load_text, split_data
from tinymamba.train import (AdamW, TrainConfig, build_model, clip_grad_norm, cosine_lr,
                             evaluate, load_checkpoint, save_checkpoint, train)

TEXT = load_text()[:20000]


def test_tokenizer_round_trip_and_errors():
    tok = CharTokenizer.from_text("hello world")
    assert tok.vocab_size == 8 and tok.chars == " dehlorw"
    ids = tok.encode("low")
    assert tok.decode(ids) == "low"
    with pytest.raises(ValueError):
        tok.encode("z")


def test_default_text_is_tinyshakespeare():
    text = load_text()
    assert text.startswith("First Citizen:") and len(text) == 1115394
    assert CharTokenizer.from_text(text).vocab_size == 65


def test_batches_are_shifted_windows():
    ids = np.arange(100)
    x, y = get_batch(ids, 4, 10, np.random.default_rng(0))
    assert x.shape == (4, 10)
    np.testing.assert_array_equal(y, x + 1)
    tr, va = split_data(ids, 0.2)
    assert len(tr) == 80 and va[0] == 80


def test_cosine_schedule():
    lrs = [cosine_lr(s, 1.0, 10, 110, 0.1) for s in range(120)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[60] == pytest.approx(0.55)
    assert lrs[109] == pytest.approx(0.1, abs=1e-3) and lrs[115] == 0.1
    assert all(a >= b for a, b in zip(lrs[9:110], lrs[10:110]))


def test_clip_grad_norm():
    a = Tensor(np.zeros(2), requires_grad=True)
    b = Tensor(np.zeros(1), requires_grad=True)
    c = Tensor(np.zeros(1), requires_grad=True)
    a.grad = np.array([3.0, 0.0])
    b.grad = np.array([4.0])
    assert clip_grad_norm([a, b, c], 10.0) == pytest.approx(5.0)
    assert clip_grad_norm([a, b, c], 1.0) == pytest.approx(5.0)
    assert math.sqrt((a.grad ** 2).sum() + (b.grad ** 2).sum()) == pytest.approx(1.0, rel=1e-5)


def test_adamw_matches_hand_computation():
    p = Tensor(np.array([[1.0, -2.0]]), requires_grad=True)
    q = Tensor(np.array([0.5]), requires_grad=True)
    opt = AdamW([("w", p), ("norm.weight", q)], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5)
    assert opt.decay == [True, False]
    p.grad = np.array([[0.2, -0.4]])
    q.grad = np.array([1.0])
    opt.step()
    # first step: m/c1 = g, v/c2 = g^2, so the update is lr * sign(g)
    np.testing.assert_allclose(p.data, np.array([[1.0, -2.0]]) * (1 - 0.05) - 0.1 * np.array([[1, -1]]), rtol=1e-6)
    np.testing.assert_allclose(q.data, [0.4], rtol=1e-6)
    sd = opt.state_dict()
    opt2 = AdamW([("w", p), ("norm.weight", q)])
    opt2.load_state_dict(sd)
    assert opt2.t == 1 and np.array_equal(opt2.m[0], opt.m[0])


def test_adamw_minimises_a_quadratic():
    w = Tensor(np.array([5.0, -3.0]), requires_grad=True)
    opt = AdamW([("w", w)], lr=0.1, weight_decay=0.0)
    for _ in range(300):
        loss = ((w - 1.0) ** 2).sum()
        w.grad = None
        loss.backward()
        opt.step()
    np.testing.assert_allclose(w.data, 1.0, atol=1e-2)


def test_build_model_rejects_unknown_kind():
    with pytest.raises(ValueError):
        build_model({"kind": "rnn"})


@pytest.mark.parametrize("kind", ["mamba", "transformer"])
def test_short_training_run_lowers_the_loss(kind, tmp_path):
    tok = CharTokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    tr, va = split_data(ids)
    cfg = {"kind": kind, "vocab_size": tok.vocab_size, "d_model": 32, "n_layers": 1}
    if kind == "mamba":
        cfg["d_state"] = 8
    model = build_model(cfg, seed=0)
    tc = TrainConfig(steps=60, batch_size=8, seq_len=32, lr=1e-2, min_lr=1e-3, warmup=5,
                     eval_every=30, eval_batches=2, log=False,
                     mode="recurrent" if kind == "mamba" else "parallel")
    saved = []
    out = train(model, tr, va, tc, checkpoint=lambda step, opt: saved.append(step))
    hist = out["history"]
    assert saved == [30, 60] and len(hist) == 2
    assert out["first_loss"] > math.log(tok.vocab_size) - 0.5
    assert hist[-1]["val_loss"] < out["first_loss"] - 0.6
    assert out["last_loss"] < out["first_loss"] - 0.6


def test_checkpoint_round_trip_and_resume(tmp_path):
    tok = CharTokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    tr, va = split_data(ids)
    cfg = {"kind": "mamba", "vocab_size": tok.vocab_size, "d_model": 16, "n_layers": 1, "d_state": 4}
    tc = TrainConfig(steps=10, batch_size=4, seq_len=16, eval_every=5, eval_batches=1, log=False)
    model = build_model(cfg)
    out = train(model, tr, va, tc)
    path = tmp_path / "ck.npz"
    save_checkpoint(str(path), model, tok, out["optimizer"], step=10, extra={"note": "x"})
    m2, tok2, meta, opt2 = load_checkpoint(str(path), with_optimizer=True)
    assert meta["step"] == 10 and meta["extra"] == {"note": "x"} and tok2.chars == tok.chars
    assert opt2.t == 10
    x = ids[None, :40]
    np.testing.assert_array_equal(model(x).data, m2(x).data)
    # resuming continues from the saved step with the saved moments
    tc2 = TrainConfig(steps=14, batch_size=4, seq_len=16, eval_every=2, eval_batches=1, log=False)
    out2 = train(m2, tr, va, tc2, opt=opt2, start_step=10)
    assert [h["step"] for h in out2["history"]] == [12, 14] and opt2.t == 14
    m3, _, _ = load_checkpoint(str(path))
    assert m3.parameters()[0].dtype == np.float32
    save_checkpoint(str(tmp_path / "noopt.npz"), m3, tok)
    _, _, _, fresh = load_checkpoint(str(tmp_path / "noopt.npz"), with_optimizer=True)
    assert fresh.t == 0


def test_evaluate_is_deterministic():
    tok = CharTokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    model = build_model({"kind": "transformer", "vocab_size": tok.vocab_size, "d_model": 16, "n_layers": 1})
    tc = TrainConfig(batch_size=2, seq_len=16, eval_batches=2)
    a = evaluate(model, ids, tc, np.random.default_rng(1))
    b = evaluate(model, ids, tc, np.random.default_rng(1))
    assert a == b and abs(a - cross_entropy(model(ids[None, :16]), ids[None, 1:17]).item()) < 1.0
