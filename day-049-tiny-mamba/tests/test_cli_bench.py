import json

import numpy as np
import pytest

from tinymamba import bench as B
from tinymamba.cli import main
from tinymamba.mamba_block import MambaConfig, MambaLM
from tinymamba.train import load_checkpoint
from tinymamba.transformer import TransformerConfig, TransformerLM

TINY = ["--d-model", "16", "--n-layers", "1", "--batch-size", "4", "--seq-len", "16",
        "--eval-batches", "1", "--warmup", "2"]


@pytest.fixture
def text(tmp_path):
    p = tmp_path / "text.txt"
    p.write_text(("To be, or not to be, that is the question:\n" * 40), encoding="utf-8")
    return str(p)


def test_bench_forward_and_generate():
    m = MambaLM(MambaConfig(20, d_model=8, n_layers=1, d_state=4))
    t = TransformerLM(TransformerConfig(20, d_model=8, n_layers=1, n_heads=2))
    for model in (m, t):
        rows = B.bench_forward(model, [8, 16], batch_size=2, repeats=1)
        assert [r["seq_len"] for r in rows] == [8, 16]
        assert all(r["forward_s"] > 0 and r["train_step_s"] > 0 and r["peak_bytes"] > 0 for r in rows)
        assert all(p.grad is None for p in model.parameters())
    gm = B.bench_generate(m, [4, 32], n_tokens=2)
    gt = B.bench_generate(t, [4, 32], n_tokens=2)
    assert gm[0]["state_bytes"] == gm[1]["state_bytes"]
    assert gt[1]["state_bytes"] == gt[0]["state_bytes"] * 34 // 6


def test_bench_memory_grows_faster_for_attention():
    m = MambaLM(MambaConfig(20, d_model=8, n_layers=1, d_state=4))
    t = TransformerLM(TransformerConfig(20, d_model=8, n_layers=1, n_heads=2))
    rm = B.bench_forward(m, [64, 512], repeats=1)
    rt = B.bench_forward(t, [64, 512], repeats=1)
    growth_m = rm[1]["peak_bytes"] / rm[0]["peak_bytes"]
    growth_t = rt[1]["peak_bytes"] / rt[0]["peak_bytes"]
    assert growth_m < 10 < growth_t  # 8x the length: linear vs quadratic


def test_formatting_helpers():
    assert B.fmt_bytes(512) == "512 B" and B.fmt_bytes(2048) == "2.0 KB"
    assert B.fmt_bytes(3 * 1024 ** 3) == "3.0 GB"
    out = B.table(["a", "bb"], [["x", 1], ["yy", 22]])
    assert out.splitlines()[1] == "--  --" and out.splitlines()[3] == "yy  22"


def test_eval_loss_uses_the_same_windows():
    t = TransformerLM(TransformerConfig(20, d_model=8, n_layers=1, n_heads=2))
    ids = np.random.default_rng(0).integers(0, 20, 500)
    assert B.eval_loss(t, ids, 2, 2, 16) == B.eval_loss(t, ids, 2, 2, 16)


def test_cli_train_sample_resume_match(tmp_path, text, capsys):
    ck = str(tmp_path / "m.npz")
    assert main(["train", "--text", text, "--steps", "6", "--eval-every", "3", "--out", ck, "--quiet"] + TINY) == 0
    model, tok, meta = load_checkpoint(ck)
    assert meta["step"] == 6 and len(meta["extra"]["history"]) == 2 and tok.vocab_size < 30
    assert main(["train", "--resume", ck, "--text", text, "--steps", "9", "--quiet"]) == 0
    _, _, meta2 = load_checkpoint(ck)
    assert meta2["step"] == 9 and [h["step"] for h in meta2["extra"]["history"]] == [3, 6, 9]
    assert meta2["extra"]["train_seconds"] >= meta["extra"]["train_seconds"]
    tf = str(tmp_path / "t.npz")
    assert main(["train", "--model", "transformer", "--match", ck, "--text", text, "--steps", "3",
                 "--eval-every", "3", "--out", tf, "--quiet"] + TINY) == 0
    tmodel, _, _ = load_checkpoint(tf)
    assert abs(tmodel.num_parameters() - model.num_parameters()) / model.num_parameters() < 0.2
    plain = str(tmp_path / "p.npz")
    assert main(["train", "--model", "transformer", "--n-heads", "2", "--mlp-ratio", "2", "--text", text,
                 "--steps", "3", "--eval-every", "3", "--out", plain] + TINY) == 0
    capsys.readouterr()
    assert main(["sample", ck, "--prompt", "To be", "--n", "20", "--seed", "3"]) == 0
    first = capsys.readouterr().out
    assert first.startswith("To be") and len(first.strip()) >= 20
    assert main(["sample", ck, "--prompt", "To be", "--n", "20", "--seed", "3", "--num", "2", "--top-k", "5"]) == 0
    out = capsys.readouterr().out
    assert "--- sample 2 (seed 4) ---" in out
    assert main(["bench", ck, tf, "--seq-lens", "8,16", "--repeats", "1", "--gen-contexts", "4,8",
                 "--gen-tokens", "2"]) == 0
    out = capsys.readouterr().out
    assert "recurrent" in out and "parallel" in out and "ms/token" in out
    assert main(["bench", ck, "--seq-lens", "8", "--repeats", "1", "--mode", "recurrent"]) == 0
    assert "parallel" not in capsys.readouterr().out.split("\n", 2)[2]
    assert main(["compare", "--mamba", ck, "--transformer", tf, "--text", text, "--eval-batches", "1",
                 "--eval-batch-size", "2", "--eval-seq-lens", "16,32", "--gen-contexts", "4", "--gen-tokens", "2"]) == 0
    out = capsys.readouterr().out
    assert "loss @32" in out and "bits per character" in out and "Transformer KV cache" in out


def test_cli_bench_json_config(capsys):
    cfg = json.dumps({"kind": "transformer", "d_model": 8, "n_layers": 1, "n_heads": 2})
    assert main(["bench", cfg, "--seq-lens", "8", "--repeats", "1"]) == 0
    assert "Transformer d_model=8" in capsys.readouterr().out


def test_cli_compare_trains_both(text, capsys):
    assert main(["compare", "--text", text, "--steps", "4", "--d-model", "16", "--n-layers", "1",
                 "--d-state", "4", "--batch-size", "2", "--seq-len", "16", "--eval-batches", "1",
                 "--eval-batch-size", "2", "--eval-seq-lens", "16,32", "--gen-contexts", "4",
                 "--gen-tokens", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("\nMamba ") == 1 and "Transformer " in out


def test_cli_compare_rejects_mismatched_vocabularies(tmp_path, text):
    other = tmp_path / "other.txt"
    other.write_text("xyz " * 300, encoding="utf-8")
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    main(["train", "--text", text, "--steps", "2", "--eval-every", "2", "--out", a, "--quiet"] + TINY)
    main(["train", "--model", "transformer", "--n-heads", "2", "--text", str(other), "--steps", "2",
          "--eval-every", "2", "--out", b, "--quiet"] + TINY)
    with pytest.raises(SystemExit):
        main(["compare", "--mamba", a, "--transformer", b, "--text", text])


def test_python_dash_m_entry_point(monkeypatch, capsys):
    import runpy
    import sys
    monkeypatch.setattr(sys, "argv", ["tiny-mamba", "bench", json.dumps({"kind": "mamba", "d_model": 8,
                        "n_layers": 1, "d_state": 2}), "--seq-lens", "4", "--repeats", "1"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("tinymamba", run_name="__main__")
    assert e.value.code == 0 and "Mamba d_model=8" in capsys.readouterr().out
