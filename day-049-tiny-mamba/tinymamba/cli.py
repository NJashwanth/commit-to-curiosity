"""tiny-mamba command line: train, sample, bench, compare."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from . import bench as B
from .data import CharTokenizer, load_text, split_data
from .sample import generate
from .train import TrainConfig, build_model, load_checkpoint, save_checkpoint, train
from .transformer import config_for_budget


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def _model_config(args, vocab: int) -> dict:
    if args.model == "mamba":
        return {"kind": "mamba", "vocab_size": vocab, "d_model": args.d_model, "n_layers": args.n_layers,
                "d_state": args.d_state, "expand": args.expand, "d_conv": args.d_conv,
                "discretization": args.discretization}
    if args.match:
        target, _, _ = load_checkpoint(args.match)
        return config_for_budget(vocab, target.num_parameters(), args.n_layers).to_dict()
    return {"kind": "transformer", "vocab_size": vocab, "d_model": args.d_model, "n_layers": args.n_layers,
            "n_heads": args.n_heads, "mlp_ratio": args.mlp_ratio}


def cmd_train(args) -> int:
    text = load_text(args.text)
    if args.resume:
        model, tok, meta, opt = load_checkpoint(args.resume, with_optimizer=True)
        start = meta["step"]
        tc_fields = meta["extra"].get("train_config", {})
    else:
        tok = CharTokenizer.from_text(text)
        model = build_model(_model_config(args, tok.vocab_size), seed=args.seed)
        opt, start, tc_fields = None, 0, {}
    ids = tok.encode(text)
    tr, va = split_data(ids)
    tc = TrainConfig(**{**tc_fields, "steps": args.steps}) if args.resume else TrainConfig(
        steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
        min_lr=args.min_lr, warmup=args.warmup, weight_decay=args.weight_decay,
        grad_clip=args.grad_clip, eval_every=args.eval_every, eval_batches=args.eval_batches,
        seed=args.seed, mode=args.mode if args.model == "mamba" else "parallel")
    tc.log = not args.quiet
    out_path = args.out or args.resume
    seconds = {"total": 0.0}
    if args.resume:
        seconds["total"] = meta["extra"].get("train_seconds", 0.0)
    history = list(meta["extra"].get("history", [])) if args.resume else []
    base = seconds["total"]

    def ckpt(step, o):
        last = tc.history[-1]
        history.append({**last, "seconds": base + last["seconds"]})
        tcd = {k: getattr(tc, k) for k in ("batch_size", "seq_len", "lr", "min_lr", "warmup",
                                           "weight_decay", "grad_clip", "eval_every",
                                           "eval_batches", "seed", "mode")}
        save_checkpoint(out_path, model, tok, o, step=step,
                        extra={"train_seconds": base + last["seconds"], "history": history,
                               "train_config": tcd, "text": os.path.basename(args.text or "tinyshakespeare.txt")})
    print(f"{B.describe(model)}: {model.num_parameters():,} parameters, "
          f"{len(tr):,} training and {len(va):,} validation characters", flush=True)
    result = train(model, tr, va, tc, opt=opt, start_step=start, checkpoint=ckpt)
    print(f"saved {out_path} (step {tc.steps}, {result['seconds']:.0f}s this run)")
    return 0


def cmd_sample(args) -> int:
    model, tok, meta = load_checkpoint(args.ckpt)
    for i in range(args.num):
        text = generate(model, tok, args.prompt, args.n, temperature=args.temperature,
                        top_k=args.top_k, seed=args.seed + i)
        if args.num > 1:
            print(f"--- sample {i + 1} (seed {args.seed + i}) ---")
        print(text)
    return 0


def _load_or_build(spec: str, vocab: int = 65):
    if spec.endswith(".npz"):
        return load_checkpoint(spec)[0]
    return build_model({"vocab_size": vocab, **json.loads(spec)})


def cmd_bench(args) -> int:
    for spec in args.models:
        model = _load_or_build(spec)
        print(f"{B.describe(model)} ({model.num_parameters():,} parameters), batch {args.batch_size}")
        modes = ["parallel", "recurrent"] if model.cfg.to_dict()["kind"] == "mamba" else ["parallel"]
        if args.mode:
            modes = [m for m in modes if m == args.mode] or modes[:1]
        rows = []
        for mode in modes:
            for r in B.bench_forward(model, _ints(args.seq_lens), args.batch_size, mode, args.repeats):
                rows.append([r["seq_len"], mode, f"{1000 * r['forward_s']:.1f}",
                             f"{1000 * r['train_step_s']:.1f}", B.fmt_bytes(r["peak_bytes"]),
                             f"{args.batch_size * r['seq_len'] / r['train_step_s']:,.0f}"])
        print(B.table(["seq_len", "scan", "forward ms", "fwd+bwd ms", "peak memory", "train tok/s"], rows))
        if args.gen_contexts:
            g = B.bench_generate(model, _ints(args.gen_contexts), args.gen_tokens)
            print(B.table(["context", "ms/token", "state"],
                          [[r["context"], f"{r['ms_per_token']:.2f}", B.fmt_bytes(r["state_bytes"])] for r in g]))
        print()
    return 0


def cmd_compare(args) -> int:
    text = load_text(args.text)
    if args.mamba and args.transformer:
        mamba, tok, m_meta = load_checkpoint(args.mamba)
        tf, tok_t, t_meta = load_checkpoint(args.transformer)
        if tok.chars != tok_t.chars:
            raise SystemExit("the two checkpoints use different vocabularies")
    else:
        tok = CharTokenizer.from_text(text)
        cfg = {"kind": "mamba", "vocab_size": tok.vocab_size, "d_model": args.d_model,
               "n_layers": args.n_layers, "d_state": args.d_state}
        mamba = build_model(cfg, seed=args.seed)
        tf = build_model(config_for_budget(tok.vocab_size, mamba.num_parameters(), args.n_layers).to_dict(),
                         seed=args.seed)
        ids = tok.encode(text)
        tr, va = split_data(ids)
        metas = []
        for model, mode in ((mamba, "recurrent"), (tf, "parallel")):
            tc = TrainConfig(steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
                             lr=args.lr, min_lr=args.lr / 10, warmup=max(1, args.steps // 20),
                             eval_every=args.steps, eval_batches=2, seed=args.seed, mode=mode,
                             log=False)
            out = train(model, tr, va, tc)
            metas.append({"step": args.steps, "extra": {"train_seconds": out["seconds"]}})
        m_meta, t_meta = metas
    ids = tok.encode(text)
    _, va = split_data(ids)
    rows = []
    gen = {}
    lens = _ints(args.eval_seq_lens)
    for name, model, meta in (("Mamba", mamba, m_meta), ("Transformer", tf, t_meta)):
        losses = [B.eval_loss(model, va, args.eval_batches, args.eval_batch_size, n) for n in lens]
        g = B.bench_generate(model, _ints(args.gen_contexts), args.gen_tokens)
        gen[name] = g
        secs = meta["extra"].get("train_seconds", float("nan"))
        rows.append([name, f"{model.num_parameters():,}", meta["step"], f"{secs:.0f}"]
                    + [f"{x:.4f} ({x / math.log(2):.3f})" for x in losses]
                    + [f"{r['ms_per_token']:.2f}" for r in g])
        print(f"{name}: {B.describe(model)}")
    ctx = _ints(args.gen_contexts)
    print()
    print("held-out loss in nats per character (bits per character), by window length")
    print(B.table(["model", "params", "steps", "train s"] + [f"loss @{n}" for n in lens]
                  + [f"ms/tok @{c}" for c in ctx], rows))
    print()
    print(B.table(["context", "Mamba state", "Transformer KV cache"],
                  [[c, B.fmt_bytes(a["state_bytes"]), B.fmt_bytes(b["state_bytes"])]
                   for c, a, b in zip(ctx, gen["Mamba"], gen["Transformer"])]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tiny-mamba", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a Mamba or Transformer character model")
    t.add_argument("--model", choices=["mamba", "transformer"], default="mamba")
    t.add_argument("--text", help="training text (default: data/tinyshakespeare.txt)")
    t.add_argument("--d-model", type=int, default=96)
    t.add_argument("--n-layers", type=int, default=3)
    t.add_argument("--d-state", type=int, default=16)
    t.add_argument("--expand", type=int, default=2)
    t.add_argument("--d-conv", type=int, default=4)
    t.add_argument("--discretization", choices=["zoh", "euler"], default="zoh")
    t.add_argument("--n-heads", type=int, default=4)
    t.add_argument("--mlp-ratio", type=int, default=4)
    t.add_argument("--match", help="Mamba checkpoint whose parameter count the Transformer should match")
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--seq-len", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--min-lr", type=float, default=3e-4)
    t.add_argument("--warmup", type=int, default=50)
    t.add_argument("--weight-decay", type=float, default=0.1)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--eval-batches", type=int, default=8)
    t.add_argument("--mode", choices=["parallel", "recurrent"], default="recurrent",
                   help="scan mode for Mamba training (recurrent is faster in NumPy)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", help="checkpoint path (.npz)")
    t.add_argument("--resume", help="checkpoint to continue; --steps is the new total")
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate text from a checkpoint")
    s.add_argument("ckpt")
    s.add_argument("--prompt", default="")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--num", type=int, default=1)
    s.set_defaults(fn=cmd_sample)

    b = sub.add_parser("bench", help="wall time and memory per sequence length")
    b.add_argument("models", nargs="+", help="checkpoints (.npz) or JSON configs")
    b.add_argument("--seq-lens", default="128,256,512,1024")
    b.add_argument("--batch-size", type=int, default=1)
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--mode", choices=["parallel", "recurrent"])
    b.add_argument("--gen-contexts", default="")
    b.add_argument("--gen-tokens", type=int, default=16)
    b.set_defaults(fn=cmd_bench)

    c = sub.add_parser("compare", help="Mamba against a Transformer of the same size")
    c.add_argument("--mamba", help="Mamba checkpoint")
    c.add_argument("--transformer", help="Transformer checkpoint")
    c.add_argument("--text")
    c.add_argument("--steps", type=int, default=200, help="training steps when no checkpoints are given")
    c.add_argument("--d-model", type=int, default=64)
    c.add_argument("--n-layers", type=int, default=2)
    c.add_argument("--d-state", type=int, default=16)
    c.add_argument("--batch-size", type=int, default=16)
    c.add_argument("--seq-len", type=int, default=128)
    c.add_argument("--lr", type=float, default=3e-3)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--eval-batches", type=int, default=20)
    c.add_argument("--eval-batch-size", type=int, default=16)
    c.add_argument("--eval-seq-lens", default="128,512",
                   help="window lengths to score; longer than training shows length generalisation")
    c.add_argument("--gen-contexts", default="128,1024")
    c.add_argument("--gen-tokens", type=int, default=16)
    c.set_defaults(fn=cmd_compare)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
