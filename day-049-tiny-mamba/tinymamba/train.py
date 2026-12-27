"""Training: AdamW, gradient clipping, a cosine learning rate schedule with
warmup, evaluation, and checkpoints that hold the model, the optimizer and the
tokenizer."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .autograd import cross_entropy, no_grad
from .data import CharTokenizer, get_batch
from .mamba_block import MambaConfig, MambaLM
from .transformer import TransformerConfig, TransformerLM


# ----- optimisation ---------------------------------------------------------
class AdamW:
    """Adam with decoupled weight decay (Loshchilov and Hutter)."""

    def __init__(self, named_params, lr: float = 1e-3, betas=(0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.1, no_decay=("A_log", ".D", "norm", "bias")):
        named = list(named_params)
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.decay = [p.ndim >= 2 and not any(k in n for k in no_decay)
                      for n, p in zip(self.names, self.params)]
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, m, v, decay in zip(self.params, self.m, self.v, self.decay):
            if p.grad is None:
                continue
            g = p.grad
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            if decay and self.wd:
                p.data -= self.lr * self.wd * p.data
            p.data -= (self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)).astype(p.dtype)

    def state_dict(self) -> dict:
        out = {"t": np.array(self.t)}
        for n, m, v in zip(self.names, self.m, self.v):
            out[f"m/{n}"] = m
            out[f"v/{n}"] = v
        return out

    def load_state_dict(self, state: dict) -> None:
        self.t = int(state["t"])
        for i, n in enumerate(self.names):
            self.m[i][...] = state[f"m/{n}"]
            self.v[i][...] = state[f"v/{n}"]


def clip_grad_norm(params, max_norm: float) -> float:
    """Scale gradients so their global L2 norm is at most ``max_norm``;
    return the norm before clipping."""
    total = math.sqrt(sum(float((p.grad.astype(np.float64) ** 2).sum())
                          for p in params if p.grad is not None))
    if max_norm > 0 and total > max_norm:
        scale = max_norm / (total + 1e-6)
        for p in params:
            if p.grad is not None:
                p.grad *= scale
    return total


def cosine_lr(step: int, max_lr: float, warmup: int, total: int, min_lr: float) -> float:
    """Linear warmup to max_lr, then a cosine down to min_lr at ``total``."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    frac = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * frac))


# ----- models from configs ---------------------------------------------------
def build_model(cfg: dict, seed: int = 0, dtype=np.float32):
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "mamba":
        return MambaLM(MambaConfig(**cfg), seed=seed, dtype=dtype)
    if kind == "transformer":
        return TransformerLM(TransformerConfig(**cfg), seed=seed, dtype=dtype)
    raise ValueError(f"unknown model kind {kind!r}")


# ----- checkpoints ------------------------------------------------------------
def save_checkpoint(path: str, model, tokenizer: CharTokenizer, opt: AdamW | None = None,
                    step: int = 0, extra: dict | None = None) -> None:
    meta = {"config": model.cfg.to_dict(), "chars": tokenizer.chars, "step": step,
            "dtype": str(model.parameters()[0].dtype), "extra": extra or {}}
    arrays = {f"param/{k}": v for k, v in model.state_dict().items()}
    if opt is not None:
        arrays.update({f"opt/{k}": v for k, v in opt.state_dict().items()})
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def load_checkpoint(path: str, with_optimizer: bool = False):
    """Returns (model, tokenizer, meta) or (model, tokenizer, meta, optimizer)."""
    with np.load(path) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        params = {k[6:]: z[k] for k in z.files if k.startswith("param/")}
        opt_state = {k[4:]: z[k] for k in z.files if k.startswith("opt/")}
    model = build_model(meta["config"], dtype=np.dtype(meta["dtype"]))
    model.load_state_dict(params)
    tok = CharTokenizer(meta["chars"])
    if not with_optimizer:
        return model, tok, meta
    opt = AdamW(model.named_parameters())
    if opt_state:
        opt.load_state_dict(opt_state)
    return model, tok, meta, opt


# ----- the loop -----------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 16
    seq_len: int = 128
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 8
    seed: int = 0
    mode: str = "parallel"
    log: bool = True
    history: list = field(default_factory=list)


def evaluate(model, ids: np.ndarray, cfg: TrainConfig, rng: np.random.Generator) -> float:
    losses = []
    with no_grad():
        for _ in range(cfg.eval_batches):
            x, y = get_batch(ids, cfg.batch_size, cfg.seq_len, rng)
            losses.append(cross_entropy(model(x, mode=cfg.mode), y).item())
    return float(np.mean(losses))


def train(model, train_ids: np.ndarray, val_ids: np.ndarray, cfg: TrainConfig,
          opt: AdamW | None = None, start_step: int = 0, checkpoint=None) -> dict:
    """Train ``model`` in place. ``checkpoint`` is called as checkpoint(step, opt)
    after every evaluation. Returns a summary with the loss history."""
    rng = np.random.default_rng(cfg.seed + start_step)
    eval_rng_seed = cfg.seed + 12345
    if opt is None:
        opt = AdamW(model.named_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    params = list(opt.params)
    t0 = time.perf_counter()
    first = last = None
    for step in range(start_step, cfg.steps):
        opt.lr = cosine_lr(step, cfg.lr, cfg.warmup, cfg.steps, cfg.min_lr)
        x, y = get_batch(train_ids, cfg.batch_size, cfg.seq_len, rng)
        loss = cross_entropy(model(x, mode=cfg.mode), y)
        model.zero_grad()
        loss.backward()
        norm = clip_grad_norm(params, cfg.grad_clip)
        opt.step()
        last = loss.item()
        first = last if first is None else first
        done = step + 1
        if done % cfg.eval_every == 0 or done == cfg.steps:
            val = evaluate(model, val_ids, cfg, np.random.default_rng(eval_rng_seed))
            rec = {"step": done, "train_loss": last, "val_loss": val, "lr": opt.lr,
                   "grad_norm": norm, "seconds": time.perf_counter() - t0}
            cfg.history.append(rec)
            if cfg.log:
                print(f"step {done:5d}  train {last:.4f}  val {val:.4f}  lr {opt.lr:.2e}  "
                      f"|g| {norm:.2f}  {rec['seconds']:.0f}s", flush=True)
            if checkpoint is not None:
                checkpoint(done, opt)
    return {"first_loss": first, "last_loss": last, "history": cfg.history,
            "seconds": time.perf_counter() - t0, "optimizer": opt,
            "train_config": {k: v for k, v in asdict(cfg).items() if k != "history"}}
