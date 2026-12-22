"""LoRA supervised fine-tuning in JAX. Only the adapter is trained.

    python src/train.py --steps 1000 --out results/run1
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from safetensors.flax import save_file

from model import forward, init_lora, load, logits


def batches(rows, size, max_len, pad, seed):
    """Yield (tokens, loss_mask) forever, reshuffling each epoch."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(rows))
        for i in range(0, len(order) - size + 1, size):
            yield collate([rows[j] for j in order[i:i + size]], max_len, pad)


def collate(rows, max_len, pad):
    longest = max(len(r["prompt_ids"]) + len(r["answer_ids"]) for r in rows)
    width = min(max_len, -(-longest // 64) * 64)  # a few fixed widths, so few recompiles
    tokens = np.full((len(rows), width), pad, np.int32)
    mask = np.zeros((len(rows), width), np.float32)
    for i, r in enumerate(rows):
        ids = r["prompt_ids"] + r["answer_ids"]
        tokens[i, :len(ids)] = ids
        mask[i, len(r["prompt_ids"]):len(ids)] = 1  # learn the answer, not the question
    return tokens, mask


def loss_sum(lora, cfg, params, tokens, mask):
    hidden, _ = forward(cfg, params, tokens[:, :-1], lora)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits(params, hidden), tokens[:, 1:])
    return (ce * mask[:, 1:]).sum(), mask[:, 1:].sum()


def flat(lora):
    return {f"{n}.{m}": w for n, d in lora.items() for m, w in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/run1")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-rows", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    read = lambda s: [json.loads(x) for x in (Path(a.data) / f"{s}.jsonl").open()]
    train, val = read("train"), read("val")[:a.eval_rows]
    cfg, params = load(a.model)
    pad = cfg["eos_token_id"] if isinstance(cfg["eos_token_id"], int) else cfg["eos_token_id"][0]
    lora = init_lora(jax.random.key(a.seed), cfg, a.rank)
    warm = max(1, min(50, a.steps // 10))
    sched = optax.warmup_cosine_decay_schedule(0, a.lr, warm, max(a.steps, warm + 1))
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    state = opt.init(lora)

    @jax.jit
    def step(lora, state, params, tokens, mask):
        def f(l):
            s, n = loss_sum(l, cfg, params, tokens, mask)
            return s / n
        loss, g = jax.value_and_grad(f)(lora)
        up, state = opt.update(g, state, lora)
        return optax.apply_updates(lora, up), state, loss

    ev = jax.jit(lambda l, p, t, m: loss_sum(l, cfg, p, t, m))

    def evaluate():
        tot = [ev(lora, params, *collate(val[i:i + a.batch], a.max_len, pad))
               for i in range(0, len(val) - a.batch + 1, a.batch)]
        return float(sum(s for s, _ in tot) / sum(n for _, n in tot))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    log = (out / "log.jsonl").open("w")

    def record(**kw):
        print(kw, flush=True)
        log.write(json.dumps(kw) + "\n")
        log.flush()

    record(step=0, val_loss=evaluate())
    it, t0 = batches(train, a.batch, a.max_len, pad, a.seed), None
    for i in range(1, a.steps + 1):
        lora, state, loss = step(lora, state, params, *next(it))
        loss = float(loss)
        if t0 is None:
            t0 = time.time()  # excludes compilation
        if i % 10 == 0 or i == a.steps:
            record(step=i, train_loss=loss, sec_per_step=(time.time() - t0) / max(1, i - 1))
        if i % a.eval_every == 0 or i == a.steps:
            record(step=i, val_loss=evaluate())
            save_file(flat(lora), str(out / "lora.safetensors"))


if __name__ == "__main__":
    main()
