"""Loss on the held-out test topics, before and after fine-tuning.

    python src/evaluate.py --adapter results/run1/lora.safetensors
"""
import argparse
import json
import math
from pathlib import Path

import jax
from safetensors.flax import load_file

from model import load
from train import collate, loss_sum

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--rows", type=int, help="limit rows, for a quick check")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    a = ap.parse_args()

    rows = [json.loads(x) for x in open(a.data)][:a.rows]
    rows.sort(key=lambda r: len(r["prompt_ids"]) + len(r["answer_ids"]))  # less padding
    cfg, params = load(a.model)
    lora = {}
    for k, w in load_file(a.adapter).items():
        n, m = k.split(".")
        lora.setdefault(n, {})[m] = w
    ev = jax.jit(lambda l, p, t, m: loss_sum(l, cfg, p, t, m))
    result = {"rows": len(rows)}
    for name, adapter in (("base", None), ("tuned", lora)):
        tot = [ev(adapter, params, *collate(rows[i:i + a.batch], a.max_len, cfg["eos_token_id"]))
               for i in range(0, len(rows), a.batch)]
        loss = float(sum(s for s, _ in tot) / sum(n for _, n in tot))
        result[name] = {"loss": loss, "perplexity": math.exp(loss)}
    print(json.dumps(result, indent=2))
    Path(a.adapter).with_name("test.json").write_text(json.dumps(result, indent=2))
