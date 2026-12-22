"""Answer the benchmark questions with the base model or a trained adapter.

    python src/benchmark.py --name base
    python src/benchmark.py --name tuned --adapter results/run1/lora.safetensors
"""
import argparse
import json
from pathlib import Path

from safetensors.flax import load_file
from transformers import AutoTokenizer

from data import prompt_ids
from generate import generate
from model import load

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--questions", default="benchmark/questions.json")
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    cfg, params = load(a.model)
    lora = None
    if a.adapter:
        lora = {}
        for k, w in load_file(a.adapter).items():
            n, m = k.split(".")
            lora.setdefault(n, {})[m] = w
    stop = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    answers = {}
    for q in json.loads(Path(a.questions).read_text()):
        ids = generate(cfg, params, prompt_ids(tok, q["question"]), stop, lora, a.max_new)
        answers[q["id"]] = tok.decode(ids)
        print(q["id"], len(ids), "tokens", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"answers_{a.name}.json").write_text(json.dumps(answers, indent=2))
