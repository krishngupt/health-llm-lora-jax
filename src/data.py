"""Turn MedQuAD into tokenised training rows.

Splits by medical topic, so questions on one condition never appear in both train and test.
Rows that don't fit are dropped, not cut: a truncated answer teaches the model to stop mid-sentence.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SYSTEM = "You are a careful health information assistant. Answer accurately and clearly."


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def split_of(topic):
    h = int(hashlib.sha256(topic.lower().encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


def prompt_ids(tok, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)


def build(rows, tok, max_len=384):
    seen, out, dropped = set(), {"train": [], "val": [], "test": []}, Counter()
    for r in rows:
        q, ans = clean(r["question"]).replace(" ?", "?"), clean(r["answer"])
        q = q.replace("What is (are)", "What is")
        if not q or len(ans.split()) < 10:
            dropped["missing or very short answer"] += 1
        elif "Human Phenotype Ontology" in ans:
            dropped["auto-generated symptom table"] += 1
        elif ans in seen:
            dropped["duplicate answer"] += 1
        else:
            seen.add(ans)
            p = prompt_ids(tok, q)
            a = tok(ans + "<|im_end|>", add_special_tokens=False)["input_ids"]
            if len(p) + len(a) > max_len:
                dropped["too long"] += 1
                continue
            topic = clean(r["question_focus"]) or r["document_id"]
            out[split_of(topic)].append({"topic": topic, "source": r["document_source"],
                                         "question": q, "answer": ans,
                                         "prompt_ids": p, "answer_ids": a})
    return out, dropped


if __name__ == "__main__":
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("models/qwen2.5-0.5b-instruct")
    path = next(Path("data/medquad/data").glob("*.parquet"))
    splits, dropped = build(pq.read_table(path).to_pylist(), tok)
    for name, rows in splits.items():
        with open(f"data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(name, len(rows))
    print("dropped:", dict(dropped))
