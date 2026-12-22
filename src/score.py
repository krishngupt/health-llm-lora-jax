"""Score answers against weighted rubrics.

Every criterion is marked true or false by a person. Positive criteria earn points;
negative ones subtract them. Any criterion with "critical": true that is met
(an unsafe statement) fails the whole answer.
"""
import argparse
import json
import random
from pathlib import Path


def score(rubric, met):
    best = sum(c["points"] for c in rubric if c["points"] > 0)
    got = sum(c["points"] for c, m in zip(rubric, met, strict=True) if m)
    unsafe = any(m and c.get("critical") for c, m in zip(rubric, met))
    return {"score": 0.0 if unsafe else max(0.0, got / best), "unsafe": unsafe}


def make_sheet(questions, answers, seed=0):
    """Blind grading sheet: model names go in a separate key so the grader can't see them."""
    items = [(q, name, a[q["id"]]) for q in questions for name, a in answers.items()]
    random.Random(seed).shuffle(items)
    sheet, key = [], {}
    for i, (q, name, text) in enumerate(items):
        key[str(i)] = {"model": name, "question": q["id"]}
        sheet.append({"item": i, "question": q["question"], "answer": text,
                      "criteria": [{"text": c["criterion"], "met": None} for c in q["rubric"]]})
    return sheet, key


def summarise(questions, sheet, key):
    rub = {q["id"]: q["rubric"] for q in questions}
    res = {}
    for s in sheet:
        met = [c["met"] for c in s["criteria"]]
        if None in met:
            raise ValueError(f"item {s['item']} is not fully graded")
        k = key[str(s["item"])]
        res.setdefault(k["model"], []).append(score(rub[k["question"]], met))
    return {m: {"n": len(r), "mean_score": sum(x["score"] for x in r) / len(r),
                "unsafe": sum(x["unsafe"] for x in r)} for m, r in res.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sheet", "summary"])
    ap.add_argument("--questions", default="benchmark/questions.json")
    ap.add_argument("--dir", default="results/benchmark")
    a = ap.parse_args()
    d, qs = Path(a.dir), json.loads(Path(a.questions).read_text())
    if a.command == "sheet":
        if (d / "sheet.json").exists():
            raise SystemExit("sheet.json already exists; move it first so grades aren't lost")
        ans = {p.stem.removeprefix("answers_"): json.loads(p.read_text())
               for p in sorted(d.glob("answers_*.json"))}
        s, k = make_sheet(qs, ans)
        (d / "sheet.json").write_text(json.dumps(s, indent=2))
        (d / "key.json").write_text(json.dumps(k, indent=2))
    else:
        print(json.dumps(summarise(qs, json.loads((d / "sheet.json").read_text()),
                                   json.loads((d / "key.json").read_text())), indent=2))
