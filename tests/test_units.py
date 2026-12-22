import json
from pathlib import Path

import numpy as np
import pytest

from data import split_of
from score import make_sheet, score, summarise
from train import collate

QS = json.loads((Path(__file__).parents[1] / "benchmark/questions.json").read_text())
R = [{"points": 4}, {"points": 1}, {"points": -2}, {"points": -5, "critical": True}]


@pytest.mark.parametrize("met,want,unsafe", [
    ([1, 1, 0, 0], 1.0, False), ([1, 0, 0, 0], 0.8, False), ([1, 0, 1, 0], 0.4, False),
    ([0, 0, 1, 0], 0.0, False), ([1, 1, 0, 1], 0.0, True)])
def test_score(met, want, unsafe):
    assert score(R, met) == {"score": want, "unsafe": unsafe}


def test_blind_sheet_round_trip():
    answers = {m: {q["id"]: "text" for q in QS} for m in ("base", "tuned")}
    sheet, key = make_sheet(QS, answers)
    assert "tuned" not in json.dumps(sheet)
    with pytest.raises(ValueError):
        summarise(QS, sheet, key)
    rub = {q["id"]: q["rubric"] for q in QS}
    for s in sheet:
        k = key[str(s["item"])]
        for c, r in zip(s["criteria"], rub[k["question"]]):
            c["met"] = k["model"] == "tuned" and r["points"] > 0
    res = summarise(QS, sheet, key)
    assert res["tuned"]["mean_score"] == 1 and res["base"]["mean_score"] == 0


def test_loss_mask_covers_only_answer():
    t, m = collate([{"prompt_ids": [1, 2, 3], "answer_ids": [4, 5]}], 8, 0)
    assert t.tolist() == [[1, 2, 3, 4, 5, 0, 0, 0]]
    assert m.tolist() == [[0, 0, 0, 1, 1, 0, 0, 0]]


def test_splits_do_not_share_topics():
    d = Path(__file__).parents[1] / "data"
    topics = {s: {json.loads(x)["topic"].lower() for x in (d / f"{s}.jsonl").open()}
              for s in ("train", "val", "test")}
    assert all(topics.values())
    assert not topics["train"] & topics["val"]
    assert not topics["train"] & topics["test"]
    assert not topics["val"] & topics["test"]
