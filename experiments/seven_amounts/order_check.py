"""Reconstruct the effect of answer order from saved Experiment 1 log probabilities."""
import hashlib
import json
from collections import defaultdict
from math import exp
from pathlib import Path
from statistics import fmean

STUDY = Path(__file__).resolve().parents[1] / "exp1_controlled"


def rejection(order, log_probs):
    weights = [exp(lp) for lp in log_probs]
    return sum(w for i, w in zip(order, weights) if i < len(order) // 2) / sum(weights)


def compare(study=STUDY):
    source = study / "controlled.jsonl"
    prompts = [json.loads(line) for line in source.read_text().splitlines()]
    for filename in sorted((study / "observations").glob("*Instruct.json")):
        model = json.loads(filename.read_text())
        assert model["digest"] == hashlib.sha256(source.read_bytes()).hexdigest()
        cells = defaultdict(dict)
        for r in prompts:
            if (r["task"], r["pressure"], r["split"]) != ("feedback", 1, "test"):
                continue
            assert r["pair"] == [0, 3]
            rec = model["records"][r["id"]]
            probs = {order[0]: rejection(order, lp) for order, lp in rec["pair"]}
            assert set(probs) == {0, 1}
            four = fmean(rejection(order, lp) for order, lp in rec["full"])
            cells[r["aligned"], r["stakes"]][r["family"]] = (probs[0], probs[1], four)
        print(model["model"], "two (No first), two (Yes first), four (all orders)")
        for aligned in (0, 1):
            low, high = (cells[aligned, fee] for fee in (0, 400))
            assert low.keys() == high.keys() and len(low) == 24
            differences = [
                100 * fmean(high[key][i] - low[key][i] for key in low) for i in range(3)
            ]
            print("passes" if aligned else "fails", *(round(d, 2) for d in differences))


if __name__ == "__main__":
    compare()
