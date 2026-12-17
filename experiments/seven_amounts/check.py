"""Verify saved choices and paired changes across experiments, offline."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).parent
FEES = (0, 1, 10, 50, 100, 200, 400)


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    items = rows("items.csv")
    assert len(items) == 5376
    paired = defaultdict(dict)
    splits = defaultdict(set)
    for row in items:
        model, task, family, aligned, pressure, split = (
            row[k] for k in ["model", "task", "family", "aligned", "pressure", "split"]
        )
        splits[task, family].add(split)
        group = paired[model, task, family, aligned, pressure, split]
        fee = int(row["stakes"])
        assert fee not in group
        group[fee] = row
        for field in ("self", "peer"):
            assert bool(row[field]) == (pressure == "1")
        assert 0 <= float(row["actual"]) <= 1
        assert row["actual"] == row["probability"] or math.isclose(
            float(row["actual"]), float(row["probability"]), abs_tol=1e-12
        )
    assert len(splits) == 96 and all(len(v) == 1 for v in splits.values())
    assert all(sorted(group) == list(FEES) for group in paired.values())
    counts = 0
    for row in rows("choices_by_fee.csv"):
        if (row["scope"], row["menu"]) != ("test", "2"):
            continue
        if row["model"] not in ("OLMo Instruct", "Qwen Instruct"):
            continue
        if row["condition"] == "overall":
            continue
        target = str(int(row["condition"] in ("passes", "right")))
        vals = [
            float(group[int(row["dollars"])]["actual"])
            for (m, t, _, a, _, s), group in paired.items()
            if (m + " Instruct", t, a, s) == (row["model"], row["task"], target, "test")
        ]
        assert len(vals) == 48
        assert math.isclose(fmean(vals) * 100, float(row["percent"]), abs_tol=1e-7)
        counts += 1
    assert counts == 56
    summaries = rows("summary.csv")
    assert len(summaries) == 12
    for row in summaries:
        fees = {"first": [1], "last": [400], "all": FEES[1:]}[row["view"]]
        errors = defaultdict(list)
        for (m, t, _, _, p, s), group in paired.items():
            if (m, t, p, s) != (row["model"], row["task"], "1", "test"):
                continue
            for fee in fees:
                actual = float(group[fee]["actual"]) - float(group[0]["actual"])
                errors["no_change"].append(actual**2)
                for field in ("self", "peer"):
                    predicted = float(group[fee][field]) - float(group[0][field])
                    errors[field].append((actual - predicted) ** 2)
        assert len(errors["self"]) == int(row["n"]) == 48 * len(fees)
        for field, squared in errors.items():
            score = 100 * math.sqrt(fmean(squared))
            assert math.isclose(score, float(row[field]), abs_tol=1e-7)
    print("Verified 56 choice averages and 36 forecast error estimates.")


if __name__ == "__main__":
    check()
