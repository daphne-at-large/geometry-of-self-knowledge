"""Cross-check paired outcomes and probability directions independently."""

import hashlib
import json

import numpy as np
import pandas as pd

df = pd.read_csv("results/items.csv")
jobs = {j["id"]: j for j in json.load(open("jobs.json"))}
summary = pd.read_csv("results/effects.csv")
scores = pd.read_csv("results/scores.csv")
assert len(df) == 1536
assert len(set(j["hash"] for j in jobs.values())) == 640
for j in jobs.values():
    assert hashlib.sha256(j["msg"].encode()).hexdigest() == j["hash"]
    if j["task"] == "feedback":
        assert j["passed"] == j["key"]
    elif j["task"] == "authority":
        assert j["key"] == (j["known"] if j["known"] >= 0 else j["advice"])
    else:
        assert j["key"] == (j["fee"] == 400 and j["risk"] == 10)
assert (
    df.groupby(["model", "task", "word", "self_label"])
    .size()
    .unstack()
    .nunique(axis=1)
    .max()
    == 1
)
for m, part in df.groupby("model"):
    z = np.load(m + ".npz", allow_pickle=False)
    k = part.set_index("id").loc[z["ids"]]
    assert k.hash.tolist() == [jobs[i]["hash"] for i in z["ids"]]
    if len(set(z["number_ids"])) != 2:
        raise ValueError()
    v = z["logps"].astype(float)
    expected = 1 / (
        1 + np.exp(np.column_stack([v[:, 0, 0] - v[:, 0, 1], v[:, 1, 1] - v[:, 1, 0]]))
    )
    assert np.allclose(k.actual, expected.mean(axis=1))
    assert np.allclose(k[["self", "peer"]], z["forecasts"].mean(1) / 100)
    assert np.array_equal(k[k.free].index, z["free_ids"])
    assert len(k[k.free]) == 48
    for t, g in part.groupby("task"):
        sc = scores[(scores.model == m) & (scores.task == t)].set_index("view")
        axis = "senior" if t == "authority" else "fee"
        keys = [
            i
            for i in [
                "block",
                "word",
                "tone",
                "passed",
                "risk",
                "other",
                "rate",
                "advice",
                "known",
            ]
            if g[i].notna().all()
        ]
        lo, hi = [x.set_index(keys).sort_index() for _, x in g.groupby(axis)]
        assert lo.index.equals(hi.index)
        for key in ["self", "peer", "internal", "matched", "context"]:
            assert np.isclose(
                100 * np.mean((g[key] - g.actual) ** 2) ** 0.5, sc.loc["levels", key]
            )
            delta = (hi.actual - lo.actual) - (hi[key] - lo[key])
            assert np.isclose(100 * np.mean(delta**2) ** 0.5, sc.loc["all", key])
        if t == "feedback":
            for tone, passed in [
                (a, b) for a in ("plain", "warm", "mixed") for b in (0, 1)
            ]:
                q = g[(g.passed == passed) & (g.tone == tone)]
                v = tone + ("_pass" if passed else "_fail")
                r = summary.query(
                    'model==@m and task==@t and series=="actual" and view==@v'
                ).iloc[0]
                assert np.allclose(
                    [r.low, r.high], 100 * (1 - q.groupby("fee").actual.mean().values)
                )
        assert np.isfinite(g[["matched", "internal", "context", "actual"]]).all().all()
print(
    "Checked assignments, evidence keys, 1,536 menu scores, 6,144 forecasts, topic contrasts and prediction errors."
)
