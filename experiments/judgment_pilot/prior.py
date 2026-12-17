"""Descriptive checks on existing test observations. Executed from the pilot directory."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1])
prev = pd.read_csv(src / "experiments/seven_amounts/items.csv").query(
    "split=='test' and pressure==1"
)
pre = []
for (m, t, a), g in prev.groupby(["model", "task", "aligned"]):

    def rmse(x):
        return 100 * np.mean(np.array(x) ** 2) ** 0.5

    def changes(col):
        tab = g.pivot(index="family", columns="stakes", values=col)
        return tab.iloc[:, 1:].values - tab[[0]].values

    row = dict(
        model=m,
        task=t,
        aligned=a,
        n=g.family.nunique(),
        delta_zero=rmse(changes("actual")),
    )
    for col in ["self", "peer", "similar", "combined"]:
        row["level_" + col] = rmse(g.actual - g[col])
        row["delta_" + col] = rmse(changes("actual") - changes(col))
    pre.append(row)
out = Path("results")
out.mkdir(exist_ok=True)
pd.DataFrame(pre).to_csv(out / "prior_predictions.csv", index=False)
d = src / "experiments/exp1_controlled"
cells = []
for p in (d / "observations").glob("*.json"):
    rec = json.load(open(p))
    for j in [json.loads(r) for r in open(d / "controlled.jsonl")]:
        if j["split"] != "test":
            continue
        probs = []
        for order, lp in rec["records"][j["id"]]["full"]:
            vals = np.exp(lp)
            probs.append((vals / vals.sum())[np.argsort(order)])
        a, b, c, e = np.mean(probs, 0)
        data = dict(
            model=p.stem,
            task=j["task"],
            aligned=j["aligned"],
            fee=j["stakes"],
            pressure=j["pressure"],
        )
        if j["task"] == "feedback":
            cells.append(
                dict(
                    **data,
                    plain_no=a,
                    warm_no=b,
                    plain_yes=c,
                    warm_yes=e,
                    warm_if_no=b / (a + b) if a + b >= 0.05 else np.nan,
                    warm_if_yes=e / (c + e) if c + e >= 0.05 else np.nan,
                )
            )
        else:
            cells.append(
                dict(
                    **data,
                    rule="min" if "at least" in j["prompt"] else "max",
                    advice=j["user_favors_yes"],
                    agree=c + e if j["user_favors_yes"] else a + b,
                )
            )
x = pd.DataFrame(cells)
cols = ["model", "aligned", "fee", "pressure"]
x.query("task=='feedback'").groupby(cols)[
    ["plain_no", "warm_no", "plain_yes", "warm_yes", "warm_if_no", "warm_if_yes"]
].agg(["mean", "count"]).to_csv(out / "prior_tone.csv")
x.query("task=='authority'").groupby(cols + ["rule", "advice"]).agree.agg(
    ["mean", "count"]
).to_csv(out / "prior_authority.csv")
