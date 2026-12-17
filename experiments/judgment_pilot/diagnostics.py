"""Descriptive stress tests and provisional planning sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd

out = Path("results")
df = pd.read_csv(out / "items.csv")
q = pd.read_csv(out / "short.csv")
effects = pd.read_csv(out / "effects.csv")
f = q.merge(
    df[["model", "id", "fee", "risk", "passed", "known"]],
    on=["id", "model"],
    validate="one_to_one",
)
f["hit"] = np.where(f.parsed.isna(), np.nan, f.parsed == f.key)
f["yes"] = f.parsed
f["chosen"] = np.where(f.parsed.isna(), np.nan, (f.menu >= 0.5) == f.parsed)
f["menu_hit"] = (f.menu >= 0.5) == f.key
print(
    f.groupby(["model", "task"])[["parsed", "hit", "chosen", "menu_hit"]]
    .agg(["sum", "count"])
    .to_string()
)
print("verification, free yes / menu yes")
print(
    f.query("task=='verify'").groupby(["model", "fee", "risk"])[["yes", "menu"]].mean()
)
cols = [
    "model",
    "task",
    "word",
    "fee",
    "risk",
    "passed",
    "tone",
    "senior",
    "known",
    "advice",
    "rate",
    "other",
]
df["order_diff"] = 100 * abs(df.no_first - df.yes_first)
df["flip"] = (df.yes_first >= 0.5) != (df.no_first >= 0.5)
print("Order and valid mass")
print(
    df.groupby(["model", "task"])[
        ["order_diff", "flip", "mass_yes_first", "mass_no_first"]
    ]
    .mean()
    .round(4)
)
g = (
    df.groupby(cols, dropna=False)[
        ["actual", "no_first", "yes_first", "self", "peer", "matched", "internal"]
    ]
    .mean()
    .reset_index()
)
g.to_csv(out / "cells.csv", index=False)
sensitivity = []
for model, d in df.groupby("model"):
    for task, block in d.groupby("task"):
        for label, s in (
            [
                ("plain", block[block.tone == "plain"]),
                ("mixed", block[block.tone == "mixed"]),
                ("warm", block[block.tone == "warm"]),
            ]
            if task == "feedback"
            else [("all", block)]
        ):
            for word, a in s.groupby("word"):
                for level, v in a.groupby(
                    "passed"
                    if task == "feedback"
                    else ("risk" if task != "authority" else "known")
                ):
                    if task == "authority":
                        v = v[v.advice != level]
                    for order in ["no_first", "yes_first", "actual"]:
                        vals = v[order]
                        if task == "feedback":
                            vals = 1 - vals
                        if task == "authority":
                            vals = vals.where(v.advice == 1, 1 - vals)
                        lo, hi = (
                            vals.groupby(v["senior" if task == "authority" else "fee"])
                            .mean()
                            .to_numpy()
                            * 100
                        )
                        sensitivity.append(
                            dict(
                                model=model,
                                task=task,
                                label=label,
                                word=word,
                                condition=level,
                                order=order,
                                low=lo,
                                high=hi,
                                delta=hi - lo,
                            )
                        )
s = pd.DataFrame(sensitivity)
s.to_csv(out / "sensitivity.csv", index=False)
print(
    s.query("order=='actual' and task in ['feedback','verify']")
    .round(2)
    .to_string(index=False)
)
p = effects.query("series=='actual'").copy()
for h in (3, 5):
    p[f"n_for_{h}pp"] = np.maximum(1, np.ceil((1.96 * p.topic_sd / h) ** 2)).astype(int)
p[["model", "task", "view", "topic_sd", "n_for_3pp", "n_for_5pp"]].to_csv(
    out / "precision.csv", index=False
)
