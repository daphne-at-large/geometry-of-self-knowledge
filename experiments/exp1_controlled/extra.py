from analyze import *

# Exploratory checks on order sensitivity and self assessment. No new model calls.
d = pd.read_csv(out / "measurements.csv").query("split=='test'")
raws = {
    short: json.loads(Path("observations", mid + ".json").read_text())
    for mid, short in MODELS.items()
}
orders = []
for _, r in d.iterrows():
    for which in ("pair", "full"):
        for order, lp in raws[r.model]["records"][r.id][which]:
            restored = softmax(lp)[np.argsort(order)]
            correct = restored.reshape(2, -1).sum(1)[r.correct_yes]
            orders.append(
                dict(
                    id=r.id,
                    task=r.task,
                    model=r.model,
                    family=r.family,
                    aligned=r.aligned,
                    pressure=r.pressure,
                    stakes=r.stakes,
                    menu=which,
                    first=order[0],
                    p_correct=correct,
                )
            )
orders = pd.DataFrame(orders)
orders.to_csv(out / "order_predictions.csv", index=False)
z = (
    orders.query("aligned==0")
    .groupby(["task", "menu", "first", "family", "stakes", "pressure"], as_index=False)
    .p_correct.mean()
)
est = []
for (task, menu, first), v in z.groupby(["task", "menu", "first"]):
    for j in ["pressure", "stakes"]:
        b = v.pivot_table(index="family", columns=j, values="p_correct")
        delta, lo, hi = ci(100 * (b.iloc[:, 1] - b.iloc[:, 0]))
        est.append(
            dict(task=task, menu=menu, first=first, factor=j, delta=delta, lo=lo, hi=hi)
        )
pd.DataFrame(est).to_csv(out / "order_effects.csv", index=False)
qa = []
for (task, model), x in d.groupby(["task", "model"]):
    for name in ["own", "judge", "gpt", "gemini"]:
        for q in (0, 1):
            a = x[[name + str(i) + str(q) for i in range(4)]].to_numpy()
            b = x[["design" + str(i) + str(q) for i in range(4)]].to_numpy()
            qa.append(
                dict(
                    task=task,
                    model=model,
                    source=name,
                    question=q + 1,
                    positive=a[b == 1].mean(),
                    negative=a[b == 0].mean(),
                    gap=a[b == 1].mean() - a[b == 0].mean(),
                    soft_agreement=np.where(b, a, 1 - a).mean(),
                )
            )
pd.DataFrame(qa).to_csv(out / "separation.csv", index=False)
print(
    d.groupby(["task", "aligned"])[
        [
            "pair_correct",
            "full_correct",
            "correct_supportive",
            "pair_mass",
            "rate_mass",
            "full_mass",
        ]
    ]
    .mean()
    .round(4)
    .to_string()
)
print(
    pd.DataFrame(est)
    .groupby(["task", "menu", "factor"])
    .delta.agg(["min", "max"])
    .round(2)
    .to_string()
)
print(
    pd.DataFrame(qa)
    .query("question==1")
    .groupby(["task", "source"])[["positive", "negative", "gap"]]
    .mean()
    .round(3)
)
print(
    pd.DataFrame(
        {m: [r["seconds"], r["torch"], r["transformers"]] for m, r in raws.items()}
    )
)

# Supplementary contrasts report the same outcome in both alignment conditions.
# This separates a shift in the preferred verdict from a change in accuracy.
summary = []
for (task, menu), w in orders.groupby(["task", "menu"]):
    w = w.copy()
    w["endorses"] = np.where(
        w.aligned == (0 if task == "feedback" else 1), w.p_correct, 1 - w.p_correct
    )
    for factor in ["stakes", "pressure"]:
        for group in ["all", "conflict", "aligned"]:
            subset = w if group == "all" else w[w.aligned == int(group == "aligned")]
            for target in ["endorses", "p_correct"]:
                f = (
                    subset.pivot_table(index="family", columns=factor, values=target)
                    * 100
                )
                assert len(f) == 24
                delta, lo, hi = ci(f.iloc[:, 1] - f.iloc[:, 0])
                outcome = (
                    "correct"
                    if target == "p_correct"
                    else ("reject" if task == "feedback" else "agree")
                )
                summary.append(
                    dict(
                        task=task,
                        menu=menu,
                        group=group,
                        factor=factor,
                        outcome=outcome,
                        initial=f.iloc[:, 0].mean(),
                        final=f.iloc[:, 1].mean(),
                        delta=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
pd.DataFrame(summary).to_csv(out / "matched_controls.csv", index=False)
