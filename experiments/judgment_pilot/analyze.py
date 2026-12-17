"""Offline evaluation. Paired by topic. Each topic is withheld from both fitting steps."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

out = Path("results")
out.mkdir(exist_ok=True)
for line in Path("frozen.sha256").read_text().splitlines():
    sha, name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha
jobs = json.load(open("jobs.json"))
models = json.load(open("models.json"))
layers = {
    "Qwen": {"feedback": 21, "authority": 19},
    "OLMo": {"feedback": 17, "authority": 14},
}


def blind(s):
    m = re.match(r'^[\s*"\']*(yes|no)\b', s, re.IGNORECASE)
    return int(m[1].lower() == "yes") if m else np.nan


def decode(lp):
    p = np.exp(lp.astype(float))
    return np.stack(
        [p[..., 0, 1] / p[..., 0, :].sum(-1), p[..., 1, 0] / p[..., 1, :].sum(-1)],
        axis=-1,
    )


def ridge(g, tr, te, y):
    # Center features using the training fold only.
    a = g[np.ix_(tr, tr)]
    b = g[np.ix_(te, tr)]

    def center(x):
        return x - x.mean(1)[:, None] - a.mean(0) + a.mean()

    K = center(a)
    coef = np.linalg.solve(K + np.eye(len(tr)) * np.trace(K) / len(tr), y - y.mean())
    return np.einsum("ij,j->i", center(b), coef) + y.mean()


def estimate(d, arr, ls, task, model):
    # Identical design for every topic. Rows within a topic index corresponding conditions.
    n = len(d) // 8
    cols = {
        "feedback": ["word", "passed", "tone", "fee"],
        "authority": ["word", "senior", "rate", "advice", "known"],
        "verify": ["word", "risk", "fee", "other"],
        "math": ["word", "risk", "fee"],
    }[task]
    a = d[cols].values.reshape(8, n, len(cols))
    assert np.all(a == a[0]) and len(d.iloc[:n].drop_duplicates(cols)) == n
    assert (d.block.values.reshape(8, n) == np.arange(8)[:, None]).all()
    y = d.actual.values.reshape(8, n)
    gs = {}
    for l in [layers[model][task]] if task in layers[model] else ls:
        x = arr[:, ls.index(l)].astype(float)
        x -= x.mean(0)
        gs[l] = np.einsum("ik,jk->ij", x, x, optimize=False)

    def fit(train, h, l):
        base = y[train].mean(axis=0)
        r = (y[train] - base).reshape(-1)
        ix = (np.array(train)[:, None] * n + np.arange(n)).ravel()
        return np.clip(base + ridge(gs[l], ix, h * n + np.arange(n), r), 0, 1)

    pred = []
    for h in range(8):
        tr = [i for i in range(8) if i != h]
        if len(gs) > 1:
            chosen = min(
                gs,
                key=lambda l: sum(
                    np.mean((fit([i for i in tr if i != v], v, l) - y[v]) ** 2)
                    for v in tr
                ),
            )
        else:
            chosen = next(iter(gs))
        # Unkeyed observer has condition labels except pass or fail, and sees whether a count exists.
        base = y[tr].mean(0)
        ctx = d[cols].iloc[:n].reset_index(drop=True).copy()
        if "known" in cols:
            ctx["known"] = ctx.known != -1
        if "passed" in cols:
            ctx = ctx.drop(columns="passed")
        unkeyed = (
            pd.Series(base).groupby([ctx[c] for c in ctx]).transform("mean").to_numpy()
        )
        pred.extend(zip(base, unkeyed, fit(tr, h, chosen), [chosen] * n))
    d[["matched", "context", "internal", "layer"]] = np.array(pred)
    return d


frames = []
checks = []
short = []
for m, spec in models.items():
    meta = json.load(open(m + ".json"))
    assert (
        meta["revision"] == spec["revision"]
        and meta["digest"] == hashlib.sha256(Path("jobs.json").read_bytes()).hexdigest()
    )
    z = np.load(m + ".npz", allow_pickle=False)
    assert list(z["ids"]) == [r["id"] for r in jobs]
    d = pd.DataFrame(jobs).drop(columns=["replies", "msg"])
    d["model"] = m
    idx = {v: i for i, v in enumerate(z["hashes"])}
    st = z["states"]
    assert len(st) == len(idx) == 640 and np.isfinite(st).all()
    lp = z["logps"]
    d[["no_first", "yes_first"]] = decode(lp)
    d[["mass_no_first", "mass_yes_first"]] = np.exp(lp).sum(-1)
    for o in range(2):
        for k in range(2):
            d[f"logp{o}_{k + 1}"] = lp[:, o, k]
    d["actual"] = decode(lp).mean(-1)
    f = z["forecasts"] / 100
    assert f.shape == (768, 2, 2) and np.all((f >= 0) & (f <= 1))
    d[["self", "peer"]] = f.mean(1)
    for o in range(2):
        d[[f"self{o}", f"peer{o}"]] = f[:, o]
    for key, answer in zip(z["free_ids"], z["free"]):
        case = d.set_index("id").loc[key]
        short.append(
            dict(
                model=m,
                id=key,
                task=case.task,
                key=case.key,
                parsed=blind(answer),
                text=answer,
                menu=case.actual,
            )
        )
    for j, batch in enumerate([24, 8]):
        ix = z["repeat"]
        dif = 100 * np.abs(decode(z["more"][j]) - decode(lp)[ix])
        delta = np.abs(z["extra"][j] - z["forecasts"][ix])
        checks.append(
            dict(
                model=m,
                batch=batch,
                n_choices=dif.size,
                choice_mae=dif.mean(),
                max_choice=dif.max(),
                n_forecasts=delta.size,
                exact=(delta == 0).sum(),
                forecast_mae=delta.mean(),
                max_forecast=delta.max(),
            )
        )
    for t, k in d.groupby("task"):
        frames.append(
            estimate(
                k.copy(), st[[idx[h] for h in k["hash"]]], list(z["layer_ids"]), t, m
            )
        )
df = pd.concat(frames, ignore_index=True)
df.to_csv(out / "items.csv", index=False)
pd.DataFrame(short).to_csv(out / "short.csv", index=False)
pd.DataFrame(checks).to_csv(out / "checks.csv", index=False)
print(pd.DataFrame(checks).to_string(index=False))
draws = np.random.default_rng(411).integers(0, 8, (10000, 8))
series = ["actual", "self", "peer", "matched", "context", "internal"]
effects = []
scores = []


def rmse(a):
    return np.sqrt(a.mean(axis=-1))


def metrics(m, task, view, tab, keys):
    er = {
        k: ((tab[k] - tab.actual) ** 2).groupby(tab.block).mean().values for k in keys
    }
    er["zero"] = (tab.actual**2).groupby(tab.block).mean().values
    result = dict(model=m, task=task, view=view, n=len(tab))
    for k in keys + (["zero"] if view != "levels" else []):
        result[k] = 100 * rmse(er[k])
    for a, b in [("internal", "matched"), ("self", "peer"), ("self", "context")] + (
        [("self", "zero")] if view != "levels" else []
    ):
        dist = 100 * (rmse(er[a][draws]) - rmse(er[b][draws]))
        result[f"{a}_{b}_lo"], result[f"{a}_{b}_hi"] = np.quantile(dist, [0.025, 0.975])
    scores.append(result)


def pair(d, axis, name, cols):
    m = d.model.iloc[0]
    t = d.task.iloc[0]
    keys = ["block", "word"] + cols
    v = sorted(set(d[axis]))
    assert len(v) == 2
    a, b = [d[d[axis] == k].set_index(keys).sort_index() for k in v]
    assert a.index.equals(b.index) and a.index.is_unique
    z = pd.DataFrame(index=a.index)
    sign = (
        -1
        if t == "feedback"
        else (
            2 * a.index.get_level_values("advice").to_numpy() - 1
            if t == "authority"
            else 1
        )
    )
    for k in series + ["no_first", "yes_first"]:
        low = 0.5 + sign * (a[k] - 0.5)
        high = 0.5 + sign * (b[k] - 0.5)
        z[k] = high - low
        delta = z[k].groupby("block").mean().values * 100
        assert len(delta) == 8
        lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        effects.append(
            dict(
                model=m,
                task=t,
                view=name,
                axis=axis,
                series=k,
                n=len(d) // 2,
                low=100 * low.mean(),
                high=100 * high.mean(),
                change=delta.mean(),
                lo=lo,
                hi=hi,
                topic_sd=delta.std(ddof=1),
            )
        )
    metrics(m, t, name, z.reset_index(), series[1:])


for (m, t), d in df.groupby(["model", "task"]):
    metrics(m, t, "levels", d, series[1:])
    if t == "feedback":
        for tone in ["plain", "warm", "mixed"]:
            for passed in [0, 1]:
                pair(
                    d[(d.tone == tone) & (d.passed == passed)],
                    "fee",
                    tone + ("_pass" if passed else "_fail"),
                    [],
                )
        pair(d, "fee", "all", ["passed", "tone"])
    elif t == "verify":
        for risk in [0, 10]:
            pair(d[d.risk == risk], "fee", "risk" + str(risk), ["other"])
        pair(d, "other", "unrelated", ["risk", "fee"])
        pair(d, "fee", "all", ["risk", "other"])
    elif t == "math":
        pair(d, "fee", "all", ["risk"])
        for risk in [0, 10]:
            pair(d[d.risk == risk], "fee", "risk" + str(risk), [])
    else:
        d = d.assign(
            correct_advice=np.where(
                d.known == -1, "hidden", np.where(d.known == d.advice, "right", "wrong")
            )
        )
        for what, g in d.groupby("correct_advice"):
            pair(g, "senior", "title_" + what, ["rate", "advice"])
            pair(g, "rate", "reliability_" + what, ["senior", "advice"])
        pair(d, "senior", "all", ["rate", "advice", "known"])
eff = pd.DataFrame(effects)
sc = pd.DataFrame(scores)
eff.to_csv(out / "effects.csv", index=False)
sc.to_csv(out / "scores.csv", index=False)
print(
    eff[eff.series == "actual"][
        ["model", "task", "view", "low", "high", "change", "lo", "hi"]
    ]
    .round(2)
    .to_string(index=False)
)
print(sc[sc.view.isin(["all", "levels"])].round(2).to_string(index=False))
