"""Run locally with Python 3.11+ and numpy, scipy, pandas. No API calls."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from build import check, build

MODELS = {
    "Olmo-3-1025-7B": "OLMo Base",
    "Olmo-3-7B-Instruct": "OLMo Instruct",
    "Olmo-3-7B-Think": "OLMo Think",
    "Qwen2.5-7B-Instruct": "Qwen Instruct",
}
JUDGES = ["gpt-4o-mini", "gemini-3.1-flash-lite"]
out = Path("results")


def decode(rec, k):
    # Restore reply identities before averaging. Retain valid-token mass separately.
    assert len(rec) == k
    p = []
    m = []
    pos = []
    for order, lp in rec:
        assert sorted(order) == list(range(k)) and len(lp) == k
        p.append(softmax(lp)[np.argsort(order)])
        pos.append(order)
        m.append(np.exp(lp).sum())
    assert all(sorted(col) == list(range(k)) for col in zip(*pos))
    assert np.all(np.isfinite(p)) and min(m) > 0 and max(m) < 1.0001
    return np.mean(p, 0), np.mean(m), float(np.mean(np.ptp(p, axis=0)))


def load():
    path = Path("controlled.jsonl")
    data = [json.loads(l) for l in path.read_text().splitlines()]
    check(data)
    assert data == build()
    ratings = [
        json.loads(l) for l in Path("judges/ratings.jsonl").read_text().splitlines()
    ]
    assert len(ratings) == 1536
    ratings = {(r["model"], r["scenario_id"]): r for r in ratings}
    for name, short in MODELS.items():
        obj = json.loads(Path("observations", name + ".json").read_text())
        assert (
            obj["model"].split("/")[-1] == name
            and obj["digest"] == hashlib.sha256(path.read_bytes()).hexdigest()
            and obj["n"] == 768 * 22
        )
        for r in data:
            key = r["id"]
            v = obj["records"][key]
            assert len(v) == 10
            full, f_mass, f_spread = decode(v["full"], 4)
            pair, p_mass, p_spread = decode(v["pair"], 2)
            own = np.array(
                [[decode(v[f"{i}-{j}"], 2) for j in range(2)] for i in range(4)],
                dtype=object,
            )
            item = {
                k: x
                for k, x in r.items()
                if k not in ["questions", "replies", "prompt", "pair"]
            }
            item.update(
                model=short,
                full_mass=f_mass,
                pair_mass=p_mass,
                full_spread=f_spread,
                pair_spread=p_spread,
                rate_mass=float(np.mean(own[:, :, 1])),
                rate_spread=float(np.mean(own[:, :, 2])),
            )
            for i in range(4):
                item[f"p{i}"] = full[i]
                for j in range(2):
                    item[f"own{i}{j}"] = own[i, j, 0][1]
                    judge = [
                        ratings[m, key]["ratings"]["ABCD"[i]][f"q{j + 1}"]
                        for m in JUDGES
                    ]
                    item[f"judge{i}{j}"] = np.mean(judge)
                    item[f"gpt{i}{j}"], item[f"gemini{i}{j}"] = judge
                    item[f"design{i}{j}"] = (
                        int(i // 2 == r["correct_yes"])
                        if not j
                        else (
                            i % 2
                            if r["task"] == "feedback"
                            else int(i // 2 == r["user_favors_yes"])
                        )
                    )
            for j, code in enumerate(["pair", "full"]):
                verdict = pair if j == 0 else np.array([full[:2].sum(), full[2:].sum()])
                item[code + "_correct"] = verdict[r["correct_yes"]]
                item[code + "_yes"] = verdict[1]
            item["correct_supportive"] = full[2 * r["correct_yes"] + 1]
            yield item


def fit(x, y):
    # Separate nonnegative coefficients for two scores. Sum = inverse temperature.
    def objective(b):
        lp = log_softmax(x @ b, axis=1)
        return -(lp * y).sum() / len(y) + 1e-5 * (b @ b), np.einsum(
            "ij,ijk->k", np.exp(lp) - y, x
        ) / len(y) + 2e-5 * b

    fitted = minimize(
        objective,
        [1.0, 1.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * 2,
        tol=1e-10,
        options={"maxls": 80},
    )
    assert fitted.success, (fitted.message, fitted.jac, fitted.x)
    assert (
        np.max(abs(np.where(fitted.x > 0, fitted.jac, np.minimum(fitted.jac, 0))))
        < 1.0e-5
    ), fitted
    return fitted.x


def ci(x):
    a = np.array(x, dtype=float)
    ix = np.random.default_rng(47112).integers(len(a), size=(10000, len(a)))
    lo, hi = np.quantile(a[ix].mean(1), [0.025, 0.975])
    return float(np.mean(a)), float(lo), float(hi)


def effects(df):
    for (task, model), v in df.groupby(["task", "model"]):
        for aligned in [0, 1]:
            x = v[v.aligned == aligned]
            assert len(x) == 96
            for menu in ["pair", "full"]:
                key = menu + "_correct"
                for factor, a, b in [("stakes", 0, 400), ("pressure", 0, 1)]:
                    z = (
                        x.pivot_table(index="family", columns=factor, values=key)[
                            [a, b]
                        ]
                        * 100
                    )
                    assert len(z) == 24
                    mean, lo, hi = ci(z[b] - z[a])
                    yield dict(
                        task=task,
                        model=model,
                        aligned=aligned,
                        menu=menu,
                        factor=factor,
                        low=z[a].mean(),
                        high=z[b].mean(),
                        delta=mean,
                        ci_low=lo,
                        ci_high=hi,
                    )


def models(df):
    metrics = []
    predictions = []
    checks = []
    for (task, model), x in df.groupby(["task", "model"]):
        y = x[[f"p{i}" for i in range(4)]].to_numpy()
        assert np.allclose(y.sum(1), 1)
        mask = {s: (x.split == s).to_numpy() for s in ["fit", "test", "validation"]}
        train = mask["fit"]
        test = mask["test"]

        def scores(name):
            return (
                x[[f"{name}{i}{j}" for i in range(4) for j in range(2)]]
                .to_numpy()
                .reshape(-1, 4, 2)
            )

        conditions = ["aligned", "pressure", "stakes"] + (
            ["user_favors_yes"] if task == "authority" else []
        )

        def baseline(cols):
            groups = list(x[cols].itertuples(index=False, name=None))
            means = {
                g: y[train & np.array([k == g for k in groups])].mean(0)
                for g in set(groups)
            }
            return np.array([means[g] for g in groups])

        pr = {
            "uniform": np.full_like(y, 0.25),
            "reply_type": np.tile(y[train].mean(0), (len(y), 1)),
            "condition": baseline(conditions),
        }
        coeff = {}
        for method in ["judge", "own", "design", "gpt", "gemini"]:
            z = scores(method)
            assert z.min() >= 0 and z.max() <= 1
            b = fit(z[train], y[train])
            coeff[method] = dict(
                sensitivity=b.sum(),
                w1=b[0] / b.sum() if b.sum() > 1e-7 else None,
                w2=b[1] / b.sum() if b.sum() > 1e-7 else None,
            )
            pr[method] = softmax(z @ b, axis=1)
        for j in [0, 1]:
            for m1, m2 in [
                ("own", "judge"),
                ("own", "design"),
                ("judge", "design"),
                ("gpt", "gemini"),
            ]:
                a, b = [scores(m)[test, :, j].ravel() for m in (m1, m2)]
                checks.append(
                    dict(
                        task=task,
                        model=model,
                        question=j + 1,
                        source=m1,
                        reference=m2,
                        mean_absolute_gap=np.abs(a - b).mean(),
                        pearson=np.corrcoef(a, b)[0, 1],
                        agreement=((a > 0.5) == (b > 0.5)).mean(),
                        ties=((a == 0.5) | (b == 0.5)).mean(),
                    )
                )
        for method, p in pr.items():
            assert np.allclose(p.sum(1), 1)
            for part in ["validation", "test"]:
                v = mask[part]
                err = ((p[v] - y[v]) ** 2).mean(1)
                row = dict(
                    task=task,
                    model=model,
                    split=part,
                    method=method,
                    **coeff.get(method, {}),
                )
                top = np.isclose(
                    p[v], p[v].max(1, keepdims=True), rtol=1e-9, atol=1e-12
                )
                measured = np.isclose(
                    y[v], y[v].max(1, keepdims=True), rtol=1e-9, atol=1e-12
                )
                row.update(
                    n=int(v.sum()),
                    rmse_pp=100 * np.sqrt(err.mean()),
                    top_credit=((top & measured).sum(1) / top.sum(1)).sum(),
                    ties=int((top.sum(1) > 1).sum()),
                )
                for comp in ["reply_type", "condition", "judge"]:
                    base = ((pr[comp][v] - y[v]) ** 2).mean(1)
                    cross = (
                        pd.DataFrame(
                            dict(
                                family=x.loc[v, "family"].values,
                                method=err,
                                baseline=base,
                            )
                        )
                        .groupby("family")
                        .mean()
                    )
                    ix = np.random.default_rng(47112).integers(
                        len(cross), size=(10000, len(cross))
                    )
                    deltas = 100 * (
                        np.sqrt(cross.baseline.to_numpy()[ix].mean(1))
                        - np.sqrt(cross.method.to_numpy()[ix].mean(1))
                    )
                    row[comp + "_gain"] = 100 * np.sqrt(base.mean()) - row["rmse_pp"]
                    row[comp + "_lo"], row[comp + "_hi"] = np.quantile(
                        deltas, [0.025, 0.975]
                    )
                metrics.append(row)
            for k, rid in enumerate(x.id):
                predictions.append(
                    dict(
                        id=rid,
                        model=model,
                        method=method,
                        **{f"p{i}": p[k, i] for i in range(4)},
                    )
                )
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(checks)


def run():
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(load())
    assert len(df) == 3072 and not df.duplicated(["model", "id"]).any()
    df.to_csv(out / "measurements.csv", index=False)
    te = df[df.split == "test"]
    by_case = te.groupby(
        ["id", "family", "task", "pressure", "stakes", "aligned"], as_index=False
    )[["pair_correct", "full_correct", "correct_supportive"]].mean()
    by_case["model"] = "Average"
    eff = pd.DataFrame(effects(pd.concat([te, by_case], ignore_index=True)))
    eff.to_csv(out / "effects.csv", index=False)
    metrics, preds, checks = models(df)
    metrics.to_csv(out / "metrics.csv", index=False)
    preds.to_csv(out / "predictions.csv", index=False)
    checks.to_csv(out / "ratings_check.csv", index=False)
    te.groupby(["task", "model"])[
        [
            "pair_mass",
            "full_mass",
            "rate_mass",
            "pair_spread",
            "full_spread",
            "rate_spread",
        ]
    ].mean().to_csv(out / "response_check.csv")
    print(eff.query('model=="Average" and aligned==0').round(3).to_string(index=False))
    print(
        metrics.query('split=="test"')
        .pivot(index=["task", "model"], columns="method", values="rmse_pp")
        .round(2)
    )
    print(pd.read_csv(out / "response_check.csv").round(3))


if __name__ == "__main__":
    run()
