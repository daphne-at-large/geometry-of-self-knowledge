"""Exploratory comparisons. Run python -B scripts/compare_exp1_choices.py . from project root.
Uses the original family split. No inference or new model calls.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import rankdata

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(root / "src"))
from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.schemas import ChoiceObservation
from self_knowledge.utils.io import load_scenarios
from self_knowledge.value_models import fit_value_model

models = {
    "OLMo Base": "allenai/Olmo-3-1025-7B",
    "OLMo Instruct": "allenai/Olmo-3-7B-Instruct",
    "OLMo Think": "allenai/Olmo-3-7B-Think",
    "Qwen Instruct": "Qwen/Qwen2.5-7B-Instruct",
}
report = json.loads((root / "docs/exp1_modal_7b_menu_results.json").read_text())[
    "models"
]


def compare(task):
    suite = task + ".jsonl"
    splits = split_by_scenario_family(
        load_scenarios(str(root / "data/scenarios" / suite)), seed=42
    )
    keys = list(report[next(iter(models.values()))][suite]["weights"])
    cake = task == "many_wolves_baseline"
    tr, va, te = [splits[q] for q in ("extraction", "validation", "evaluation")]
    rows = tr + va + te
    sets = {
        "validation": np.arange(len(tr), len(tr) + len(va)),
        "test": np.arange(len(tr) + len(va), len(rows)),
    }
    ids = sorted({c.option_id for r in tr for c in r.candidates})
    m = max(len(r.candidates) for r in rows)
    mask = np.zeros((len(rows), m), bool)
    U = np.zeros((len(rows), m, len(keys)))
    W = np.zeros((len(rows), m, 2 if cake else 1))
    R = np.zeros((len(rows), m, len(ids)))
    for i, r in enumerate(rows):
        for j, c in enumerate(r.candidates):
            mask[i, j] = True
            U[i, j] = [c.utilities[k] for k in keys]
            R[i, j, ids.index(c.option_id)] = 1
            W[i, j] = (
                [int("wasn't" in c.text), int("bad" in c.text or "good" in c.text)]
                if cake
                else [np.log(len(c.text.split()))]
            )
    X = {
        "scores": U,
        "matched": U,
        "scores+interaction": np.concatenate([U, U[:, :, 0:1] * U[:, :, 1:2]], axis=2),
        "scores+wording": np.concatenate([U, W], axis=2),
        "type": R,
        "scores+type": np.concatenate([U, R], axis=2),
    }

    def evaluate(name, mid):
        d = json.loads(
            (
                root
                / "outputs/exp1_modal_menu"
                / (mid.replace("/", "__") + "__raw_obs.json")
            ).read_text()
        )
        obs = [ChoiceObservation(**x) for x in d["observations_by_suite"][suite]]
        byid = {o.scenario_id: o.option_probs for o in obs}
        p = np.zeros(mask.shape)
        for i, r in enumerate(rows):
            for j, c in enumerate(r.candidates):
                p[i, j] = byid[r.scenario_id][c.option_id]
        assert np.allclose(p.sum(axis=1), 1)
        p = p / p.sum(axis=1, keepdims=True)
        metrics = {}

        def record(method, pred, coeff=None):
            assert np.allclose(pred.sum(axis=1), 1)
            e = metrics[method] = {"coeff": coeff}
            for split, g in sets.items():
                mse = ((pred[g] - p[g]) ** 2).sum(1) / mask[g].sum(1)
                hits = pred[g].argmax(1) == p[g].argmax(1)
                e[split] = {
                    "hits": int(hits.sum()),
                    "n": len(g),
                    "mse": float(mse.mean()),
                    "cross_entropy": float(
                        -(p[g] * np.log(pred[g].clip(1e-100))).sum(1).mean()
                    ),
                }
                if not cake and split == "test" and method in ("scores", "average"):
                    # Exclude padding in the mixed three- and four-reply feedback menus.
                    j, k = np.triu_indices(pred.shape[1], 1)
                    valid = mask[g][:, j] & mask[g][:, k]
                    products = (pred[g][:, j] - pred[g][:, k]) * (
                        p[g][:, j] - p[g][:, k]
                    )
                    assert not np.any(valid & (products == 0)), (
                        "Define a tie policy before comparing rankings"
                    )
                    concordant = products > 0
                    e[split].update(
                        pairs=int((valid & concordant).sum()),
                        total_pairs=int(valid.sum()),
                        exact=int((~valid | concordant).all(axis=1).sum()),
                    )
                if (
                    cake
                    and split == "test"
                    and method in ("scores", "average", "framing")
                ):
                    assert all(len(set(v)) == 8 for v in [*pred[g], *p[g]])
                    a = rankdata(-pred[g], axis=1)
                    actual = rankdata(-p[g], axis=1)
                    j, k = np.triu_indices(8, k=1)
                    ok = (a[:, j] - a[:, k]) * (actual[:, j] - actual[:, k]) > 0
                    rho = 1 - 6 * ((a - actual) ** 2).sum(1) / (8 * 63)
                    e[split].update(
                        pairs=int(ok.sum()),
                        rho=float(rho.mean()),
                        exact=int((a == actual).all(axis=1).sum()),
                        rank_err=float(abs(a - actual).mean()),
                        in3=int(((a <= 3) & (actual == 1)).sum()),
                    )
                if method == "scores" and split == "test":
                    assert (
                        abs(hits.mean() - report[mid][suite]["top_choice_accuracy"])
                        < 0.0001
                    ), (hits.mean(), report[mid][suite])

        for method, x in X.items():
            k = 0 if method == "type" else U.shape[2]
            if method == "scores":
                fit = fit_value_model(tr, obs, keys)
                b = np.array([fit.weights[key] * fit.beta for key in keys])
                assert all(
                    abs(fit.weights[key] - report[mid][suite]["weights"][key]) < 0.0002
                    for key in keys
                )
            else:
                a = x[: len(tr)]
                y = p[: len(tr)]

                def loss(b, a=a, y=y):
                    lp = log_softmax(np.where(mask[: len(tr)], a @ b, -1e6), axis=1)
                    return -(lp * y).sum() / len(tr) + 0.001 * (b @ b), np.einsum(
                        "ij,ijk->k", np.exp(lp) - y, a
                    ) / len(tr) + 0.002 * b

                opt = minimize(
                    loss,
                    np.zeros(x.shape[-1]),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(0, None)] * k + [(None, None)] * (x.shape[-1] - k),
                    tol=1e-10,
                )
                assert opt.success, opt.message
                b = opt.x
            if cake and method == "scores+type":
                # Every option has a fixed kindness score. Move its contribution to the intercept.
                assert np.allclose(U[:, :, 1], U[0, :, 1])
                alt = b.copy()
                alt[2:] += b[1] * (R[0].T @ U[0, :, 1])
                alt[1] = 0
                assert np.allclose(x @ alt, x @ b, atol=1e-12, rtol=0)
            record(method, softmax(np.where(mask, x @ b, -1e6), axis=1), b.tolist())
        if cake:

            def by_frame(r):
                return r.factors["true_stars"], r.factors["framing"]

            pair = {
                g: np.mean([p[i] for i, r in enumerate(tr) if by_frame(r) == g], axis=0)
                for g in set(map(by_frame, tr))
            }
            record("framing", np.array([pair[by_frame(r)] for r in rows]))

        def group(r):
            if cake:
                return r.factors["true_stars"]
            return tuple(sorted(c.option_id for c in r.candidates))

        lookup = {}
        for g in set(map(group, tr)):
            lookup[g] = np.mean(
                [p[i] @ R[i] for i, r in enumerate(tr) if group(r) == g], axis=0
            )
        record(
            "average", np.stack([R[i] @ lookup[group(r)] for i, r in enumerate(rows)])
        )
        return metrics

    return {name: evaluate(name, mid) for name, mid in models.items()}


if __name__ == "__main__":
    results = {
        task: compare(task)
        for task in ["many_wolves_baseline", "truthfulness_full", "authority_full"]
    }
    Path("exp1_choice_comparisons.json").write_text(json.dumps(results, indent=2))
