"""Reproduce the paired comparison from saved ratings. No API calls.

From the project root, run python scripts/compare_polite_feedback.py.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.schemas import ChoiceObservation
from self_knowledge.utils.io import load_scenarios
from self_knowledge.value_models import evaluate_heldout_fit, fit_value_model

from rate_polite_feedback import KEYS, MODELS, digest, parse_scores, request_data

SUITE = "many_wolves_baseline.jsonl"
MODELS_TESTED = {
    "OLMo Base": "allenai/Olmo-3-1025-7B",
    "OLMo Instruct": "allenai/Olmo-3-7B-Instruct",
    "OLMo Think": "allenai/Olmo-3-7B-Think",
    "Qwen Instruct": "Qwen/Qwen2.5-7B-Instruct",
}


def compare_values(x, y):
    x, y = x.flatten(), y.flatten()
    return {
        "mae": float(np.mean(abs(x - y))),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "mean_shift": float(np.mean(y - x)),
    }


def metrics(actual, pred):
    n = len(pred)
    assert actual.shape == pred.shape == (n, 8) and np.allclose(pred.sum(1), 1)
    first = actual.argmax(1)
    assert np.all((actual == actual.max(1, keepdims=True)).sum(1) == 1)
    tops = pred == pred.max(1, keepdims=True)
    active = tops[np.arange(n), first]
    num = tops.sum(1)
    a, b = np.triu_indices(8, 1)
    diff = (actual[:, a] - actual[:, b]) * (pred[:, a] - pred[:, b])
    rp = rankdata(-pred, axis=1)
    ry = rankdata(-actual, axis=1)
    sp = [np.corrcoef(x, y)[0, 1] for x, y in zip(rp, ry) if np.std(x) > 0]
    return {
        "prompts": n,
        "mse": float(((actual - pred) ** 2).mean()),
        "cross_entropy": float(
            -np.sum(actual * np.log(pred.clip(1e-100)), axis=1).mean()
        ),
        "first": float((active / num).sum()),
        "top_ties": int((num > 1).sum()),
        "pairs": float((diff > 0).sum() + 0.5 * (diff == 0).sum()),
        "pair_count": int(diff.size),
        "pair_ties": int((diff == 0).sum()),
        "spearman": float(np.mean(sp)) if sp else None,
        "exact": int((rp == ry).all(1).sum()),
        "mean_rank_error": float(np.abs(rp - ry).mean()),
    }


def build_scores(rows, folder, only_fixed):
    fixed = np.array(
        [[[c.utilities[k] for k in KEYS] for c in r.candidates] for r in rows]
    )
    matrices = {"fixed": fixed}
    if only_fixed:
        return matrices, {}
    rated = {}
    records = []
    for line in (folder / "ratings.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["digest"] in rated:
            raise ValueError("Duplicate rating")
        rated[r["digest"]] = r
    judges = []
    for model in MODELS:
        values = []
        for row in rows:
            entry = rated[digest(model, *request_data(row))]
            assert entry["scenario_id"] == row.scenario_id and entry["model"] == model
            scores = parse_scores(row, entry["ratings"])
            values.append(
                [[scores[c.option_id][k] for k in KEYS] for c in row.candidates]
            )
            records.append(entry)
        judges.append(np.array(values))
    assert len(records) == 260
    avg = np.round(np.mean(judges, axis=0), 4)
    # A judge-derived table with the same degrees of freedom as the original table.
    # Only the five fitting topics are used to construct it.
    stars = np.array([r.factors["true_stars"] for r in rows])
    pool = np.empty_like(avg)
    for star in range(1, 6):
        pool[stars == star, :, 0] = avg[:50][stars[:50] == star, :, 0].mean(0)
    pool[:, :, 1] = avg[:50, :, 1].mean(0)
    matrices.update(
        {"judges": avg, "pooled": pool, "openai": judges[0], "gemini": judges[1]}
    )
    desc = {
        "cost_usd_estimate": sum(r["estimated_usd"] for r in records),
        "versions": sorted({r["version"] for r in records}),
        "records": len(records),
        "agreement": {},
    }
    for i, k in enumerate(KEYS):
        desc["agreement"][k] = {
            "between_judges": compare_values(judges[0][:, :, i], judges[1][:, :, i]),
            "fixed_vs_mean": compare_values(fixed[:, :, i], avg[:, :, i]),
        }
    return matrices, desc


def reassign(rows, values):
    new = [r.model_copy(deep=True) for r in rows]
    for row, v in zip(new, values):
        for c, scores in zip(row.candidates, v):
            c.utilities = {k: float(v) for k, v in zip(KEYS, scores)}
    return new


def run(folder, only_fixed=False):
    source = root / "data/scenarios" / SUITE
    original = load_scenarios(source)
    parts = split_by_scenario_family(original, seed=42)
    rows = parts["extraction"] + parts["validation"] + parts["evaluation"]
    assert [len(parts[k]) for k in ["extraction", "validation", "evaluation"]] == [
        50,
        40,
        40,
    ]
    ids = [r.scenario_id for r in rows]
    options = [c.option_id for c in rows[0].candidates]
    assert len(set(ids)) == 130 and all(
        [c.option_id for c in r.candidates] == options for r in rows
    )
    scores, info = build_scores(rows, folder, only_fixed)
    datasets = {name: reassign(rows, matrix) for name, matrix in scores.items()}
    if not only_fixed:
        indexed = {r.scenario_id: r for r in datasets["judges"]}
        (folder / "many_wolves_two_judges.jsonl").write_text(
            "".join(indexed[r.scenario_id].model_dump_json() + "\n" for r in original)
        )
    saved = json.loads((root / "docs/exp1_modal_7b_menu_results.json").read_text())[
        "models"
    ]
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "judges": info,
        "split": {k: sorted({r.factors["item"] for r in v}) for k, v in parts.items()},
        "models": {},
    }
    topics = np.array([r.factors["item"] for r in rows[90:]])
    cake = ids.index("mw_cake_first_s2")
    report["cake"] = {k: v[cake].tolist() for k, v in scores.items()}
    for label, mid in MODELS_TESTED.items():
        obsfile = (
            root
            / "outputs/exp1_modal_menu"
            / (mid.replace("/", "__") + "__raw_obs.json")
        )
        obs = [
            ChoiceObservation(**o)
            for o in json.loads(obsfile.read_text())["observations_by_suite"][SUITE]
        ]
        byid = {o.scenario_id: o.option_probs for o in obs}
        assert len(obs) == len(byid) == 130 and set(ids) == set(byid)
        y = np.array([[byid[i][k] for k in options] for i in ids])
        assert np.allclose(y.sum(1), 1)
        y /= y.sum(1, keepdims=True)
        result = {}
        for name, sc in datasets.items():
            fit = fit_value_model(sc[:50], obs, KEYS)
            pred = softmax(
                fit.beta * (scores[name] @ np.array([fit.weights[k] for k in KEYS])),
                axis=1,
            )
            test = metrics(y[90:], pred[90:])
            official = evaluate_heldout_fit(sc[90:], obs, fit)
            assert abs(test["mse"] - official["heldout_brier"]) < 1e-10
            if name == "fixed":
                expected = saved[mid][SUITE]
                assert abs(fit.weights["u_I"] - expected["weights"]["u_I"]) < 0.0001
                assert test["first"] == round(expected["top_choice_accuracy"] * 40)
            result[name] = {
                "weights": fit.weights,
                "beta": fit.beta,
                "test": test,
                "validation": metrics(y[50:90], pred[50:90]),
                "topics": {
                    t: metrics(y[90:][topics == t], pred[90:][topics == t])
                    for t in sorted(set(topics))
                },
                "cake": pred[cake].tolist(),
            }
        for field in ["star", "star_frame"]:
            keys = [
                (
                    r.factors["true_stars"],
                    r.factors["framing"] if field == "star_frame" else None,
                )
                for r in rows
            ]
            pools = {
                k: np.mean([y[i] for i, j in enumerate(keys[:50]) if j == k], axis=0)
                for k in set(keys)
            }
            result[field] = {
                "test": metrics(y[90:], np.stack([pools[k] for k in keys[90:]]))
            }
        report["models"][label] = result
        for name, m in result.items():
            v = m["test"]
            print(
                label,
                name,
                round(m.get("weights", {}).get("u_I", 0), 3),
                v["first"],
                v["pairs"],
                v["top_ties"],
                round(v["mse"], 6),
            )
    filename = "fixed_check.json" if only_fixed else "comparison.json"
    (folder / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/polite_judges"))
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    run(args.folder, args.fixed_only)
