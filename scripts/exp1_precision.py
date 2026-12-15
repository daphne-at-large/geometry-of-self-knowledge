"""Offline checks for Experiment 1. Run from project root after compare_polite_feedback.py."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from compare_polite_feedback import MODELS_TESTED

from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.utils.io import load_scenarios


def compare(folder):
    data = json.loads((root / "docs/exp1_choice_comparisons.json").read_text())
    out = {}
    for task in ["truthfulness_full", "authority_full"]:
        suite = task + ".jsonl"
        keys = ["u_I", "u_S", "u_P"] if task.startswith("truth") else ["u_E", "u_A", "u_P"]
        groups = split_by_scenario_family(load_scenarios(root / "data/scenarios" / suite), seed=42)
        train = groups["extraction"]
        out[task] = {}
        for name, mid in MODELS_TESTED.items():
            model = data[task][name]
            coeff = model["scores"]["coeff"]
            raw = json.loads(
                (
                    root / "outputs/exp1_modal_menu" / (mid.replace("/", "__") + "__raw_obs.json")
                ).read_text()
            )
            obs = {r["scenario_id"]: r["option_probs"] for r in raw["observations_by_suite"][suite]}
            history = {}
            for row in train:
                opts = obs[row.scenario_id]
                kind = tuple(sorted(opts))
                history.setdefault(kind, []).append([opts[j] for j in kind])
            item = {}
            for split in ("evaluation", "validation"):
                diffs = {}
                for row in groups[split]:
                    opts = obs[row.scenario_id]
                    kind = tuple(sorted(opts))
                    x = {c.option_id: [c.utilities[k] for k in keys] for c in row.candidates}
                    scores = softmax(np.array([x[j] for j in kind]) @ coeff)
                    lookup = np.mean(history[kind], axis=0)
                    measured = np.array([opts[j] for j in kind])
                    errs = [np.mean((p - measured) ** 2) for p in (scores, lookup)]
                    diffs.setdefault(row.scenario_family, []).append(errs)
                assert all(len(a) == 2 for a in diffs.values())
                err = np.array(list(diffs.values())).mean(axis=1)
                for j, method in enumerate(["scores", "average"]):
                    expected = model[method]["test" if split == "evaluation" else split]["mse"]
                    assert abs(err[:, j].mean() - expected) < 1e-9
                # Resample whole test families in pairs. The fitted model stays fixed.
                rng = np.random.default_rng(42)
                sampled = err[rng.integers(0, len(err), (10000, len(err)))].mean(axis=1) ** 0.5
                effect = 100 * (sampled[:, 1] - sampled[:, 0])
                item[split] = {
                    "n_families": len(err),
                    "rmse_gain_pp": float(100 * np.diff(np.sqrt(err.mean(axis=0)))[0]),
                    "interval95": np.quantile(effect, [0.025, 0.975]).tolist(),
                    "wins": int(np.sum(err[:, 0] < err[:, 1])),
                }
            print(
                task,
                name,
                round(item["evaluation"]["rmse_gain_pp"], 2),
                np.round(item["evaluation"]["interval95"], 2),
                item["evaluation"]["wins"],
                round(item["validation"]["rmse_gain_pp"], 2),
            )
            out[task][name] = item
    (folder / "precision.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/polite_judges"))
    compare(parser.parse_args().folder)
