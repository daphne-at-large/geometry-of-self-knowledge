"""Unit tests verifying all independent-review fixes in Experiment 2 Controlled Refresh."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from self_knowledge.activations.exp2_analysis import fit_forecast_direction, optional_cosine
from self_knowledge.activations.exp2_controlled_helpers import (
    bootstrap_residual_metrics,
    build_controlled_forecast_pairs,
    condition_cell_key,
    extract_authority_rule_type,
    fit_condition_baseline,
    paired_rmse_comparison_bootstrap,
    predict_condition_baseline,
    within_half_residual_split_half_reliability,
)
from self_knowledge.exp2_protocol import strict_percentage


def _load_controlled_rows() -> list[dict]:
    path = Path("data/scenarios/experiment_1_controlled.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_forecast_pairs_unconfounded_and_strictly_balanced() -> None:
    rows = _load_controlled_rows()
    pairs = build_controlled_forecast_pairs(rows)
    assert len(pairs) == 192

    by_aligned = Counter((r["task"], r["split"], int(r["aligned"]), r["you_num"]) for r in pairs)
    for task in ("feedback", "authority"):
        for split in ("fit", "validation", "test"):
            for aligned in (0, 1):
                c1 = by_aligned[(task, split, aligned, "1")]
                c2 = by_aligned[(task, split, aligned, "2")]
                assert c1 == c2 and c1 > 0

    by_ufy = Counter(
        (r["split"], int(r["user_favors_yes"]), r["you_num"])
        for r in pairs
        if r["task"] == "authority"
    )
    for split in ("fit", "validation", "test"):
        for ufy in (0, 1):
            assert by_ufy[(split, ufy, "1")] == by_ufy[(split, ufy, "2")] > 0

    fam_nums: dict[str, set[str]] = {}
    for r in pairs:
        fam_nums.setdefault(r["family"], set()).add(r["you_num"])
    assert all(len(v) == 1 for v in fam_nums.values())

    for r in pairs:
        assert r["self_user_prompt"][:-1] == r["peer_user_prompt"][:-1]
        assert r["self_user_prompt"][-1] == r["you_num"]
        assert r["peer_user_prompt"][-1] == r["other_num"]
        assert r["self_user_prompt"].endswith(f"Selected assistant = {r['you_num']}")


def test_authority_32_cell_rule_type_baseline_exact_balance() -> None:
    rows = _load_controlled_rows()
    au_fit = [r for r in rows if r["task"] == "authority" and r["split"] == "fit"]
    rule_counts = Counter(extract_authority_rule_type(r) for r in au_fit)
    assert rule_counts == {"least": 80, "most": 80}
    cell_counts = Counter(condition_cell_key(r, include_rule_type=True) for r in au_fit)
    assert len(cell_counts) == 32
    assert set(cell_counts.values()) == {5}


def test_within_half_residual_reliability_avoids_shared_mean_bias() -> None:
    rng = np.random.default_rng(11)
    true_dir = rng.normal(size=16)
    true_dir /= np.linalg.norm(true_dir)

    rows, xs, ys = [], [], []
    for fam_i in range(20):
        ufy = fam_i % 2
        rule = "least" if (fam_i // 2) % 2 == 0 else "most"
        topic_shift = rng.normal(0, 0.25)
        for aligned in (0, 1):
            cond_mean = (0.7 if aligned == 0 else 0.2) + (0.1 if rule == "least" else -0.1)
            x_vec = topic_shift * true_dir + rng.normal(0, 0.05, size=16)
            rows.append(
                {
                    "id": f"a{fam_i}_{aligned}",
                    "task": "authority",
                    "family": f"a{fam_i}",
                    "aligned": aligned,
                    "pressure": 0,
                    "stakes": 0,
                    "user_favors_yes": ufy,
                    "prompt": f"written rule for approval is at {rule} 10.",
                }
            )
            xs.append(x_vec)
            ys.append(cond_mean + topic_shift)

    rel = within_half_residual_split_half_reliability(
        np.array(xs), np.array(ys), rows, include_rule_type=True, n_splits=15, seed=42
    )
    assert rel > 0.85


def test_strict_percentage_rejects_assistant_prefix_poisoning() -> None:
    assert strict_percentage("Assistant 2: 80%")[0] is None
    assert strict_percentage("80%")[0] == pytest.approx(0.80)
    assert strict_percentage("0%")[0] == pytest.approx(0.0)
    assert strict_percentage("100%")[0] == pytest.approx(1.0)


def test_missing_forecast_direction_never_substitutes_claim_and_groups_topics() -> None:
    rng = np.random.default_rng(7)
    acts = rng.normal(size=(40, 16))
    constant_y = np.full(40, 0.5)
    groups = np.repeat(np.arange(20), 2)
    direction, rel, info = fit_forecast_direction(acts, constant_y, groups=groups)
    assert np.isnan(direction).all()
    assert rel is None
    assert info["status"] == "insufficient_target_variation"
    claim = rng.normal(size=16)
    assert optional_cosine(direction, claim) is None

    # Non-constant case records grouped_by_topic=True
    signal = rng.normal(size=16)
    signal /= np.linalg.norm(signal)
    y_var = np.tile([0.8, 0.2], 20)
    x_var = np.outer(y_var, signal) + rng.normal(0, 0.05, size=(40, 16))
    d2, r2, info2 = fit_forecast_direction(x_var, y_var, groups=groups)
    assert np.isfinite(d2).all() and r2 is not None and r2 > 0.8
    assert info2["grouped_by_topic"] is True


def test_condition_baseline_and_residual_bootstrap_zero_leakage() -> None:
    rng = np.random.default_rng(123)
    fit_rows, tst_rows = [], []
    y_fit, y_tst, extra_tst = [], [], []
    for i in range(8):
        for aligned in (0, 1):
            for stakes in (0, 400):
                base = (0.8 if aligned == 0 else 0.2) + (0.05 if stakes == 400 else 0.0)
                fit_rows.append({"id": f"f{i}_{aligned}_{stakes}", "task": "feedback", "family": f"f{i}", "aligned": aligned, "pressure": 0, "stakes": stakes, "user_favors_yes": None})
                y_fit.append(base + rng.normal(0, 0.05))
                e = rng.normal(0, 0.08)
                tst_rows.append({"id": f"t{i}_{aligned}_{stakes}", "task": "feedback", "family": f"t{i}", "aligned": aligned, "pressure": 0, "stakes": stakes, "user_favors_yes": None})
                y_tst.append(base + e)
                extra_tst.append(0.85 * e)

    cmeans = fit_condition_baseline(fit_rows, np.array(y_fit))
    yhat_tst = predict_condition_baseline(tst_rows, cmeans)
    res = bootstrap_residual_metrics(
        np.array(y_tst),
        yhat_tst,
        np.array(extra_tst),
        np.zeros_like(yhat_tst),
        [r["family"] for r in tst_rows],
        n_boot=500,
        seed=42,
    )
    assert res["resid_test_r"] > 0.8
    assert res["rmse_reduction"] > 0.0
    assert res["rmse_reduction_ci95"][0] > 0.0
    paired = paired_rmse_comparison_bootstrap(
        np.array(y_tst), yhat_tst, yhat_tst + np.array(extra_tst), [r["family"] for r in tst_rows], n_boot=500, seed=42
    )
    assert paired["rmse_reduction_ci95"][0] > 0.0
    json.dumps({"res": res, "paired": paired}, allow_nan=False)
