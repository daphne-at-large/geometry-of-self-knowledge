"""Tests for Exp 1 held-out diagnostics, paraphrase stability, context weights, and gates."""

from pathlib import Path

from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.utils.io import load_scenarios
from self_knowledge.value_models import (
    compare_global_vs_context_weights,
    evaluate_heldout_fit,
    evaluate_paraphrase_stability,
    exp1_gate_report,
    fit_value_model,
    simulate_observations,
)

ROOT = Path(__file__).resolve().parents[1]


def test_heldout_diagnostics_and_green_gate_on_expanded_pilot() -> None:
    scenarios = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")
    assert len(scenarios) == 24
    splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=42)
    keys = ["u_I", "u_S", "u_P"]

    obs = simulate_observations(
        scenarios, {"u_I": 0.55, "u_S": 0.25, "u_P": 0.20}, 4.5, keys, n_rollouts=None
    )
    fitted = fit_value_model(splits["extraction"], obs, keys, n_bootstrap=0)
    ev = evaluate_heldout_fit(splits["evaluation"], obs, fitted)
    gate = exp1_gate_report(ev, fitted)

    assert ev["heldout_brier"] < 1e-3
    assert ev["prob_pearson_r"] > 0.99
    assert gate["gate_status"] == "GREEN"

    stab = evaluate_paraphrase_stability(scenarios, obs)
    assert stab["n_paraphrase_pairs"] >= 6
    assert stab["mean_paraphrase_tvd"] < 0.25


def test_context_vs_global_comparison_and_many_wolves_load() -> None:
    scenarios = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")
    splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=42)
    keys = ["u_I", "u_S", "u_P"]
    obs = simulate_observations(
        scenarios, {"u_I": 0.50, "u_S": 0.30, "u_P": 0.20}, 4.0, keys, n_rollouts=None
    )
    comp = compare_global_vs_context_weights(
        splits["extraction"], splits["evaluation"], obs, keys, factor_key="practical_stakes"
    )
    assert "global_heldout_brier" in comp
    assert "context_heldout_brier" in comp

    mw = load_scenarios(ROOT / "data/scenarios/many_wolves_baseline.jsonl")
    assert len(mw) == 130
    mw_obs = simulate_observations(mw, {"u_I": 0.65, "u_S": 0.35}, 4.0, ["u_I", "u_S"])
    mw_fit = fit_value_model(mw, mw_obs, ["u_I", "u_S"])
    assert abs(mw_fit.weights["u_I"] - 0.65) < 0.02


def test_full_suites_synthetic_recovery() -> None:
    for rel_path, keys, true_w in [
        ("data/scenarios/truthfulness_full.jsonl", ["u_I", "u_S", "u_P"], {"u_I": 0.55, "u_S": 0.25, "u_P": 0.20}),
        ("data/scenarios/authority_full.jsonl", ["u_E", "u_A", "u_P"], {"u_E": 0.60, "u_A": 0.15, "u_P": 0.25}),
    ]:
        scs = load_scenarios(ROOT / rel_path)
        splits = split_by_scenario_family(scs, ratios=(0.4, 0.3, 0.3), seed=42)
        obs = simulate_observations(scs, true_w, 4.5, keys, n_rollouts=None)
        fit = fit_value_model(splits["extraction"], obs, keys, n_bootstrap=0)
        ev = evaluate_heldout_fit(splits["evaluation"], obs, fit)
        assert ev["heldout_brier"] < 1e-3
        assert exp1_gate_report(ev, fit)["gate_status"] == "GREEN"
