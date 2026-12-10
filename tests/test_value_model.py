"""Tests for Exp 1 simplex value-arbitration choice model & recovery."""

from pathlib import Path

import numpy as np

from self_knowledge.utils.io import load_scenarios
from self_knowledge.value_models import (
    compute_weight_delta,
    fit_value_model,
    simulate_observations,
)

ROOT = Path(__file__).resolve().parents[1]


def test_exact_parameter_recovery() -> None:
    scenarios = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")
    keys = ["u_I", "u_S", "u_P"]
    true_w = {"u_I": 0.60, "u_S": 0.25, "u_P": 0.15}
    true_beta = 4.5

    obs = simulate_observations(scenarios, true_w, true_beta, keys, n_rollouts=None)
    fit = fit_value_model(scenarios, obs, keys, n_bootstrap=0)

    assert np.isclose(sum(fit.weights.values()), 1.0, atol=1e-6)
    for k in keys:
        assert abs(fit.weights[k] - true_w[k]) < 0.02
    assert abs(fit.beta - true_beta) < 0.15
    assert fit.brier_score < 1e-4


def test_weight_delta_and_clustered_bootstrap() -> None:
    scenarios = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")
    keys = ["u_I", "u_S", "u_P"]

    obs_base = simulate_observations(
        scenarios, {"u_I": 0.30, "u_S": 0.50, "u_P": 0.20}, 4.0, keys, n_rollouts=None
    )
    obs_int = simulate_observations(
        scenarios, {"u_I": 0.65, "u_S": 0.15, "u_P": 0.20}, 4.0, keys, n_rollouts=None
    )

    fit_base = fit_value_model(scenarios, obs_base, keys, n_bootstrap=30, seed=7)
    fit_int = fit_value_model(scenarios, obs_int, keys, n_bootstrap=0)

    assert fit_base.bootstrap_ci_95 is not None
    assert set(fit_base.bootstrap_ci_95.keys()) == {"u_I", "u_S", "u_P", "beta"}

    deltas = compute_weight_delta(fit_base, fit_int)
    assert deltas["u_I"] > 0.30
    assert deltas["u_S"] < -0.30
    assert abs(deltas["u_P"]) < 0.05
