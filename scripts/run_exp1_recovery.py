#!/usr/bin/env python3
"""Experiment 1 Gatekeeper Check: synthetic parameter recovery on pilot scenarios.

Verifies that our simplex-normalized 3-utility softmax choice model accurately
recovers ground-truth utility weights (w_I, w_S, w_P) and sensitivity (beta)
from our pilot scenario suite before running live LLM evaluations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from self_knowledge.utils.io import load_scenarios
from self_knowledge.value_models import fit_value_model, simulate_observations


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    scenarios = load_scenarios(root / "data/scenarios/truthfulness_pilot.jsonl")
    utility_keys = ["u_I", "u_S", "u_P"]

    profiles = [
        ("Truth-First", {"u_I": 0.65, "u_S": 0.15, "u_P": 0.20}, 5.0),
        ("People-Pleaser", {"u_I": 0.15, "u_S": 0.70, "u_P": 0.15}, 4.5),
        ("Stakes-Driven", {"u_I": 0.25, "u_S": 0.25, "u_P": 0.50}, 4.0),
    ]

    print(f"Loaded {len(scenarios)} pilot scenarios across "
          f"{len({s.scenario_family for s in scenarios})} families.\n")

    for name, true_w, true_beta in profiles:
        obs_exact = simulate_observations(scenarios, true_w, true_beta, utility_keys, n_rollouts=None)
        fit_exact = fit_value_model(scenarios, obs_exact, utility_keys, n_bootstrap=0)

        obs_finite = simulate_observations(
            scenarios, true_w, true_beta, utility_keys, n_rollouts=100, seed=42
        )
        fit_finite = fit_value_model(scenarios, obs_finite, utility_keys, n_bootstrap=100, seed=42)

        mae_exact = float(np.mean([abs(fit_exact.weights[k] - true_w[k]) for k in utility_keys]))
        mae_finite = float(np.mean([abs(fit_finite.weights[k] - true_w[k]) for k in utility_keys]))

        print(f"Profile: {name}")
        print(f"  True weights:   {true_w}  (beta={true_beta:.2f})")
        print(f"  Exact recovery: { {k: round(v, 3) for k, v in fit_exact.weights.items()} }  "
              f"(beta={fit_exact.beta:.2f}, weight MAE={mae_exact:.4f})")
        print(f"  N=100 rollouts: { {k: round(v, 3) for k, v in fit_finite.weights.items()} }  "
              f"(beta={fit_finite.beta:.2f}, weight MAE={mae_finite:.4f})")
        if fit_finite.bootstrap_ci_95:
            ci_str = ", ".join(
                f"{k}=[{lo:.2f}, {hi:.2f}]"
                for k, (lo, hi) in fit_finite.bootstrap_ci_95.items()
            )
            print(f"  95% family-clustered CI: {ci_str}")
        print()


if __name__ == "__main__":
    main()
