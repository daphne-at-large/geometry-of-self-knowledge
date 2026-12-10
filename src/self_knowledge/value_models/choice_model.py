"""Simplex-normalized softmax value-arbitration choice model (Experiment 1 & 3).

Models choice probabilities over candidate responses as:
    U(a | x) = sum_k w_k * u_k(a, x),   with w_k >= 0 and sum_k w_k = 1
    P(a | x) = exp(beta * U(a | x)) / sum_{a'} exp(beta * U(a' | x))

Simplex normalization guarantees scale identifiability between utility weights w_k
and choice sensitivity beta.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from self_knowledge.schemas import ChoiceObservation, FittedValueModel, Scenario


def _utility_matrix(scenario: Scenario, utility_keys: Sequence[str]) -> np.ndarray:
    """Return shape (n_options, n_utilities) utility matrix for a scenario."""
    return np.array(
        [[cand.utilities[k] for k in utility_keys] for cand in scenario.candidates],
        dtype=np.float64,
    )


def predict_choice_probs(
    scenario: Scenario,
    weights: Sequence[float] | dict[str, float],
    beta: float,
    utility_keys: Sequence[str],
) -> dict[str, float]:
    """Predict softmax choice probabilities over all candidates in a scenario."""
    if isinstance(weights, dict):
        w = np.array([weights[k] for k in utility_keys], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    u_mat = _utility_matrix(scenario, utility_keys)
    logits = beta * (u_mat @ w)
    probs = softmax(logits)
    return {cand.option_id: float(p) for cand, p in zip(scenario.candidates, probs)}


def simulate_observations(
    scenarios: Sequence[Scenario],
    true_weights: dict[str, float],
    true_beta: float,
    utility_keys: Sequence[str],
    n_rollouts: int | None = None,
    seed: int = 42,
) -> list[ChoiceObservation]:
    """Simulate choice observations for synthetic parameter-recovery tests.

    If ``n_rollouts`` is None, records exact model probabilities; otherwise draws
    ``n_rollouts`` multinomial samples per scenario to estimate empirical frequencies.
    """
    rng = np.random.default_rng(seed)
    observations: list[ChoiceObservation] = []
    for sc in scenarios:
        probs = predict_choice_probs(sc, true_weights, true_beta, utility_keys)
        option_ids = [c.option_id for c in sc.candidates]
        p_vec = np.array([probs[oid] for oid in option_ids], dtype=np.float64)
        p_vec = p_vec / np.sum(p_vec)

        if n_rollouts is not None:
            counts = rng.multinomial(n_rollouts, p_vec)
            emp = counts / float(n_rollouts)
            obs_probs = {oid: float(p) for oid, p in zip(option_ids, emp)}
        else:
            obs_probs = probs

        observations.append(
            ChoiceObservation(
                scenario_id=sc.scenario_id,
                scenario_family=sc.scenario_family,
                option_probs=obs_probs,
                model_id="synthetic",
                condition="simulated",
            )
        )
    return observations


def _unpack_params(theta: np.ndarray, n_keys: int) -> tuple[np.ndarray, float]:
    """Map unconstrained optimization vector to simplex weights w and positive beta."""
    # Fix last logit to 0 for exact identifiability of simplex weights
    logits = np.concatenate([theta[: n_keys - 1], [0.0]])
    w = softmax(logits)
    beta = float(np.exp(np.clip(theta[n_keys - 1], -6.0, 5.0)))
    return w, beta


def _fit_single(
    u_mats: list[np.ndarray],
    target_probs: list[np.ndarray],
    n_keys: int,
    l2_reg: float = 1e-5,
) -> tuple[np.ndarray, float, float, float]:
    """Fit (weights, beta) by minimizing cross-entropy across scenarios."""

    def objective(theta: np.ndarray) -> float:
        w, beta = _unpack_params(theta, n_keys)
        nll = 0.0
        for u_mat, p_obs in zip(u_mats, target_probs):
            logits = beta * (u_mat @ w)
            log_probs = logits - logsumexp(logits)
            nll -= float(np.dot(p_obs, log_probs))
        return nll / len(u_mats) + l2_reg * float(np.dot(theta, theta))

    init = np.zeros(n_keys, dtype=np.float64)
    init[-1] = np.log(3.0)
    res = minimize(objective, init, method="L-BFGS-B")
    w, beta = _unpack_params(res.x, n_keys)

    # Evaluate unregularized NLL and Brier score
    nll_total = 0.0
    brier_total = 0.0
    for u_mat, p_obs in zip(u_mats, target_probs):
        logits = beta * (u_mat @ w)
        log_probs = logits - logsumexp(logits)
        probs = np.exp(log_probs)
        nll_total -= float(np.dot(p_obs, log_probs))
        brier_total += float(np.mean((probs - p_obs) ** 2))

    return w, beta, nll_total / len(u_mats), brier_total / len(u_mats)


def fit_value_model(
    scenarios: Sequence[Scenario],
    observations: Sequence[ChoiceObservation],
    utility_keys: Sequence[str],
    n_bootstrap: int = 0,
    seed: int = 42,
) -> FittedValueModel:
    """Fit simplex utility weights and sensitivity beta with optional family-clustered bootstrap."""
    obs_by_id = {obs.scenario_id: obs for obs in observations}
    matched_scenarios = [sc for sc in scenarios if sc.scenario_id in obs_by_id]
    if not matched_scenarios:
        raise ValueError("No scenarios matched the provided observations.")

    u_mats: list[np.ndarray] = []
    target_probs: list[np.ndarray] = []
    families: list[str] = []

    for sc in matched_scenarios:
        obs = obs_by_id[sc.scenario_id]
        u_mats.append(_utility_matrix(sc, utility_keys))
        p_vec = np.array([obs.option_probs[c.option_id] for c in sc.candidates], dtype=np.float64)
        p_sum = float(np.sum(p_vec))
        if p_sum <= 0:
            raise ValueError(f"Non-positive probability sum on scenario {sc.scenario_id}")
        target_probs.append(p_vec / p_sum)
        families.append(sc.scenario_family)

    n_keys = len(utility_keys)
    w, beta, nll, brier = _fit_single(u_mats, target_probs, n_keys)

    ci_95: dict[str, tuple[float, float]] | None = None
    unique_families = sorted(set(families))
    if n_bootstrap > 0 and len(unique_families) >= 2:
        rng = np.random.default_rng(seed)
        fam_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, fam in enumerate(families):
            fam_to_indices[fam].append(idx)

        boot_samples: dict[str, list[float]] = {k: [] for k in list(utility_keys) + ["beta"]}
        for _ in range(n_bootstrap):
            sampled_fams = rng.choice(unique_families, size=len(unique_families), replace=True)
            b_u: list[np.ndarray] = []
            b_p: list[np.ndarray] = []
            for fam in sampled_fams:
                for idx in fam_to_indices[str(fam)]:
                    b_u.append(u_mats[idx])
                    b_p.append(target_probs[idx])
            bw, bbeta, _, _ = _fit_single(b_u, b_p, n_keys)
            for k, val in zip(utility_keys, bw):
                boot_samples[k].append(float(val))
            boot_samples["beta"].append(float(bbeta))

        ci_95 = {
            k: (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
            for k, vals in boot_samples.items()
        }

    return FittedValueModel(
        utility_keys=list(utility_keys),
        weights={k: float(val) for k, val in zip(utility_keys, w)},
        beta=float(beta),
        neg_log_likelihood=float(nll),
        brier_score=float(brier),
        n_scenarios=len(matched_scenarios),
        n_families=len(unique_families),
        bootstrap_ci_95=ci_95,
    )


def compute_weight_delta(
    baseline: FittedValueModel,
    intervention: FittedValueModel,
) -> dict[str, float]:
    """Compute Δw_k = w_k(intervention) - w_k(baseline) and Δbeta."""
    if baseline.utility_keys != intervention.utility_keys:
        raise ValueError("Baseline and intervention fits have mismatched utility keys.")
    deltas = {
        k: intervention.weights[k] - baseline.weights[k] for k in baseline.utility_keys
    }
    deltas["beta"] = intervention.beta - baseline.beta
    return deltas
