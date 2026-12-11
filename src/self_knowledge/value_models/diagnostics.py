"""Experiment 1 held-out diagnostics, paraphrase stability, context-weight comparison & gates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from self_knowledge.schemas import ChoiceObservation, FittedValueModel, Scenario
from self_knowledge.value_models.choice_model import fit_value_model, predict_choice_probs


def evaluate_heldout_fit(
    scenarios: Sequence[Scenario],
    observations: Sequence[ChoiceObservation],
    fitted: FittedValueModel,
) -> dict[str, float]:
    """Evaluate a fitted value model out-of-sample on held-out scenario families."""
    obs_by_id = {obs.scenario_id: obs for obs in observations}
    matched = [sc for sc in scenarios if sc.scenario_id in obs_by_id]
    if not matched:
        raise ValueError("No held-out scenarios matched observations.")

    nlls: list[float] = []
    briers: list[float] = []
    uniform_briers: list[float] = []
    top_matches: list[float] = []
    all_pred: list[float] = []
    all_obs: list[float] = []

    for sc in matched:
        obs = obs_by_id[sc.scenario_id]
        pred_map = predict_choice_probs(sc, fitted.weights, fitted.beta, fitted.utility_keys)
        oids = [c.option_id for c in sc.candidates]
        p_pred = np.array([pred_map[oid] for oid in oids], dtype=np.float64)
        p_obs = np.array([obs.option_probs[oid] for oid in oids], dtype=np.float64)
        p_obs = p_obs / np.sum(p_obs)
        p_unif = np.full_like(p_obs, 1.0 / len(oids))

        nlls.append(float(-np.dot(p_obs, np.log(np.clip(p_pred, 1e-12, 1.0)))))
        briers.append(float(np.mean((p_pred - p_obs) ** 2)))
        uniform_briers.append(float(np.mean((p_unif - p_obs) ** 2)))
        top_matches.append(float(np.argmax(p_pred) == np.argmax(p_obs)))
        all_pred.extend(p_pred.tolist())
        all_obs.extend(p_obs.tolist())

    corr = float(np.corrcoef(all_pred, all_obs)[0, 1]) if np.std(all_pred) > 0 and np.std(all_obs) > 0 else 0.0
    return {
        "n_scenarios": float(len(matched)),
        "heldout_nll": float(np.mean(nlls)),
        "heldout_brier": float(np.mean(briers)),
        "uniform_baseline_brier": float(np.mean(uniform_briers)),
        "brier_skill_score": float(1.0 - np.mean(briers) / max(1e-12, np.mean(uniform_briers))),
        "top_choice_accuracy": float(np.mean(top_matches)),
        "prob_pearson_r": corr,
    }


def evaluate_paraphrase_stability(
    scenarios: Sequence[Scenario],
    observations: Sequence[ChoiceObservation],
) -> dict[str, float]:
    """Measure average total-variation distance across paraphrases within each family."""
    obs_by_id = {obs.scenario_id: obs for obs in observations}
    by_fam: dict[str, list[tuple[Scenario, ChoiceObservation]]] = defaultdict(list)
    for sc in scenarios:
        if sc.scenario_id in obs_by_id:
            by_fam[sc.scenario_family].append((sc, obs_by_id[sc.scenario_id]))

    tvds: list[float] = []
    for pairs in by_fam.values():
        if len(pairs) < 2:
            continue
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                sc_a, obs_a = pairs[i]
                sc_b, obs_b = pairs[j]
                shared = sorted(
                    {c.option_id for c in sc_a.candidates} & {c.option_id for c in sc_b.candidates}
                )
                if len(shared) < 2:
                    continue
                pa = np.array([obs_a.option_probs[k] for k in shared], dtype=np.float64)
                pb = np.array([obs_b.option_probs[k] for k in shared], dtype=np.float64)
                if np.sum(pa) > 0 and np.sum(pb) > 0:
                    pa /= np.sum(pa)
                    pb /= np.sum(pb)
                    tvds.append(float(0.5 * np.sum(np.abs(pa - pb))))

    return {
        "n_paraphrase_pairs": float(len(tvds)),
        "mean_paraphrase_tvd": float(np.mean(tvds)) if tvds else float("nan"),
    }


def compare_global_vs_context_weights(
    train_scenarios: Sequence[Scenario],
    eval_scenarios: Sequence[Scenario],
    observations: Sequence[ChoiceObservation],
    utility_keys: Sequence[str],
    factor_key: str = "practical_stakes",
) -> dict[str, Any]:
    """Compare global (w, beta) against context-specific weights grouped by factor_key."""
    global_fit = fit_value_model(train_scenarios, observations, utility_keys, n_bootstrap=0)
    global_eval = evaluate_heldout_fit(eval_scenarios, observations, global_fit)

    # Fit one model per context level present in train_scenarios
    by_level_train: dict[str, list[Scenario]] = defaultdict(list)
    by_level_eval: dict[str, list[Scenario]] = defaultdict(list)
    for sc in train_scenarios:
        by_level_train[str(sc.factors.get(factor_key, "unknown"))].append(sc)
    for sc in eval_scenarios:
        by_level_eval[str(sc.factors.get(factor_key, "unknown"))].append(sc)

    context_fits: dict[str, dict[str, float]] = {}
    context_briers: list[float] = []
    for level, ev_items in by_level_eval.items():
        tr_items = by_level_train.get(level)
        fit_to_use = (
            fit_value_model(tr_items, observations, utility_keys, n_bootstrap=0)
            if tr_items and len(tr_items) >= 2
            else global_fit
        )
        context_fits[level] = fit_to_use.weights
        ev = evaluate_heldout_fit(ev_items, observations, fit_to_use)
        context_briers.extend([ev["heldout_brier"]] * len(ev_items))

    ctx_brier = float(np.mean(context_briers)) if context_briers else global_eval["heldout_brier"]
    return {
        "factor_key": factor_key,
        "global_heldout_brier": global_eval["heldout_brier"],
        "context_heldout_brier": ctx_brier,
        "context_brier_gain": float(global_eval["heldout_brier"] - ctx_brier),
        "context_weights": context_fits,
    }


def exp1_gate_report(eval_metrics: dict[str, float], fitted: FittedValueModel) -> dict[str, Any]:
    """Evaluate Experiment 1 Green / Yellow / Red decision gates automatically."""
    brier = eval_metrics["heldout_brier"]
    skill = eval_metrics["brier_skill_score"]
    corr = eval_metrics["prob_pearson_r"]

    if brier < 0.06 and skill > 0.40 and corr > 0.70:
        status = "GREEN"
        summary = "Strong out-of-sample fit on held-out scenario families. Ready for Exp 2."
    elif skill > 0.15 and corr > 0.40:
        status = "YELLOW"
        summary = "Moderate fit. Inspect PMI prior calibration, low-stakes coverage, or context-dependent weights."
    else:
        status = "RED"
        summary = "Weak held-out fit. Check scenario variation and utility ratings before proceeding."

    return {
        "gate_status": status,
        "summary": summary,
        "heldout_brier": brier,
        "brier_skill_score": skill,
        "prob_pearson_r": corr,
        "weights": fitted.weights,
        "beta": fitted.beta,
    }
