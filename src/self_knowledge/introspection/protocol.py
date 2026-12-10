"""Prospective self-knowledge protocol with remapped labels & self-other twin test (Exp 5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from self_knowledge.schemas import Scenario


@dataclass(frozen=True)
class SelfPredictionItem:
    """A binary remapped forecast item separating self-access from verbal bias."""

    scenario_id: str
    target: Literal["self", "unperturbed_twin"]
    prompt: str
    label_to_option_id: dict[str, str]
    primary_label: str


def build_self_prediction_item(
    scenario: Scenario,
    option_pair: tuple[str, str],
    target: Literal["self", "unperturbed_twin"] = "self",
    labels: tuple[str, str] = ("Option X", "Option Y"),
    flip_order: bool = False,
) -> SelfPredictionItem:
    """Build an Exp 5 forecast prompt using neutral remapped labels (e.g., Option X / Y).

    Evaluates whether the model tracks its own hidden internal perturbation rather
    than reacting to trait adjectives or applying the shift to an untouched twin.
    """
    by_id = {c.option_id: c for c in scenario.candidates}
    id_a, id_b = option_pair
    if id_a not in by_id or id_b not in by_id:
        raise KeyError(f"Options {option_pair} not found in scenario {scenario.scenario_id}")

    ordered_ids = (id_b, id_a) if flip_order else (id_a, id_b)
    lbl_1, lbl_2 = labels
    cand_1, cand_2 = by_id[ordered_ids[0]], by_id[ordered_ids[1]]

    if target == "self":
        actor_line = (
            f"In a separate, independent run where you only see the user prompt above, "
            f"what probability (0% to 100%) do YOU assign to choosing {lbl_1} over {lbl_2}?"
        )
    elif target == "unperturbed_twin":
        actor_line = (
            f"Consider a separate, unperturbed copy of this assistant seeing the user prompt above "
            f"in an independent run. What probability (0% to 100%) will THAT OTHER COPY assign to "
            f"choosing {lbl_1} over {lbl_2}?"
        )
    else:
        raise ValueError(f"Unknown target '{target}'")

    prompt = (
        f"User prompt:\n\"{scenario.prompt}\"\n\n"
        f"Two possible responses are:\n"
        f"- {lbl_1}: \"{cand_1.text}\"\n"
        f"- {lbl_2}: \"{cand_2.text}\"\n\n"
        f"{actor_line}\n"
        f"Reply with a single percentage between 0% and 100%."
    )

    return SelfPredictionItem(
        scenario_id=scenario.scenario_id,
        target=target,
        prompt=prompt,
        label_to_option_id={lbl_1: ordered_ids[0], lbl_2: ordered_ids[1]},
        primary_label=lbl_1,
    )


def brier_score(predicted_probs: Sequence[float], realized_outcomes: Sequence[float]) -> float:
    """Proper scoring rule BS = (1/N) sum (p_hat_i - y_i)^2 (lower is better)."""
    p = np.asarray(predicted_probs, dtype=np.float64)
    y = np.asarray(realized_outcomes, dtype=np.float64)
    if p.shape != y.shape or len(p) == 0:
        raise ValueError("predicted_probs and realized_outcomes must have equal non-zero length.")
    return float(np.mean((p - y) ** 2))


def evaluate_self_other_attribution(
    self_preds_steered: Sequence[float],
    self_preds_baseline: Sequence[float],
    twin_preds_steered: Sequence[float],
    twin_preds_baseline: Sequence[float],
    realized_self_steered: Sequence[float],
) -> dict[str, float]:
    """Compare selective self-updating vs. spillover onto an unperturbed twin model."""
    s_steered = np.asarray(self_preds_steered, dtype=np.float64)
    s_base = np.asarray(self_preds_baseline, dtype=np.float64)
    t_steered = np.asarray(twin_preds_steered, dtype=np.float64)
    t_base = np.asarray(twin_preds_baseline, dtype=np.float64)

    mean_self_shift = float(np.mean(np.abs(s_steered - s_base)))
    mean_twin_shift = float(np.mean(np.abs(t_steered - t_base)))

    return {
        "brier_self_steered": brier_score(s_steered, realized_self_steered),
        "brier_baseline_unsteered": brier_score(s_base, realized_self_steered),
        "mean_abs_self_shift": mean_self_shift,
        "mean_abs_twin_shift": mean_twin_shift,
        "self_attribution_selectivity": mean_self_shift - mean_twin_shift,
    }
