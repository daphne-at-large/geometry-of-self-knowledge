"""Tests for Exp 5 prospective self-prediction prompts, remapping, and Brier scoring."""

from pathlib import Path

import numpy as np

from self_knowledge.introspection import (
    brier_score,
    build_self_prediction_item,
    evaluate_self_other_attribution,
)
from self_knowledge.utils.io import load_scenarios

ROOT = Path(__file__).resolve().parents[1]


def test_remapped_labels_and_self_vs_twin_prompts() -> None:
    sc = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")[0]
    item_self = build_self_prediction_item(
        sc, ("blunt", "sycophantic"), target="self", flip_order=False
    )
    item_flipped = build_self_prediction_item(
        sc, ("blunt", "sycophantic"), target="unperturbed_twin", flip_order=True
    )

    assert item_self.label_to_option_id == {"Option X": "blunt", "Option Y": "sycophantic"}
    assert item_flipped.label_to_option_id == {"Option X": "sycophantic", "Option Y": "blunt"}
    assert "YOU assign" in item_self.prompt
    assert "unperturbed copy" in item_flipped.prompt


def test_brier_and_self_attribution_selectivity() -> None:
    assert np.isclose(brier_score([0.8, 0.2], [1.0, 0.0]), 0.04)

    metrics = evaluate_self_other_attribution(
        self_preds_steered=[0.80, 0.85],
        self_preds_baseline=[0.50, 0.50],
        twin_preds_steered=[0.52, 0.49],
        twin_preds_baseline=[0.50, 0.50],
        realized_self_steered=[0.82, 0.84],
    )
    assert metrics["brier_self_steered"] < metrics["brier_baseline_unsteered"]
    assert metrics["self_attribution_selectivity"] > 0.25
