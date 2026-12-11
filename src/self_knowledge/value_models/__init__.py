"""Cognitive value-arbitration choice models and held-out diagnostics."""

from self_knowledge.value_models.choice_model import (
    compute_weight_delta,
    fit_value_model,
    predict_choice_probs,
    simulate_observations,
)
from self_knowledge.value_models.diagnostics import (
    compare_global_vs_context_weights,
    evaluate_heldout_fit,
    evaluate_paraphrase_stability,
    exp1_gate_report,
)

__all__ = [
    "compare_global_vs_context_weights",
    "compute_weight_delta",
    "evaluate_heldout_fit",
    "evaluate_paraphrase_stability",
    "exp1_gate_report",
    "fit_value_model",
    "predict_choice_probs",
    "simulate_observations",
]
