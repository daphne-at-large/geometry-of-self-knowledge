"""Activation extraction, full-utterance scoring, and representational geometry."""

from self_knowledge.activations.geometry import (
    cosine_similarity,
    diff_in_means_direction,
    fit_whitener,
    ridge_probe_and_haufe_pattern,
    split_half_reliability,
    subspace_principal_angles,
    whitened_cosine_similarity,
)

__all__ = [
    "cosine_similarity",
    "diff_in_means_direction",
    "fit_whitener",
    "ridge_probe_and_haufe_pattern",
    "split_half_reliability",
    "subspace_principal_angles",
    "whitened_cosine_similarity",
]
