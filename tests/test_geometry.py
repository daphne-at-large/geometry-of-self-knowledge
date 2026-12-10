"""Tests for Exp 2 representational geometry utilities."""

import numpy as np

from self_knowledge.activations.geometry import (
    cosine_similarity,
    diff_in_means_direction,
    fit_whitener,
    ridge_probe_and_haufe_pattern,
    split_half_reliability,
    subspace_principal_angles,
    whitened_cosine_similarity,
)


def test_haufe_pattern_recovers_generative_direction_under_correlated_noise() -> None:
    rng = np.random.default_rng(0)
    n, d = 600, 16
    signal_dir = np.zeros(d)
    signal_dir[0] = 1.0
    # Correlated distractor mixed into dim 0 and dim 1
    z = rng.normal(size=n)
    distractor = rng.normal(size=n) * 3.0
    x = rng.normal(scale=0.3, size=(n, d))
    x[:, 0] += z + distractor
    x[:, 1] += distractor

    w_probe, haufe = ridge_probe_and_haufe_pattern(x, z, alpha=1.0)
    # Probe puts negative weight on dim 1 to cancel distractor; Haufe points along dim 0
    assert abs(cosine_similarity(haufe, signal_dir)) > 0.95
    assert abs(w_probe[1]) > 0.3


def test_whitened_cosine_and_split_half_reliability() -> None:
    rng = np.random.default_rng(1)
    n, d = 200, 12
    true_dir = rng.normal(size=d)
    true_dir /= np.linalg.norm(true_dir)

    y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
    acts = rng.normal(scale=0.5, size=(n, d)) + np.outer(y * 2.0, true_dir)

    rel = split_half_reliability(acts, y, diff_in_means_direction, n_splits=20, seed=42)
    assert rel > 0.85

    inv_sqrt = fit_whitener(acts, shrinkage=0.1)
    u = diff_in_means_direction(acts, y)
    assert np.isclose(whitened_cosine_similarity(u, u, inv_sqrt), 1.0, atol=1e-6)


def test_subspace_principal_angles_zero_when_contained() -> None:
    rng = np.random.default_rng(2)
    basis_e = rng.normal(size=(20, 4))
    # Construct 2 vectors strictly inside span(E)
    basis_b = basis_e @ rng.normal(size=(4, 2))
    angles = subspace_principal_angles(basis_b, basis_e)
    assert np.allclose(angles, 0.0, atol=1e-6)
