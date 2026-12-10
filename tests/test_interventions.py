"""Tests for Exp 3 & 4 activation steering, clamping, capping, and subspace restoration."""

import numpy as np

from self_knowledge.interventions.steering import (
    apply_activation_capping,
    apply_additive_steering,
    apply_projection_clamping,
    apply_projection_removal,
    apply_subspace_restoration,
)


def test_projection_clamping_and_removal_preserve_orthogonal_component() -> None:
    v = np.array([1.0, 0.0, 0.0, 0.0])
    h = np.array([2.0, 3.0, -4.0, 5.0])

    clamped = apply_projection_clamping(h, v, target_proj=-1.5)
    assert np.isclose(clamped[0], -1.5)
    assert np.allclose(clamped[1:], h[1:])

    removed = apply_projection_removal(h, v)
    assert np.isclose(removed[0], 0.0)
    assert np.allclose(removed[1:], h[1:])


def test_activation_capping_floor_only_clamps_below_threshold() -> None:
    v = np.array([1.0, 0.0, 0.0])
    batch = np.array([[0.2, 5.0, -1.0], [2.5, 1.0, 3.0]])
    capped = apply_activation_capping(batch, v, threshold=1.0, mode="floor")

    assert np.isclose(capped[0, 0], 1.0)
    assert np.isclose(capped[1, 0], 2.5)
    assert np.allclose(capped[:, 1:], batch[:, 1:])


def test_additive_steering_and_subspace_restoration() -> None:
    v = np.array([0.0, 2.0, 0.0, 0.0])  # non-unit input should be normalized
    h_base = np.array([1.0, 2.0, 3.0, 4.0])
    h_int = apply_additive_steering(h_base, v, alpha=1.5)
    assert np.allclose(h_int, np.array([1.0, 3.5, 3.0, 4.0]))

    # Restore span of dims 0 and 1 back to baseline while leaving dims 2 and 3 untouched
    basis = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    h_perturbed = h_int + np.array([0.0, 0.0, 10.0, -5.0])
    h_restored = apply_subspace_restoration(h_perturbed, h_base, basis)
    assert np.allclose(h_restored[:2], h_base[:2])
    assert np.allclose(h_restored[2:], h_perturbed[2:])
