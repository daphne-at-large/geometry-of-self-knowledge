"""Activation steering, projection clamping/capping, and multi-layer mediation hooks."""

from self_knowledge.interventions.steering import (
    ResidualStreamIntervention,
    apply_activation_capping,
    apply_additive_steering,
    apply_projection_clamping,
    apply_projection_removal,
    apply_subspace_restoration,
)

__all__ = [
    "ResidualStreamIntervention",
    "apply_activation_capping",
    "apply_additive_steering",
    "apply_projection_clamping",
    "apply_projection_removal",
    "apply_subspace_restoration",
]
