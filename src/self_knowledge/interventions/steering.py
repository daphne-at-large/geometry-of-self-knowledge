"""Causal activation interventions for Experiments 3, 4, and 5.

Implements:
- Additive steering: h_tilde = h + alpha * v
- On-manifold projection clamping: sets <h, v_hat> = target_proj
- Activation capping (Lu et al., 2026): clamps <h, v_hat> >= tau (or <= tau)
- Projection removal: orthogonalizes h against v_hat
- Multi-layer subspace restoration: restores projections onto a mediator subspace B
  to matched baseline values (guarding against single-layer self-repair / Hydra effect)
"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import numpy as np

from self_knowledge.activations.extractor import get_transformer_layers


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Direction vector must be finite and have nonzero norm.")
    return arr / norm


def apply_additive_steering(h: np.ndarray, direction: np.ndarray, alpha: float) -> np.ndarray:
    """Apply additive activation steering: h + alpha * v_hat."""
    v = _unit_vec(direction)
    return np.asarray(h, dtype=np.float64) + alpha * v


def apply_projection_clamping(
    h: np.ndarray,
    direction: np.ndarray,
    target_proj: float,
) -> np.ndarray:
    """Set scalar projection <h, v_hat> exactly to target_proj while preserving orthogonal components."""
    arr = np.asarray(h, dtype=np.float64)
    v = _unit_vec(direction)
    current = np.tensordot(arr, v, axes=([-1], [0]))
    delta = (target_proj - current)[..., None] * v
    return arr + delta


def apply_activation_capping(
    h: np.ndarray,
    direction: np.ndarray,
    threshold: float,
    mode: str = "floor",
) -> np.ndarray:
    """Clamp projection <h, v_hat> above a floor (Assistant Axis capping) or below a ceiling."""
    arr = np.asarray(h, dtype=np.float64)
    v = _unit_vec(direction)
    proj = np.tensordot(arr, v, axes=([-1], [0]))
    if mode == "floor":
        clamped = np.maximum(proj, threshold)
    elif mode == "ceiling":
        clamped = np.minimum(proj, threshold)
    else:
        raise ValueError(f"mode must be 'floor' or 'ceiling', got '{mode}'")
    return arr + (clamped - proj)[..., None] * v


def apply_projection_removal(h: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Remove all variance along direction v_hat: h - <h, v_hat> v_hat."""
    return apply_projection_clamping(h, direction, target_proj=0.0)


def apply_subspace_restoration(
    h_intervened: np.ndarray,
    h_baseline: np.ndarray,
    subspace_basis: np.ndarray,
) -> np.ndarray:
    """Restore components of h_intervened inside span(subspace_basis) to h_baseline.

    ``subspace_basis`` has shape ``(hidden_dim, rank)`` and need not be pre-orthonormalized.
    Used in Experiment 4 across multiple layers to test causal mediation without
    perturbing components orthogonal to the candidate mediator subspace.
    """
    q, _ = np.linalg.qr(np.asarray(subspace_basis, dtype=np.float64))
    h_int = np.asarray(h_intervened, dtype=np.float64)
    h_base = np.asarray(h_baseline, dtype=np.float64)
    diff = h_base - h_int
    # Project (h_base - h_int) onto span(Q): (diff @ Q) @ Q^T
    restored_delta = (diff @ q) @ q.T
    return h_int + restored_delta


class ResidualStreamIntervention:
    """Context manager attaching multi-layer PyTorch forward hooks to a HuggingFace model.

    ``layer_transforms`` maps ``layer_idx -> transform(hidden_tensor) -> hidden_tensor``.
    """

    def __init__(self, model: Any, layer_transforms: dict[int, Callable[[Any], Any]]) -> None:
        self.model = model
        self.layer_transforms = layer_transforms
        self._handles: list[Any] = []

    def __enter__(self) -> Self:
        layers = get_transformer_layers(self.model)
        for layer_idx, fn in self.layer_transforms.items():
            def _make_hook(transform: Callable[[Any], Any]) -> Any:
                def _hook(_module: Any, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        new_hidden = transform(output[0])
                        return (new_hidden, *output[1:])
                    return transform(output)
                return _hook
            self._handles.append(layers[layer_idx].register_forward_hook(_make_hook(fn)))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
