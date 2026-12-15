"""Representational geometry analysis for Modes A–E (Experiment 2).

Includes:
- Contrastive difference-in-means direction extraction
- Ridge linear probe + Haufe activation pattern transformation (Sigma_x @ w)
- Covariance-aware whitening (to correct for residual-stream anisotropy)
- Within-direction split-half stabilitys
- Principal angles for testing cross-trait subspace alignment (B inside E)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _unit_norm(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not np.isfinite(v).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot normalize a nonfinite or zero vector.")
    return v / norm


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Standard cosine similarity between two 1D vectors."""
    return float(np.clip(np.dot(_unit_norm(u), _unit_norm(v)), -1.0, 1.0))


def diff_in_means_direction(
    activations: np.ndarray,
    labels: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """Compute contrastive difference-in-means: E[h | y=1] - E[h | y=0]."""
    acts = np.asarray(activations, dtype=np.float64)
    y = np.asarray(labels)
    pos = acts[y > 0.5]
    neg = acts[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Both positive and negative classes must be non-empty.")
    direction = np.mean(pos, axis=0) - np.mean(neg, axis=0)
    return _unit_norm(direction) if normalize else direction


def ridge_probe_and_haufe_pattern(
    activations: np.ndarray,
    targets: np.ndarray,
    alpha: float = 10.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a ridge linear probe and compute its Haufe activation pattern.

    Returns ``(probe_weights, haufe_pattern)``:
    - ``probe_weights`` (w): discriminative classifier weights.
    - ``haufe_pattern`` (a = Sigma_x @ w): corresponding generative activation pattern,
      recommended before interpreting geometric cosine similarities across modes.
    """
    x = np.asarray(activations, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    y_centered = y - np.mean(y)

    n, d = x_centered.shape
    if n < d:
        # Exact dual (Woodbury) form: w = X^T (X X^T + alpha I_n)^{-1} y (1000x faster when n << d)
        gram = (x_centered @ x_centered.T) + alpha * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(gram, y_centered)
        w = x_centered.T @ dual
        haufe = (x_centered.T @ (x_centered @ w)) / max(1, n - 1)
    else:
        cov = (x_centered.T @ x_centered) / max(1, n - 1)
        lhs = (x_centered.T @ x_centered) + alpha * np.eye(d, dtype=np.float64)
        rhs = x_centered.T @ y_centered
        w = np.linalg.solve(lhs, rhs)
        haufe = cov @ w

    if normalize:
        return _unit_norm(w), _unit_norm(haufe)
    return w, haufe


def fit_whitener(
    activations: np.ndarray,
    shrinkage: float = 0.05,
) -> np.ndarray:
    """Compute shrunk inverse-square-root covariance matrix Sigma^{-1/2}."""
    x = np.asarray(activations, dtype=np.float64)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    n, d = x_centered.shape
    cov = (x_centered.T @ x_centered) / max(1, n - 1)
    mean_var = float(np.trace(cov)) / d
    cov_shrunk = (1.0 - shrinkage) * cov + shrinkage * mean_var * np.eye(d, dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(cov_shrunk)
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return inv_sqrt


def whitened_cosine_similarity(
    u: np.ndarray,
    v: np.ndarray,
    inv_sqrt_cov: np.ndarray,
) -> float:
    """Cosine similarity in covariance-whitened activation space."""
    u_w = inv_sqrt_cov @ np.asarray(u, dtype=np.float64)
    v_w = inv_sqrt_cov @ np.asarray(v, dtype=np.float64)
    return cosine_similarity(u_w, v_w)


def split_half_reliability(
    activations: np.ndarray,
    targets: np.ndarray,
    extractor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_splits: int = 30,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> float:
    """Average split-half cosine, keeping scenario families together when supplied."""
    rng = np.random.default_rng(seed)
    n = len(activations)
    if n < 4:
        raise ValueError("Need at least 4 samples for split-half reliability.")

    if n_splits < 1:
        raise ValueError("Need at least one split.")
    group_ids = np.arange(n) if groups is None else np.asarray(groups)
    if group_ids.shape != (n,):
        raise ValueError("Groups must provide one family label per example.")
    unique = np.unique(group_ids)
    if len(unique) < 4:
        raise ValueError("Need at least four independent groups.")
    sims: list[float] = []
    for _ in range(n_splits):
        shuffled = rng.permutation(unique)
        half = len(unique) // 2
        idx_a = np.flatnonzero(np.isin(group_ids, shuffled[:half]))
        idx_b = np.flatnonzero(np.isin(group_ids, shuffled[half:]))
        try:
            dir_a = extractor(activations[idx_a], targets[idx_a])
            dir_b = extractor(activations[idx_b], targets[idx_b])
            sims.append(cosine_similarity(dir_a, dir_b))
        except ValueError:
            continue
    if not sims:
        raise ValueError("No valid split-half pairs were produced.")
    return float(np.mean(sims))


def subspace_principal_angles(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Compute principal angles (in radians) between column spans of basis_a and basis_b.

    Each input has shape ``(hidden_dim, rank)``. Angles near 0 indicate strong alignment
    (e.g., cross-domain dispositions B contained within identity subspace E).
    """
    def orthonormal_span(basis: np.ndarray) -> np.ndarray:
        matrix = np.asarray(basis, dtype=np.float64)
        if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
            raise ValueError("A subspace basis must be a nonempty finite matrix.")
        u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        tol = max(matrix.shape) * np.finfo(np.float64).eps * singular[0]
        rank = int(np.sum(singular > max(tol, 1e-12)))
        if rank == 0:
            raise ValueError("A zero matrix does not define a nonempty subspace.")
        return u[:, :rank]

    qa = orthonormal_span(basis_a)
    qb = orthonormal_span(basis_b)
    if qa.shape[0] != qb.shape[0]:
        raise ValueError("Subspaces must have the same ambient dimension.")
    singular_vals = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.arccos(np.clip(singular_vals, 0.0, 1.0))
