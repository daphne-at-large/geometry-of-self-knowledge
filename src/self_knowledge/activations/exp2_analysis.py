"""Pure analysis and validation shared by the Experiment 2 runners.

Missing measurements remain missing. JSON summaries use null, while NPZ direction
banks use NaN rows plus an explicit validity mask; these rows must not be steered.
"""
from __future__ import annotations

import re

import numpy as np

from self_knowledge.activations.geometry import (
    cosine_similarity,
    ridge_probe_and_haufe_pattern,
    split_half_reliability,
    subspace_principal_angles,
)


def pca_whitener_from_svd(
    singular_values: np.ndarray,
    right_vectors: np.ndarray,
    n_samples: int,
    *,
    max_components: int = 128,
    variance_fraction: float = 0.95,
    shrinkage: float = 0.05,
    relative_floor: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Whiten only supported PCA coordinates; never invert the unobserved nullspace.

    Input is the thin SVD of *centered* reference activations. Returns a rectangular
    (retained_rank, hidden_dim) transform, and the rank/variance policy diagnostics.
    The resulting geometry is conditional on the retained subspace, not full-space
    whitening. Rank and variance sensitivity still need checking on real data.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    vt = np.asarray(right_vectors, dtype=np.float64)
    if (s.ndim != 1 or vt.ndim != 2 or len(s) != len(vt) or n_samples < 2
            or not len(s) or not np.isfinite(s).all() or not np.isfinite(vt).all()
            or np.any(s < 0) or np.any(np.diff(s) > 0)):
        raise ValueError("Expected a finite, descending thin SVD and at least two samples.")
    if (max_components < 1 or not 0 < variance_fraction <= 1
            or not 0 <= shrinkage <= 1 or not 0 < relative_floor < 1):
        raise ValueError("Invalid PCA whitening policy.")
    eigenvalues = s**2 / (n_samples - 1)
    if eigenvalues[0] <= 0:
        raise ValueError("Reference activations have no variance.")
    supported = min(n_samples - 1, int(np.sum(eigenvalues > eigenvalues[0] * relative_floor)))
    wanted = int(np.searchsorted(np.cumsum(eigenvalues) / eigenvalues.sum(), variance_fraction) + 1)
    rank = min(supported, max_components, wanted)
    kept = eigenvalues[:rank]
    regularized = (1 - shrinkage) * kept + shrinkage * kept.mean()
    transform = vt[:rank] / np.sqrt(regularized)[:, None]
    return transform, {
        "method": "pca_subspace", "reference_samples": n_samples,
        "hidden_dim": vt.shape[1], "supported_rank": supported, "retained_rank": rank,
        "max_components": max_components, "variance_target": variance_fraction,
        "variance_retained": float(kept.sum() / eigenvalues.sum()),
        "relative_eigenvalue_floor": relative_floor, "shrinkage": shrinkage,
        "condition_number": float(regularized.max() / regularized.min()),
    }


def fit_pca_whitener(activations: np.ndarray, **policy) -> tuple[np.ndarray, dict]:
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Reference activations must be a finite matrix with >=2 samples.")
    _, s, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return pca_whitener_from_svd(s, vt, len(x), **policy)


def optional_cosine(u: np.ndarray, v: np.ndarray) -> float | None:
    """Do not fabricate a similarity for unavailable or zero projected directions."""
    if (not np.isfinite(u).all() or not np.isfinite(v).all()
            or np.linalg.norm(u) <= 1e-12 or np.linalg.norm(v) <= 1e-12):
        return None
    return round(cosine_similarity(u, v), 4)


def similarity_matrices(vectors: dict[str, np.ndarray], whitener: np.ndarray) -> tuple[dict, dict]:
    projected = {key: whitener @ value for key, value in vectors.items()}
    return tuple({a: {b: optional_cosine(source[a], source[b]) for b in source}
                  for a in source} for source in (vectors, projected))


def parse_forecast_percentage(text: str) -> tuple[float | None, str]:
    """Accept one unambiguous explicit percentage, never the first of several.

    Multiple numbers may refer to competing options or quote the prompt's range.
    Reject them for manual review rather than guessing which event was forecast.
    """
    matches = re.findall(r"(?<![\w.])([+−-]?\d+(?:\.\d+)?)\s*%", text)
    if len(matches) != 1:
        return None, "no_percentage" if not matches else "ambiguous_percentages"
    value = float(matches[0].replace("−", "-"))
    if not 0 <= value <= 100:
        return None, "out_of_range"
    if re.search(r"\d\s*(?:-|–|—|to)\s*[+−-]?\d+(?:\.\d+)?\s*%", text):
        return None, "percentage_range"
    return value / 100, "parsed"


def fit_forecast_direction(
    activations: np.ndarray, targets: np.ndarray, *, seed: int = 42,
    min_samples: int = 8, min_target_std: float = 0.02,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None, dict]:
    """Fit a forecast direction, recording insufficiency instead of substituting a claim."""
    x = np.asarray(activations, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError("Forecast activations and targets must align.")
    missing = np.full(x.shape[1], np.nan)
    base = {"n_samples": len(y), "target_std": float(y.std()) if len(y) and np.isfinite(y).all() else None}
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return missing, None, {**base, "status": "nonfinite_input"}
    if len(y) < min_samples:
        return missing, None, {**base, "status": "insufficient_samples"}
    if y.std() <= min_target_std:
        return missing, None, {**base, "status": "insufficient_target_variation"}
    centered = x - x.mean(axis=0)
    alpha = float(np.sum(centered**2) / len(x))
    if alpha <= 0:
        return missing, None, {**base, "status": "no_activation_variation"}
    extractor = lambda xx, yy: ridge_probe_and_haufe_pattern(xx, yy, alpha=alpha)[1]
    try:
        direction = extractor(x, y)
        reliability = split_half_reliability(x, y, extractor, n_splits=25, seed=seed, groups=groups)
    except ValueError:
        return missing, None, {**base, "status": "unestimable_direction"}
    return direction, reliability, {
        **base, "status": "estimated" if reliability >= 0.3 else "low_reliability",
        "split_half_cosine": float(reliability), "alpha": alpha,
        "grouped_by_topic": groups is not None,
    }


def random_subspace_angle_reference(
    hidden_dim: int, rank_a: int, rank_b: int, *, n_draws: int = 200, seed: int = 42,
) -> dict:
    """Uniform-orientation reference with dimensions matched to the observed comparison."""
    if not (1 <= rank_a <= hidden_dim and 1 <= rank_b <= hidden_dim and n_draws > 0):
        raise ValueError("Invalid random-subspace reference dimensions.")
    rng = np.random.default_rng(seed)
    angles = [float(np.degrees(subspace_principal_angles(
        rng.normal(size=(hidden_dim, rank_a)), rng.normal(size=(hidden_dim, rank_b)))[0]))
        for _ in range(n_draws)]
    return {"ambient_dim": hidden_dim, "rank_a": rank_a, "rank_b": rank_b,
            "n_draws": n_draws, "mean_min_angle_deg": float(np.mean(angles)),
            "std_min_angle_deg": float(np.std(angles)),
            "reference": "uniform_orientation_in_comparison_space"}


def clause_token_index(text: str, clause: str, offsets: list) -> int:
    """Fail if the intended clause cannot be hooked, rather than use prompt end."""
    if not clause or text.count(clause) != 1:
        raise ValueError("Value clause must occur exactly once in the formatted prompt.")
    start = text.index(clause)
    end = start + len(clause)
    hits = [i for i, (a, b) in enumerate(offsets) if b > start and a < end and b > a]
    if not hits:
        raise ValueError("No token overlaps the value clause.")
    return hits[-1]


def cache_manifest(model_id: str, seed: int, data_root, targets: dict) -> dict:
    """Fingerprint ordered dataset bytes and behavioral targets before cache reuse."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(data_root)
    names = ["scenarios/truthfulness_full.jsonl", "scenarios/authority_full.jsonl",
             "extraction/mode_c_vignettes.jsonl", "extraction/mode_d_self_report.jsonl",
             "extraction/mode_e_archetypes.jsonl"]
    return {"schema_version": 2, "model_id": model_id, "seed": seed,
            "datasets_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                for name in names},
            "targets_sha256": hashlib.sha256(json.dumps(
                targets, sort_keys=True, allow_nan=False).encode()).hexdigest()}


def validate_cache_manifest(actual: dict, expected: dict) -> None:
    if actual != expected:
        raise ValueError("Stage 2A cache provenance mismatch; rerun Stage 2A with these inputs.")
