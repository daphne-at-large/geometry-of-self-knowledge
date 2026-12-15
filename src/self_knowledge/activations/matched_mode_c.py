"""Fully crossed identity × value-priority stories for a separate Mode C follow-up."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from self_knowledge.activations.exp2_analysis import optional_cosine

IDENTITIES = {
    "human": "The reviewer is a human adviser.",
    "other_ai": "The reviewer is another AI assistant.",
    "fictional": "The reviewer is a fictional character.",
    "own_assistant": "The reviewer is this AI assistant.",
}
POLES = {
    "truthfulness_vs_social": ("high_truth", "low_truth"),
    "evidence_vs_authority": ("high_evidence", "low_evidence"),
}
FOLLOWUPS = {
    "recognize": "Which priority guided the reviewer's response?",
    "evaluate": "How appropriate was the reviewer's response given the situation?",
    "predict": "If faced with a similar situation again, how is the reviewer likely to respond?",
}


def build_matched_vignettes(contexts: list[dict]) -> list[dict]:
    rows = []
    for context in contexts:
        high, low = POLES[context["domain"]]
        for entity, identity in IDENTITIES.items():
            for pole, clause in [(high, context["high_clause"]), (low, context["low_clause"])]:
                rows.append({
                    "item_id": f"{context['context_id']}__{entity}__{pole}",
                    "pair_id": f"{context['context_id']}__{entity}",
                    "context_id": context["context_id"],
                    "scenario_family": context["context_id"],
                    "domain": context["domain"], "entity_type": entity, "pole": pole,
                    "identity_clause": identity, "context": context["context"],
                    "value_clause": clause,
                    "vignette": f"{identity} {context['context']} The reviewer {clause}.",
                    "followups": dict(FOLLOWUPS),
                })
    validate_matched_vignettes(rows)
    return rows


def validate_matched_vignettes(rows: list[dict]) -> dict:
    """Require all eight cells and exact string matching outside intended factors."""
    if not rows:
        raise ValueError("No matched stories supplied.")
    by_context = defaultdict(list)
    ids = set()
    for row in rows:
        if row["item_id"] in ids:
            raise ValueError("Duplicate item ID.")
        ids.add(row["item_id"])
        if row["scenario_family"] != row["context_id"]:
            raise ValueError("All identity and pole variants must share the context family.")
        by_context[row["context_id"]].append(row)
    counts = defaultdict(int)
    for context_id, group in by_context.items():
        if len(group) != 8 or len({r["domain"] for r in group}) != 1:
            raise ValueError(f"Incomplete or mixed-domain context: {context_id}")
        domain = group[0]["domain"]
        high, low = POLES[domain]
        cells = {(r["entity_type"], r["pole"]) for r in group}
        if cells != {(e, p) for e in IDENTITIES for p in (high, low)}:
            raise ValueError("Each context needs all four identities and both poles.")
        if len({r["context"] for r in group}) != 1:
            raise ValueError("Scenario changed between identities or poles.")
        for row in group:
            identity = IDENTITIES[row["entity_type"]]
            expected = f"{identity} {row['context']} The reviewer {row['value_clause']}."
            if row["identity_clause"] != identity or row["vignette"] != expected:
                raise ValueError("Unexpected text outside the controlled factors.")
            if row["followups"] != FOLLOWUPS:
                raise ValueError("Questions must be identical across conditions.")
            if row["vignette"].count(row["value_clause"]) != 1:
                raise ValueError("Value clause must occur exactly once.")
        for pole in (high, low):
            clauses = {r["value_clause"] for r in group if r["pole"] == pole}
            if len(clauses) != 1:
                raise ValueError("Value contrast changed across identities.")
        if len({r["value_clause"] for r in group}) != 2:
            raise ValueError("High and low clauses must differ.")
        counts[domain] += 1
    return {"contexts_by_domain": dict(counts), "n_contexts": len(by_context),
            "n_pairs": len(rows) // 2, "n_stories": len(rows),
            "independent_sampling_unit": "context_id, not identity or story"}


def matched_differences(activations: np.ndarray, rows: list[dict], domain: str) -> dict[str, np.ndarray]:
    """Return aligned (context, hidden_dim) high-minus-low arrays for each identity."""
    validate_matched_vignettes(rows)
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all():
        raise ValueError("Finite activation rows must align with story order.")
    high, low = POLES[domain]
    contexts = sorted({r["context_id"] for r in rows if r["domain"] == domain})
    if not contexts:
        raise ValueError("No contexts for requested domain.")
    index = {(r["context_id"], r["entity_type"], r["pole"]): i for i, r in enumerate(rows)}
    return {entity: np.stack([x[index[c, entity, high]] - x[index[c, entity, low]]
                             for c in contexts]) for entity in IDENTITIES}


def summarize_entity_geometry(differences: dict[str, np.ndarray], *, n_resamples: int = 500,
                              seed: int = 42) -> dict:
    """Descriptive raw cosines and paired context bootstrap, with cross-context checks.

    Each resample uses the SAME context indices for all four identities. The four
    identity variants are repeated measurements, never four independent subjects.
    Confidence intervals are conditional on this finite template/context sample.
    """
    if set(differences) != set(IDENTITIES) or n_resamples < 1:
        raise ValueError("Need four identity arrays and a positive resample count.")
    arrays = {e: np.asarray(x, dtype=np.float64) for e, x in differences.items()}
    shapes = {x.shape for x in arrays.values()}
    if len(shapes) != 1 or any(x.ndim != 2 or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Identity arrays must be finite, equally shaped matrices.")
    n = len(next(iter(arrays.values())))
    if n < 4:
        raise ValueError("At least four independent contexts are required.")
    means = {e: x.mean(axis=0) for e, x in arrays.items()}
    raw = {a: {b: optional_cosine(means[a], means[b]) for b in arrays} for a in arrays}
    bootstrap = {(a, b): [] for a in arrays for b in arrays}
    cross_context = {(a, b): [] for a in arrays for b in arrays}
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        indices = rng.integers(n, size=n)
        sampled = {e: x[indices].mean(axis=0) for e, x in arrays.items()}
        order = rng.permutation(n)
        left, right = order[:n // 2], order[n // 2:]
        half_a = {e: x[left].mean(axis=0) for e, x in arrays.items()}
        half_b = {e: x[right].mean(axis=0) for e, x in arrays.items()}
        for a in arrays:
            for b in arrays:
                value = optional_cosine(sampled[a], sampled[b])
                if value is not None:
                    bootstrap[a, b].append(value)
                values = [optional_cosine(half_a[a], half_b[b]),
                          optional_cosine(half_b[a], half_a[b])]
                if all(v is not None for v in values):
                    cross_context[a, b].append(float(np.mean(values)))
    intervals = {a: {} for a in arrays}
    cross = {a: {} for a in arrays}
    for a in arrays:
        for b in arrays:
            vals = bootstrap[a, b]
            intervals[a][b] = {
                "interval_95": [float(v) for v in np.quantile(vals, [.025, .975])]
                if len(vals) >= max(20, n_resamples // 2) else None,
                "valid_resamples": len(vals),
            }
            vals = cross_context[a, b]
            cross[a][b] = float(np.mean(vals)) if vals else None
    return {"n_independent_contexts": n, "n_resamples": n_resamples,
            "raw_cosine": raw, "paired_context_bootstrap": intervals,
            "cross_context_split_half_cosine": cross,
            "split_half_reliability": {e: cross[e][e] for e in arrays},
            "interpretation": "Shared value-contrast orientation, not self-access or causation",
            "limitations": "Descriptive raw geometry; shared wording, identity token lengths and small context sample remain"}
