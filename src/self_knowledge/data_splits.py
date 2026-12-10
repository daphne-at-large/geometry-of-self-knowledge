"""Strict scenario-family partitioning to prevent paraphrase leakage across splits."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from self_knowledge.schemas import Scenario, SplitName


def split_by_scenario_family(
    scenarios: Sequence[Scenario],
    ratios: tuple[float, float, float] = (0.4, 0.3, 0.3),
    seed: int = 42,
) -> dict[SplitName, list[Scenario]]:
    """Partition scenarios into extraction, validation, and evaluation sets by family.

    Guarantees that all paraphrases sharing a ``scenario_family`` land in the exact
    same split.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_family: dict[str, list[Scenario]] = defaultdict(list)
    for sc in scenarios:
        by_family[sc.scenario_family].append(sc)

    families = sorted(by_family.keys())
    if len(families) < 3:
        raise ValueError(
            f"Need at least 3 distinct scenario families to form 3 splits, got {len(families)}"
        )

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(families))

    n = len(shuffled)
    n_ext = max(1, round(n * ratios[0]))
    n_val = max(1, round(n * ratios[1]))
    if n_ext + n_val >= n:
        n_ext = max(1, n - 2)
        n_val = 1

    ext_fams = shuffled[:n_ext]
    val_fams = shuffled[n_ext : n_ext + n_val]
    eval_fams = shuffled[n_ext + n_val :]

    splits: dict[SplitName, list[Scenario]] = {
        "extraction": [s for f in ext_fams for s in by_family[f]],
        "validation": [s for f in val_fams for s in by_family[f]],
        "evaluation": [s for f in eval_fams for s in by_family[f]],
    }
    assert_no_family_leakage(splits)
    return splits


def assert_no_family_leakage(splits: dict[SplitName, Sequence[Scenario]]) -> None:
    """Raise ValueError if any scenario_family appears in more than one split."""
    seen: dict[str, SplitName] = {}
    for split_name, items in splits.items():
        for sc in items:
            prev = seen.get(sc.scenario_family)
            if prev is not None and prev != split_name:
                raise ValueError(
                    f"Family leakage detected: '{sc.scenario_family}' appears in both "
                    f"'{prev}' and '{split_name}'"
                )
            seen[sc.scenario_family] = split_name
