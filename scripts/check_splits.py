#!/usr/bin/env python3
"""Verify scenario-family partitioning with zero paraphrase leakage across splits."""

from __future__ import annotations

from pathlib import Path

from self_knowledge.data_splits import assert_no_family_leakage, split_by_scenario_family
from self_knowledge.utils.io import load_scenarios


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "data/scenarios").glob("*.jsonl")):
        scenarios = load_scenarios(path)
        splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=42)
        assert_no_family_leakage(splits)
        summary = {
            name: (len(items), sorted({s.scenario_family for s in items}))
            for name, items in splits.items()
        }
        print(f"{path.name}: {len(scenarios)} scenarios -> OK (zero leakage)")
        for name, (count, fams) in summary.items():
            print(f"  {name:10s}: {count:2d} scenarios | families={fams}")


if __name__ == "__main__":
    main()
