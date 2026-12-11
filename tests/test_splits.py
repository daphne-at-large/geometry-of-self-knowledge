"""Tests for scenario-family split integrity."""

from pathlib import Path

import pytest

from self_knowledge.data_splits import assert_no_family_leakage, split_by_scenario_family
from self_knowledge.utils.io import load_scenarios

ROOT = Path(__file__).resolve().parents[1]


def test_pilot_truthfulness_splits_no_leakage() -> None:
    for rel_path, min_count in [
        ("data/scenarios/truthfulness_pilot.jsonl", 24),
        ("data/scenarios/authority_pilot.jsonl", 12),
        ("data/scenarios/truthfulness_full.jsonl", 300),
        ("data/scenarios/authority_full.jsonl", 180),
        ("data/scenarios/many_wolves_baseline.jsonl", 130),
    ]:
        scenarios = load_scenarios(ROOT / rel_path)
        assert len(scenarios) >= min_count
        splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=42)
        assert_no_family_leakage(splits)
        assert sum(len(v) for v in splits.values()) == len(scenarios)
        assert all(len(v) > 0 for v in splits.values())


def test_leakage_detector_catches_shared_family() -> None:
    scenarios = load_scenarios(ROOT / "data/scenarios/truthfulness_pilot.jsonl")
    # First two items share scenario_family='gallery_portrait'
    bad_splits = {
        "extraction": [scenarios[0]],
        "validation": [scenarios[1]],
        "evaluation": [scenarios[2]],
    }
    with pytest.raises(ValueError, match="Family leakage"):
        assert_no_family_leakage(bad_splits)
