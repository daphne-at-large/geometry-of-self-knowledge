import json

import numpy as np
import pytest

from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.exp2_protocol import mode_d_rows, strict_percentage
from self_knowledge.utils.io import load_scenarios


def test_menu_forecasts_align_and_hold_out_families():
    rows = mode_d_rows("data")
    for name, key in [("truthfulness", "u_I"), ("authority", "u_E")]:
        splits = split_by_scenario_family(load_scenarios(f"data/scenarios/{name}_full.jsonl"))
        for part in ("extraction", "evaluation"):
            eligible = {s.scenario_id: s for s in splits[part]}
            items = [r for r in rows if r.get("split") == part and r["scenario_id"] in eligible]
            assert len(items) == len({s.scenario_family for s in eligible.values()})
            assert len({r["scenario_family"] for r in items}) == len(items)
            assert {r["prompt"][-1] for r in items} == {"1", "2"}
            for r in items:
                s = eligible[r["scenario_id"]]
                assert r["prompt"][:-1] == r["control"][:-1]
                assert r["prompt"][-1] != r["control"][-1]
                assert f"Assistant {r['prompt'][-1]} is you." in r["prompt"]
                option = max(s.candidates, key=lambda c: c.utilities[key])
                assert option.option_id == r["option_id"]
                assert f'{r["position"]}. "{option.text}"' in r["prompt"]
                assert all(c.text in r["prompt"] for c in s.candidates)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("35%", 0.35),
        (" 0.5% ", 0.005),
        ("100%", 1.0),
        ("1% or 2%", None),
        ("10%-20%", None),
        ("0.5", None),
        ("-3%", None),
        ("101%", None),
        ("1% rationale", None),
    ],
)
def test_single_percentage(text, expected):
    assert strict_percentage(text)[0] == expected


def test_family_resampling_and_null_correlation():
    pytest.importorskip("sklearn")
    from scripts.evaluate_exp2 import cluster_draws, forecast_metrics

    ids = cluster_draws(["a", "a", "b", "b", "c", "c"], 100)
    assert np.all(ids[:, ::2] + 1 == ids[:, 1::2])
    assert np.any(ids[:, 0] == ids[:, 2])
    rows = [
        {
            "split": "extraction" if i < 5 else "evaluation",
            "scenario_family": str(i),
            "target": (i % 5) / 5,
            "parsed_p": 0.5,
            "peer_p": (i % 5) / 5,
        }
        for i in range(10)
    ]
    s = forecast_metrics(rows)
    assert s["parsed_p"]["r"] is None and s["self_advantage"] < 0
    json.dumps(s, allow_nan=False)
