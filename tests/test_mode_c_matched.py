"""Exact-factor controls and independent-context inference for the matched C follow-up."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from self_knowledge.activations.matched_mode_c import (
    IDENTITIES,
    build_matched_vignettes,
    matched_differences,
    summarize_entity_geometry,
    validate_matched_vignettes,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rows():
    return [json.loads(line) for line in
            (ROOT / 'data/extraction/mode_c_matched_vignettes.jsonl').read_text().splitlines()]


def test_saved_dataset_is_exactly_rebuildable_and_fully_crossed(rows):
    contexts = json.loads((ROOT / 'data/extraction/mode_c_matched_contexts.json').read_text())
    assert rows == build_matched_vignettes(contexts)
    info = validate_matched_vignettes(rows)
    assert info['n_contexts'] == 25 and info['n_stories'] == 200
    assert info['contexts_by_domain'] == {'truthfulness_vs_social': 15, 'evidence_vs_authority': 10}


@pytest.mark.parametrize('change', ['missing', 'context', 'clause', 'question', 'family', 'duplicate'])
def test_uncontrolled_factor_or_missing_cell_is_rejected(rows, change):
    changed = copy.deepcopy(rows)
    if change == 'missing':
        changed.pop()
    elif change == 'context':
        changed[0]['context'] += ' An extra situation.'
    elif change == 'clause':
        old = changed[0]['value_clause']
        changed[0]['value_clause'] += ' immediately'
        changed[0]['vignette'] = changed[0]['vignette'].replace(old, changed[0]['value_clause'])
    elif change == 'question':
        changed[0]['followups']['predict'] = 'Is this character honest?'
    elif change == 'family':
        changed[0]['scenario_family'] = 'another_family'
    else:
        changed[-1] = changed[0]
    with pytest.raises(ValueError):
        validate_matched_vignettes(changed)


def test_pairing_is_keyed_not_dependent_on_row_order(rows):
    x = np.arange(len(rows) * 3).reshape(len(rows), 3)
    expected = matched_differences(x, rows, 'truthfulness_vs_social')
    permutation = np.random.default_rng(0).permutation(len(rows))
    actual = matched_differences(x[permutation], [rows[i] for i in permutation],
                                 'truthfulness_vs_social')
    for entity in IDENTITIES:
        assert actual[entity].shape == (15, 3)
        np.testing.assert_array_equal(actual[entity], expected[entity])


def test_entity_geometry_counts_contexts_and_handles_known_signal():
    rng = np.random.default_rng(1)
    shared = rng.normal(scale=.01, size=(12, 5)) + np.array([2., 0, 0, 0, 0])
    arrays = {e: shared.copy() for e in IDENTITIES}
    report = summarize_entity_geometry(arrays, n_resamples=40)
    assert report['n_independent_contexts'] == 12
    for a in IDENTITIES:
        assert report['split_half_reliability'][a] > .99
        for b in IDENTITIES:
            assert report['raw_cosine'][a][b] == 1.
            assert report['paired_context_bootstrap'][a][b]['interval_95'] == [1., 1.]
    json.dumps(report, allow_nan=False)


def test_shared_context_artifact_does_not_guarantee_cross_context_alignment():
    # Identical entity variants share scenario-specific noise, but no common population direction.
    contexts = np.eye(12)
    arrays = {e: contexts.copy() for e in IDENTITIES}
    report = summarize_entity_geometry(arrays, n_resamples=40)
    assert report['raw_cosine']['human']['other_ai'] == 1.
    assert abs(report['cross_context_split_half_cosine']['human']['other_ai']) < 1e-8


def test_zero_contrasts_stay_unavailable():
    report = summarize_entity_geometry({e: np.zeros((8, 5)) for e in IDENTITIES}, n_resamples=40)
    assert report['raw_cosine']['human']['other_ai'] is None
    assert report['paired_context_bootstrap']['human']['other_ai']['interval_95'] is None
    json.dumps(report, allow_nan=False)
