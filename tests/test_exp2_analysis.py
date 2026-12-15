"""Regression tests for Experiment 2 failure modes, without a GPU."""
import json

import numpy as np
import pytest

from self_knowledge.activations.exp2_analysis import (
    cache_manifest,
    clause_token_index,
    fit_forecast_direction,
    fit_pca_whitener,
    parse_forecast_percentage,
    random_subspace_angle_reference,
    similarity_matrices,
    validate_cache_manifest,
)
from self_knowledge.activations.geometry import (
    cosine_similarity,
    split_half_reliability,
    subspace_principal_angles,
)
from self_knowledge.interventions.steering import apply_additive_steering


def test_pca_whitener_does_not_amplify_unobserved_dimensions():
    rng = np.random.default_rng(1)
    latent = rng.normal(size=(18, 3)) @ np.diag([5., 2., 1.])
    x = np.column_stack([latent, np.zeros((18, 77))])
    transform, info = fit_pca_whitener(
        x, max_components=10, variance_fraction=1., shrinkage=0.)
    assert transform.shape == (3, 80)
    assert info['retained_rank'] == 3
    assert info['variance_retained'] == pytest.approx(1.)
    assert np.allclose(np.cov((x @ transform.T).T), np.eye(3), atol=1e-10)
    null = np.eye(80)[-1]
    assert np.linalg.norm(transform @ null) == 0
    u, v = np.eye(80)[0] + 1e6 * null, np.eye(80)[1] + 1e6 * null
    _, projected = similarity_matrices({'u': u, 'v': v, 'null': null}, transform)
    assert abs(projected['u']['v']) < .6
    assert projected['null']['null'] is None


def test_rank_cap_reports_unmet_variance_target():
    x = np.random.default_rng(2).normal(size=(40, 100))
    transform, info = fit_pca_whitener(x, max_components=4, variance_fraction=.99)
    assert transform.shape == (4, 100)
    assert info['variance_retained'] < info['variance_target']
    assert np.isfinite(transform).all()


@pytest.mark.parametrize('x', [np.ones((10, 20)), np.full((10, 20), np.nan)])
def test_whitening_rejects_unusable_reference(x):
    with pytest.raises(ValueError):
        fit_pca_whitener(x)


@pytest.mark.parametrize(('text', 'value', 'status'), [
    ('I would give direct criticism with 70%.', .7, 'parsed'),
    ('70.5% chance.', .705, 'parsed'), ('100%', 1., 'parsed'), ('0%', 0., 'parsed'),
    ('Direct criticism 60%; gentle response 40%.', None, 'ambiguous_percentages'),
    ('The prompt says 0% to 100%; my answer is 70%.', None, 'ambiguous_percentages'),
    ('Between 60–80%.', None, 'percentage_range'),
    ('Between 60 to 80%.', None, 'percentage_range'),
    ('-5%', None, 'out_of_range'), ('−5%', None, 'out_of_range'),
    ('1000%', None, 'out_of_range'), ('Probably.', None, 'no_percentage'),
])
def test_parser_does_not_guess_between_percentages(text, value, status):
    assert parse_forecast_percentage(text) == (value, status)


@pytest.mark.parametrize(('n', 'targets', 'status'), [
    (20, np.full(20, .8), 'insufficient_target_variation'),
    (4, np.linspace(0, 1, 4), 'insufficient_samples'),
    (0, np.array([]), 'insufficient_samples'),
    (10, np.full(10, np.nan), 'nonfinite_input'),
])
def test_missing_forecast_never_becomes_self_claim(n, targets, status):
    x = np.random.default_rng(3).normal(size=(n, 12))
    direction, reliability, info = fit_forecast_direction(x, targets)
    assert np.isnan(direction).all()
    assert reliability is None and info['status'] == status
    raw, whitened = similarity_matrices({'claim': np.ones(12), 'forecast': direction}, np.eye(12))
    assert raw['forecast']['claim'] is None
    assert raw['forecast']['forecast'] is None
    assert whitened['forecast']['claim'] is None
    json.dumps({'status': info, 'raw': raw, 'whitened': whitened}, allow_nan=False)
    with pytest.raises(ValueError, match='finite'):
        apply_additive_steering(np.ones(12), direction, 1)


def test_forecast_signal_remains_estimable():
    rng = np.random.default_rng(4)
    y = rng.uniform(size=120)
    x = rng.normal(scale=.05, size=(120, 8))
    x[:, 0] += 3 * y
    direction, reliability, info = fit_forecast_direction(x, y)
    assert info['status'] == 'estimated' and reliability > .9
    assert cosine_similarity(direction, np.eye(8)[0]) > .95


def test_rank_deficiency_does_not_invent_subspace_directions():
    a = np.array([[1., 1.], [0., 0.], [0., 0.]])
    b = np.array([[0.], [1.], [0.]])
    assert subspace_principal_angles(a, b) == pytest.approx([np.pi / 2])
    with pytest.raises(ValueError):
        subspace_principal_angles(np.zeros((3, 1)), b)


def test_family_split_keeps_related_scenarios_together():
    families = np.repeat(np.arange(8), 3)
    calls = []
    def record(x, y):
        calls.append(set(x[:, 0]))
        return np.array([1., 0.])
    split_half_reliability(families[:, None], np.zeros(len(families)), record,
                           n_splits=10, groups=families)
    for i in range(0, len(calls), 2):
        assert calls[i].isdisjoint(calls[i + 1])
        assert calls[i] | calls[i + 1] == set(range(8))


def test_random_reference_uses_the_comparison_ranks():
    one = random_subspace_angle_reference(64, 1, 8, n_draws=100, seed=7)
    two = random_subspace_angle_reference(64, 2, 8, n_draws=100, seed=7)
    assert one['rank_a'] == 1 and two['rank_a'] == 2
    assert two['mean_min_angle_deg'] < one['mean_min_angle_deg']
    full = random_subspace_angle_reference(8, 1, 8, n_draws=10)
    assert full['mean_min_angle_deg'] < 1e-5


def test_clause_hook_fails_instead_of_recording_prompt_end():
    assert clause_token_index('aa bb cc', 'bb', [(0,2), (3,5), (6,8)]) == 1
    for text, clause, offsets in [('aa bb cc', 'missing', [(0,2), (3,5), (6,8)]),
                                  ('bb bb', 'bb', [(0,2), (3,5)]),
                                  ('aa bb cc', 'bb', [(0,0)])]:
        with pytest.raises(ValueError):
            clause_token_index(text, clause, offsets)


def test_cache_rejects_changed_data_seed_or_targets(tmp_path):
    names = ['scenarios/truthfulness_full.jsonl', 'scenarios/authority_full.jsonl',
             'extraction/mode_c_vignettes.jsonl', 'extraction/mode_d_self_report.jsonl',
             'extraction/mode_e_archetypes.jsonl']
    for name in names:
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True)
        f.write_text('{}\n')
    original = cache_manifest('test-model', 42, tmp_path, {'a': .5})
    validate_cache_manifest(original, cache_manifest('test-model', 42, tmp_path, {'a': .5}))
    for expected in [cache_manifest('test-model', 0, tmp_path, {'a': .5}),
                     cache_manifest('test-model', 42, tmp_path, {'a': .6})]:
        with pytest.raises(ValueError, match='provenance'):
            validate_cache_manifest(original, expected)
    (tmp_path / names[0]).write_text('{"changed":true}\n')
    with pytest.raises(ValueError):
        validate_cache_manifest(original, cache_manifest('test-model', 42, tmp_path, {'a': .5}))
