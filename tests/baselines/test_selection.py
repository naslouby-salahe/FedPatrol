from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from fedpatrol.baselines.selection import Selection, WindowView, select_flows
from fedpatrol.config import study_config
from fedpatrol.learning.network import FlowScores
from fedpatrol.types import (
    DetectionThreshold,
    InvalidValueError,
    Method,
    Quota,
    ScoreVector,
)

CELLS = 12
RANDOM = (
    Method.LOCAL_PATROL,
    Method.RANDOM_PATROL,
    Method.CELL_COVERAGE,
    Method.NOVELTY_SAMPLING,
    Method.SCORE_AND_RANDOM,
)
DETERMINISTIC = (
    Method.LOGO,
    Method.KAFAL,
    Method.CELEST,
    Method.FEDMADS,
    Method.IFAL,
    Method.SCORE_RANKING,
)
BUDGETED = (*RANDOM, *DETERMINISTIC)


def _local(logits: ScoreVector, embeddings: NDArray[np.float64]) -> FlowScores:
    return FlowScores(logits, embeddings.astype(np.float32))


def _window(flows: int, seed: int = 0) -> WindowView:
    generator = np.random.default_rng(seed)
    return WindowView(
        scores=generator.normal(-2, 3, flows),
        cells=generator.integers(0, CELLS - 2, flows),
        hot=generator.random(CELLS) < 0.3,
        threshold=DetectionThreshold(1.0),
        novelty=generator.gamma(2, 1, flows),
        visits=generator.integers(0, 40, CELLS).astype(np.float64),
        local=_local(generator.normal(-2, 3, flows), generator.normal(size=(flows, 8))),
        shared_embeddings=generator.normal(size=(flows, 8)).astype(np.float32),
        anomaly=generator.gamma(2, 1, flows),
    )


def _select(method: Method, view: WindowView, quota: int, seed: int = 0) -> Selection:
    return select_flows(method, view, Quota(quota), np.random.default_rng(seed))


@pytest.mark.parametrize("method", BUDGETED)
def test_every_method_inspects_exactly_the_quota(method: Method) -> None:
    generator = np.random.default_rng(7)
    for seed in range(15):
        flows = int(generator.integers(1, 400))
        quota = int(generator.integers(0, max(2, flows // 5)))
        chosen = _select(method, _window(flows, seed), quota, seed)
        assert np.count_nonzero(chosen.mask) == min(quota, flows)
        assert chosen.inclusion.shape == (flows,)
        assert chosen.cell_rates.shape == (CELLS,)
        for rates in (chosen.inclusion, chosen.cell_rates):
            assert np.all((rates >= 0) & (rates <= 1))
        np.testing.assert_allclose(np.sum(chosen.inclusion), min(quota, flows), atol=1e-6)
        assert np.all(chosen.inclusion[chosen.mask] > 0)
        assert np.all(chosen.mask[chosen.inclusion == 1])


@pytest.mark.parametrize("method", BUDGETED)
@pytest.mark.parametrize("flows", [0, 1, 2, 3])
def test_tiny_windows_are_inspected_up_to_the_quota(method: Method, flows: int) -> None:
    for quota in range(5):
        chosen = _select(method, _window(flows), quota)
        assert np.count_nonzero(chosen.mask) == min(quota, flows)


@pytest.mark.filterwarnings("ignore:Number of distinct clusters")
@pytest.mark.parametrize("method", BUDGETED)
def test_identical_flows_still_give_the_exact_quota(method: Method) -> None:
    view = replace(
        _window(60),
        scores=np.zeros(60),
        cells=np.zeros(60, dtype=np.int64),
        novelty=np.zeros(60),
        local=_local(np.zeros(60), np.zeros((60, 8))),
        shared_embeddings=np.zeros((60, 8), dtype=np.float32),
        anomaly=np.zeros(60),
    )
    assert np.count_nonzero(_select(method, view, 7).mask) == 7


@pytest.mark.parametrize("method", BUDGETED)
def test_a_selection_depends_only_on_its_generator(method: Method) -> None:
    view = _window(300)
    first, again = _select(method, view, 15, 3), _select(method, view, 15, 3)
    np.testing.assert_array_equal(first.mask, again.mask)
    np.testing.assert_array_equal(first.inclusion, again.inclusion)
    np.testing.assert_array_equal(first.cell_rates, again.cell_rates)


@pytest.mark.parametrize("method", DETERMINISTIC)
def test_ranked_selections_record_certain_inclusion(method: Method) -> None:
    chosen = _select(method, _window(300), 15)
    np.testing.assert_array_equal(chosen.inclusion, chosen.mask.astype(np.float64))


@pytest.mark.parametrize("method", RANDOM)
def test_recorded_probabilities_match_how_often_flows_are_inspected(method: Method) -> None:
    view = _window(60)
    generator = np.random.default_rng(0)
    draws = 2000
    counts = np.zeros(60)
    expected = select_flows(method, view, Quota(12), generator).inclusion
    for _ in range(draws):
        counts += select_flows(method, view, Quota(12), generator).mask
    error = np.sqrt(np.maximum(expected * (1 - expected), 0) / draws)
    assert np.all(np.abs(counts / draws - expected) <= 5 * error + 1e-9)


def test_the_references_inspect_nothing_or_everything() -> None:
    view = _window(50)
    for method, expected in ((Method.STATIC_MODEL, 0), (Method.FULL_INSPECTION, 1)):
        chosen = _select(method, view, 5)
        for values in (chosen.mask, chosen.inclusion, chosen.cell_rates):
            np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize("method", [Method.FEDPATROL, Method.CENTRALIZED_TREES])
def test_methods_without_a_window_rule_are_rejected(method: Method) -> None:
    with pytest.raises(InvalidValueError, match="no rule"):
        _select(method, _window(50), 5)


def test_score_ranking_takes_the_highest_scores() -> None:
    view = _window(100)
    chosen = _select(Method.SCORE_RANKING, view, 10)
    assert np.min(view.scores[chosen.mask]) > np.max(view.scores[~chosen.mask])


def test_score_and_random_always_takes_the_top_share() -> None:
    view = _window(100)
    chosen = _select(Method.SCORE_AND_RANDOM, view, 10)
    top = np.argsort(-view.scores)[:7]
    assert np.all(chosen.mask[top])
    np.testing.assert_allclose(np.delete(chosen.inclusion, top), 3 / 93)
    np.testing.assert_allclose(chosen.cell_rates[-2:], 3 / 93)


def test_clustering_spreads_inspections_and_prefers_uncertain_flows() -> None:
    generator = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 25)
    centers = 100 * np.eye(4, dtype=np.float32)
    embeddings = centers[groups] + generator.normal(size=(100, 4)).astype(np.float32)
    scores = generator.uniform(1, 50, 100)
    view = replace(
        _window(100), local=_local(np.zeros(100), embeddings.astype(np.float64)), scores=scores
    )
    chosen = _select(Method.LOGO, view, 4)
    np.testing.assert_array_equal(np.sort(groups[chosen.mask]), np.arange(4))
    for group in range(4):
        members = np.isin(groups, [group])
        np.testing.assert_array_equal(scores[members & chosen.mask], np.min(scores[members]))


def test_disagreement_between_local_and_shared_models_is_inspected() -> None:
    local = np.full(50, -8.0)
    local[[3, 17]] = 8.0
    view = replace(_window(50), scores=np.full(50, -8.0), local=_local(local, np.zeros((50, 8))))
    chosen = _select(Method.KAFAL, view, 2)
    np.testing.assert_array_equal(np.flatnonzero(chosen.mask), [3, 17])


@pytest.mark.parametrize("method", [Method.KAFAL, Method.LOGO, Method.FEDMADS, Method.IFAL])
def test_local_models_are_required(method: Method) -> None:
    with pytest.raises(InvalidValueError, match="trained at the site"):
        _select(method, replace(_window(50), local=None), 5)


def test_clustering_uses_one_cluster_for_each_inspection() -> None:
    generator = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 10)
    embeddings = 100 * np.eye(30)[groups] + generator.normal(size=(300, 30))
    view = replace(_window(300), local=_local(np.zeros(300), embeddings))
    chosen = _select(Method.LOGO, view, 30)
    assert len(np.unique(groups[chosen.mask])) >= 28


def test_clustering_ignores_flows_the_local_model_is_sure_about() -> None:
    generator = np.random.default_rng(0)
    logits = np.where(np.arange(100) < 90, 12.0, 0.0)
    embeddings = generator.normal(size=(100, 4))
    view = replace(_window(100), local=_local(logits, embeddings))
    chosen = _select(Method.LOGO, view, 5)
    assert np.count_nonzero(chosen.mask[90:]) >= 4


def test_novelty_sampling_prefers_distant_flows_and_keeps_a_floor() -> None:
    novelty = np.random.default_rng(0).random(200)
    novelty[:10] = 50
    chosen = _select(Method.NOVELTY_SAMPLING, replace(_window(200), novelty=novelty), 20)
    assert np.mean(chosen.inclusion[:10]) > 1.5 * np.mean(chosen.inclusion[10:])
    floor = study_config().patrol.floor_share * 20 / 200
    assert np.all(chosen.inclusion >= floor - 1e-12)
    np.testing.assert_allclose(chosen.cell_rates[-2:], floor)


def test_cell_coverage_visits_the_least_visited_cells_most() -> None:
    cells = np.repeat(np.arange(3), 100)
    visits = np.array([0.0, 9.0, 99.0, 0.0, *[9.0] * (CELLS - 4)])
    chosen = _select(Method.CELL_COVERAGE, replace(_window(300), cells=cells, visits=visits), 20)
    rates = chosen.cell_rates
    assert np.all(np.diff(rates[:3]) < 0)
    assert np.all(rates > 0)
    np.testing.assert_allclose(rates[[3]], rates[[0]])
    np.testing.assert_allclose(rates[4:], np.repeat(rates[[1]], CELLS - 4))


def test_random_patrol_treats_all_cells_alike() -> None:
    chosen = _select(Method.RANDOM_PATROL, _window(300), 20)
    np.testing.assert_allclose(chosen.cell_rates, 10 / 290)
    assert np.count_nonzero(np.isin(chosen.inclusion, [1])) == 10


def test_local_patrol_favours_rare_cells() -> None:
    cells = np.repeat(np.arange(2), [280, 20])
    chosen = _select(Method.LOCAL_PATROL, replace(_window(300), cells=cells), 20)
    assert np.diff(chosen.cell_rates[:2]).item() > 0


def test_conformal_deferral_meets_the_budget_only_on_average() -> None:
    view = _window(600)
    chosen = [_select(Method.CONFORMAL_DEFERRAL, view, 30, seed) for seed in range(400)]
    used = [np.count_nonzero(selection.mask) for selection in chosen]
    assert max(used) > 30 > min(used)
    assert np.mean(used) == pytest.approx(chosen[0].inclusion.sum(), abs=1)
    calibration = study_config().baselines.conformal_deferral.calibration_flows
    assert chosen[0].inclusion[:calibration].mean() <= 0.05


def test_conformal_deferral_prefers_high_scores_and_keeps_a_floor() -> None:
    view = _window(600)
    inclusion = _select(Method.CONFORMAL_DEFERRAL, view, 30).inclusion
    assert np.all(np.diff(inclusion[np.argsort(view.scores)]) >= 0)
    assert inclusion.min() == pytest.approx(study_config().patrol.floor_share * 0.05)


def test_conformal_deferral_keeps_only_the_floor_when_it_sees_too_few_flows() -> None:
    chosen = _select(Method.CONFORMAL_DEFERRAL, _window(10), 1)
    np.testing.assert_allclose(chosen.inclusion, 0.03, atol=1e-6)


def test_celest_combines_global_scores_and_local_anomaly() -> None:
    scores = np.arange(50, dtype=np.float64)
    anomaly = np.zeros(50)
    anomaly[[2, 5, 8]] = 100.0
    view = replace(_window(50), scores=scores, anomaly=anomaly)
    chosen = _select(Method.CELEST, view, 6)
    assert chosen.mask[[47, 48, 49, 2, 5, 8]].all()
    fallback = _select(Method.CELEST, replace(view, anomaly=None, novelty=anomaly), 6)
    np.testing.assert_array_equal(fallback.mask, chosen.mask)
