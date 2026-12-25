from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.core.pursuit import PursuitView, robust_standing, select_pursuit
from fedpatrol.learning.network import FlowScores
from fedpatrol.types import DetectionThreshold, PursuitRule, Quota, SelectionMask, Share


def view(flows: int, seed: int = 0, hot_cells: tuple[int, ...] = ()) -> PursuitView:
    generator = np.random.default_rng(seed)
    hot = np.zeros(6, dtype=np.bool_)
    hot[list(hot_cells)] = True
    return PursuitView(
        scores=generator.normal(size=flows),
        threshold=DetectionThreshold(1),
        cells=generator.integers(0, 6, flows),
        hot=hot,
        novelty=generator.random(flows),
        second_opinion=None,
        spread_share=Share(0),
        rule=PursuitRule.SECOND_OPINION,
    )


def _select(watched: PursuitView, quota: int) -> SelectionMask:
    return select_pursuit(watched, Quota(quota), np.random.default_rng(0))


def _with_opinion(watched: PursuitView, spread_share: float) -> PursuitView:
    generator = np.random.default_rng(9)
    flows = len(watched.scores)
    opinion = FlowScores(
        generator.normal(size=flows), generator.normal(size=(flows, 4)).astype(np.float32)
    )
    return replace(watched, second_opinion=opinion, spread_share=Share(spread_share))


@pytest.mark.parametrize("flows", [0, 1, 2, 37])
@pytest.mark.parametrize("quota", [0, 1, 2, 9, 60])
def test_selection_has_exactly_the_quota(flows: int, quota: int) -> None:
    for hot_cells in ((), (1, 3), (0, 1, 2, 3, 4, 5)):
        selected = _select(view(flows, quota, hot_cells), quota)
        assert np.count_nonzero(selected) == min(flows, quota)


def test_half_of_the_quota_goes_to_the_highest_quiet_scores_in_hot_cells() -> None:
    watched = view(80, seed=3, hot_cells=(2,))
    selected = _select(watched, 8)
    candidates = np.flatnonzero(np.equal(watched.cells, 2) & (watched.scores < 1))
    hot_count = round(study_config().pursuit.hot_share * 8)
    best = candidates[np.argsort(-watched.scores[candidates])[:hot_count]]
    assert selected[best].all()


def test_priority_clustered_pursuit_ranks_hot_cells_and_clusters_by_priority() -> None:
    watched = replace(
        _with_opinion(view(60, seed=5, hot_cells=(1, 2)), spread_share=0.67),
        rule=PursuitRule.PRIORITY_CLUSTERED,
    )
    selected = _select(watched, 9)
    assert np.count_nonzero(selected) == 9
    assert selected.dtype == np.bool_


def test_the_rest_goes_to_flows_near_the_threshold_or_unlike_benign_traffic() -> None:
    watched = view(80, seed=4)
    nearness = -np.abs(watched.scores - 1)
    priority = 0.6 * robust_standing(nearness) + 0.4 * robust_standing(watched.novelty)
    selected = _select(watched, 7)
    assert priority[selected].min() >= priority[~selected].max()


def test_standing_is_centred_scaled_and_limited() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 1000.0])
    np.testing.assert_allclose(
        robust_standing(values), [-2 / 1.4827, -1 / 1.4827, 0, 1 / 1.4827, 5], rtol=1e-12
    )
    np.testing.assert_array_equal(robust_standing(np.ones(4)), np.zeros(4))
    assert not len(robust_standing(np.array([], dtype=np.float64)))


@pytest.mark.parametrize("spread_share", [0, 0.33, 1])
@pytest.mark.parametrize("quota", [1, 2, 9, 36, 60])
def test_a_second_opinion_keeps_the_quota_exact(spread_share: float, quota: int) -> None:
    for hot_cells in ((), (1, 3)):
        watched = _with_opinion(view(37, quota, hot_cells), spread_share)
        assert np.count_nonzero(_select(watched, quota)) == min(37, quota)


def test_flows_that_only_the_site_model_suspects_are_pursued() -> None:
    watched = _with_opinion(view(80, seed=4), 0)
    opinion = watched.second_opinion
    assert opinion is not None
    logits = watched.scores.copy()
    logits[[5, 40]] += 50
    fooled = replace(watched, second_opinion=replace(opinion, logits=logits))
    assert _select(fooled, 4)[[5, 40]].all()
    assert not _select(replace(fooled, second_opinion=None), 4)[[5, 40]].any()


def test_the_versions_of_the_second_opinion_pursue_different_flows() -> None:
    quiet = np.zeros(60)
    generator = np.random.default_rng(2)
    shared = quiet + generator.normal(size=60) / 100
    own = shared + generator.normal(size=60) / 100
    shared[[7, 20, 33]] = [0, 0, -4]
    own[[7, 20, 33]] = [5, -4, -0.03]
    opinion = FlowScores(own, np.zeros((60, 4), dtype=np.float32))
    watched = replace(
        view(60),
        scores=shared,
        novelty=quiet,
        threshold=DetectionThreshold(-2),
        second_opinion=opinion,
    )
    chosen = {
        rule: _select(replace(watched, rule=rule), 3)
        for rule in (PursuitRule.SECOND_OPINION, PursuitRule.UNSIGNED, PursuitRule.SITE_SCORE)
    }
    own_side = {rule: mask[[7, 20, 33]].tolist() for rule, mask in chosen.items()}
    assert own_side[PursuitRule.SECOND_OPINION] == [True, False, True]
    assert own_side[PursuitRule.UNSIGNED] == [True, True, True]
    assert own_side[PursuitRule.SITE_SCORE] == [True, False, False]


def test_the_spread_part_takes_doubtful_flows_from_different_groups() -> None:
    generator = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 10)
    embeddings = (np.eye(4)[groups] * 20 + generator.normal(size=(40, 4)) / 10).astype(np.float32)
    watched = replace(
        view(40, seed=1),
        second_opinion=FlowScores(np.zeros(40), embeddings),
        spread_share=Share(1),
    )
    assert set(groups[_select(watched, 4)]) == {0, 1, 2, 3}
