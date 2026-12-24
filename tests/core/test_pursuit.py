import numpy as np
import pytest

from fedpatrol.core.pursuit import PursuitView, robust_standing, select_pursuit
from fedpatrol.types import DetectionThreshold, Quota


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
    )


@pytest.mark.parametrize("flows", [0, 1, 2, 37])
@pytest.mark.parametrize("quota", [0, 1, 2, 9, 60])
def test_selection_has_exactly_the_quota(flows: int, quota: int) -> None:
    for hot_cells in ((), (1, 3), (0, 1, 2, 3, 4, 5)):
        selected = select_pursuit(view(flows, quota, hot_cells), Quota(quota))
        assert np.count_nonzero(selected) == min(flows, quota)


def test_half_of_the_quota_goes_to_the_highest_quiet_scores_in_hot_cells() -> None:
    watched = view(80, seed=3, hot_cells=(2,))
    selected = select_pursuit(watched, Quota(8))
    candidates = np.flatnonzero(np.equal(watched.cells, 2) & (watched.scores < 1))
    best = candidates[np.argsort(-watched.scores[candidates])[:4]]
    assert selected[best].all()


def test_the_rest_goes_to_flows_near_the_threshold_or_unlike_benign_traffic() -> None:
    watched = view(80, seed=4)
    nearness = -np.abs(watched.scores - 1)
    priority = 0.6 * robust_standing(nearness) + 0.4 * robust_standing(watched.novelty)
    selected = select_pursuit(watched, Quota(7))
    assert priority[selected].min() >= priority[~selected].max()


def test_standing_is_centred_scaled_and_limited() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 1000.0])
    np.testing.assert_allclose(
        robust_standing(values), [-2 / 1.4827, -1 / 1.4827, 0, 1 / 1.4827, 5], rtol=1e-12
    )
    np.testing.assert_array_equal(robust_standing(np.ones(4)), np.zeros(4))
    assert not len(robust_standing(np.array([], dtype=np.float64)))
