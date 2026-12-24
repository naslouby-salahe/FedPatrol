from itertools import pairwise

import numpy as np
import pytest

from fedpatrol.attacks.dishonesty import add_false_counts, dishonest_sites, overclaimed_cells
from fedpatrol.types import CellCount, DishonestCount, InvalidValueError, SiteCount


@pytest.mark.parametrize("count", [0, 1, 2, 3, 8])
def test_exactly_the_requested_number_of_sites_is_dishonest(count: int) -> None:
    for seed in range(20):
        mask = dishonest_sites(SiteCount(8), DishonestCount(count), np.random.default_rng(seed))
        assert mask.shape == (8,)
        assert np.count_nonzero(mask) == count


def test_a_larger_count_adds_sites_to_the_same_ones() -> None:
    masks = [
        dishonest_sites(SiteCount(8), DishonestCount(count), np.random.default_rng(5))
        for count in range(4)
    ]
    for fewer, more in pairwise(masks):
        assert np.all(more[fewer])


def test_more_dishonest_sites_than_sites_is_rejected() -> None:
    with pytest.raises(InvalidValueError, match="do not fit"):
        dishonest_sites(SiteCount(2), DishonestCount(3), np.random.default_rng(0))


def test_dishonest_sites_overclaim_only_the_attacked_cells() -> None:
    attacked = [np.array([1, 1, 4]), np.array([], dtype=np.int64), np.array([2])]
    claims = overclaimed_cells(np.array([False, True]), attacked, CellCount(6))
    np.testing.assert_array_equal(claims[[0]], np.zeros((1, 6)))
    np.testing.assert_array_equal(np.flatnonzero(claims[[1]]), [1, 2, 4])


def test_nothing_is_overclaimed_without_an_attack() -> None:
    claims = overclaimed_cells(
        np.array([True, True]), [np.array([], dtype=np.int64)] * 2, CellCount(6)
    )
    assert claims.shape == (2, 6)
    assert not np.any(claims)


def test_only_dishonest_sites_report_false_malicious_flows() -> None:
    honest_counts = np.arange(24, dtype=np.float64).reshape(4, 6)
    original = honest_counts.copy()
    dishonest = np.array([True, False, True, False])
    reported = add_false_counts(honest_counts, dishonest, np.random.default_rng(1))
    again = add_false_counts(honest_counts, dishonest, np.random.default_rng(1))
    added = reported - honest_counts
    np.testing.assert_array_equal(honest_counts, original)
    np.testing.assert_array_equal(reported, again)
    np.testing.assert_array_equal(np.flatnonzero(added) // 6, [0, 2])
    np.testing.assert_array_equal(added[added > 0], [5, 5])


def test_false_flows_reach_different_cells() -> None:
    generator = np.random.default_rng(2)
    dishonest = np.array([True])
    cells = {
        int(add_false_counts(np.zeros((1, 6)), dishonest, generator).argmax()) for _ in range(200)
    }
    assert cells == set(range(6))
