import numpy as np
import pytest

from fedpatrol.learning.aggregation import aggregate, average_models
from fedpatrol.types import FlowCount, InvalidValueError, ModelWeights, Share


def moved(*distances: float) -> list[ModelWeights]:
    return [np.array([1 + distance, 2], dtype=np.float32) for distance in distances]


CURRENT = moved(0)[0]


def sizes_of(*counts: int) -> list[FlowCount]:
    return [FlowCount(count) for count in counts]


def test_two_updates_give_the_weighted_mean() -> None:
    result = aggregate(CURRENT, moved(1, 5), sizes_of(300, 100), Share(0))
    np.testing.assert_allclose(result, [3, 2])
    assert result.dtype == np.float32


def test_similar_updates_are_not_clipped() -> None:
    updates, sizes = moved(-1, 1.2, 0.8, -1.9), sizes_of(1, 2, 3, 4)
    result = aggregate(CURRENT, updates, sizes, Share(0))
    np.testing.assert_allclose(result, average_models(updates, sizes), rtol=1e-6)


def test_a_large_update_is_clipped_to_twice_the_median_norm() -> None:
    result = aggregate(CURRENT, moved(1, 1, 100), sizes_of(1, 1, 1), Share(0))
    np.testing.assert_allclose(result, [1 + 4 / 3, 2], rtol=1e-6)


def test_the_first_average_is_not_clipped() -> None:
    result = average_models(moved(1, 1, 100), sizes_of(1, 1, 1))
    np.testing.assert_allclose(result, [1 + 34, 2], rtol=1e-6)


def test_trimming_drops_the_extremes_of_each_parameter() -> None:
    result = aggregate(CURRENT, moved(-1.5, 1, 1.1, 1.2, 1.9), sizes_of(9, 1, 1, 1, 9), Share(0.2))
    np.testing.assert_allclose(result, [2.1, 2], rtol=1e-6)


def test_few_updates_are_not_trimmed() -> None:
    result = aggregate(CURRENT, moved(1, 1, 1, 2), sizes_of(1, 1, 1, 1), Share(0.4))
    np.testing.assert_allclose(result, [2.25, 2], rtol=1e-6)


def test_the_largest_trim_leaves_the_median() -> None:
    result = aggregate(CURRENT, moved(1, 1.1, 1.3, 1.4, 1.5), sizes_of(1, 1, 1, 1, 1), Share(1))
    np.testing.assert_allclose(result, [2.3, 2], rtol=1e-6)


def test_no_updates_keep_the_current_model() -> None:
    result = aggregate(CURRENT, [], [], Share(0))
    np.testing.assert_array_equal(result, CURRENT)
    assert result is not CURRENT


def test_unchanged_updates_keep_the_current_model() -> None:
    result = aggregate(CURRENT, moved(0, 0, 0), sizes_of(1, 1, 1), Share(0))
    np.testing.assert_array_equal(result, CURRENT)


def test_averaging_needs_flows() -> None:
    with pytest.raises(InvalidValueError, match="at least one flow"):
        average_models(moved(1), sizes_of(0))
