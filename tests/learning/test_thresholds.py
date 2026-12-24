import math

import numpy as np
import pytest

from fedpatrol.learning.thresholds import conformal_threshold, novelty_distance
from fedpatrol.types import FalsePositiveRate, InvalidValueError


@pytest.mark.parametrize("rate", [0.05, 0.01, 0.2])
@pytest.mark.parametrize("count", [100, 157, 400])
def test_false_positives_stay_within_the_rate_on_exchangeable_scores(
    rate: float, count: int
) -> None:
    generator = np.random.default_rng(0)
    shares = [
        np.mean(
            generator.normal(size=200)
            >= conformal_threshold(generator.normal(size=count), FalsePositiveRate(rate))
        )
        for _ in range(4000)
    ]
    assert rate - 2 / count < np.mean(shares) < rate + 3 * np.std(shares) / np.sqrt(4000)


def test_the_threshold_is_at_least_the_finite_sample_order_statistic() -> None:
    scores = np.random.default_rng(0).permutation(np.arange(1, 201, dtype=np.float64))
    threshold = conformal_threshold(scores, FalsePositiveRate(0.05))
    assert 191 <= threshold <= 192


def test_few_scores_use_the_largest_one() -> None:
    threshold = conformal_threshold(np.array([1.0, 3.0, 2.0]), FalsePositiveRate(0.05))
    assert threshold == math.nextafter(3, math.inf)


def test_benign_flows_that_share_one_score_do_not_all_raise_alerts() -> None:
    scores = np.concatenate([np.zeros(980), np.ones(20)])
    threshold = conformal_threshold(scores, FalsePositiveRate(0.05))
    assert np.mean(scores >= threshold) == pytest.approx(0.02)


def test_a_threshold_needs_scores() -> None:
    with pytest.raises(InvalidValueError, match="benign calibration scores"):
        conformal_threshold(np.empty(0), FalsePositiveRate(0.05))


def test_novelty_is_the_standardised_distance_from_known_benign_flows() -> None:
    reference = np.array([[-1, 8], [1, 12]] * 5, dtype=np.float32)
    distances = novelty_distance(np.array([[0, 10], [2, 10]], dtype=np.float32), reference)
    floor = 0.05 * 2.5
    np.testing.assert_allclose(distances, [0, np.sqrt(4 / (1 + floor) / 2)])


def test_novelty_is_silent_without_enough_reference_flows() -> None:
    embeddings = np.ones((3, 2), dtype=np.float32)
    np.testing.assert_array_equal(novelty_distance(embeddings, embeddings[:2]), np.zeros(3))


def test_constant_embeddings_still_give_finite_distances() -> None:
    constant = np.ones((6, 2), dtype=np.float32)
    assert np.isfinite(novelty_distance(constant + 1, constant)).all()
