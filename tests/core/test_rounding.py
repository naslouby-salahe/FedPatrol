import math
from array import array

import numpy as np
import pytest

from fedpatrol.core.rounding import draw_exact, estimate_missed, exact_quota
from fedpatrol.types import (
    InclusionVector,
    InvalidValueError,
    Quota,
    ScoreVector,
    SelectionMask,
    Share,
)


def bisected_quota(weights: ScoreVector, quota: int, floor: float) -> InclusionVector:
    lowest = min(floor, quota / len(weights))
    low, high = -60.0, 60.0
    for _ in range(200):
        middle = (low + high) / 2
        if np.sum(np.clip(math.exp(middle) * weights, lowest, 1)) < quota:
            low = middle
        else:
            high = middle
    return np.clip(math.exp(high) * weights, lowest, 1)


def pairwise_draw(inclusion: InclusionVector, generator: np.random.Generator) -> SelectionMask:
    rates = array("d", inclusion.tobytes())
    undecided = np.flatnonzero((inclusion > 0) & (inclusion < 1)).astype(np.int64)
    waiting = array("q", generator.permutation(undecided).tobytes())
    draws = iter(array("d", generator.random(max(len(waiting) - 1, 0)).tobytes()))
    while len(waiting) >= 2:
        first, second = waiting.pop(), waiting.pop()
        raised = min(1 - rates[first], rates[second])
        lowered = min(rates[first], 1 - rates[second])
        if next(draws) < lowered / (raised + lowered):
            rates[first], rates[second] = rates[first] + raised, rates[second] - raised
            waiting.append(first if rates[first] < 1 - 1e-12 else second)
        else:
            rates[first], rates[second] = rates[first] - lowered, rates[second] + lowered
            waiting.append(second if rates[second] < 1 - 1e-12 else first)
    return np.array(rates) > 0.5


@pytest.mark.parametrize("seed", range(4))
def test_random_cases_meet_the_quota_exactly(seed: int) -> None:
    generator = np.random.default_rng(seed)
    for _ in range(150):
        flows = int(generator.integers(1, 200))
        quota = int(generator.integers(0, flows + 3))
        weights = generator.random(flows) ** generator.integers(1, 8)
        floor = Share(generator.random() * quota / (flows + quota))
        inclusion = exact_quota(weights, Quota(quota), floor)
        assert inclusion.sum() == pytest.approx(min(quota, flows), abs=1e-9)
        assert inclusion.min() >= min(floor, quota / flows)
        assert inclusion.max() <= 1
        assert draw_exact(inclusion, generator).sum() == min(quota, flows)


@pytest.mark.parametrize("seed", range(4))
def test_direct_solution_matches_a_plain_bisection(seed: int) -> None:
    generator = np.random.default_rng(seed)
    for _ in range(25):
        flows = int(generator.integers(2, 150))
        quota = int(generator.integers(1, flows))
        weights = generator.integers(1, 30, flows) / 30
        floor = Share(generator.random() * quota / flows)
        np.testing.assert_allclose(
            exact_quota(weights, Quota(quota), floor),
            bisected_quota(weights, quota, floor),
            atol=1e-11,
        )


def test_quota_edge_cases() -> None:
    weights = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(exact_quota(weights, Quota(0), Share(0.1)), np.zeros(3))
    np.testing.assert_array_equal(exact_quota(weights, Quota(3), Share(0.1)), np.ones(3))
    np.testing.assert_array_equal(exact_quota(weights, Quota(9), Share(0.1)), np.ones(3))
    np.testing.assert_allclose(exact_quota(weights, Quota(2), Share(0)), [0.5, 0.5, 1])
    np.testing.assert_allclose(exact_quota(weights, Quota(1), Share(1)), np.full(3, 1 / 3))
    assert not len(exact_quota(weights[:0], Quota(2), Share(0)))
    generator = np.random.default_rng(0)
    assert not len(draw_exact(weights[:0], generator))
    np.testing.assert_array_equal(draw_exact(weights, generator), [False, False, True])


def test_draw_rejects_rates_that_do_not_add_up_to_a_whole_quota() -> None:
    with pytest.raises(InvalidValueError):
        draw_exact(np.array([0.5, 0.2]), np.random.default_rng(0))


def test_draw_matches_the_plain_pairwise_procedure() -> None:
    generator = np.random.default_rng(8)
    for seed in range(200):
        flows = int(generator.integers(2, 120))
        quota = Quota(int(generator.integers(1, flows)))
        inclusion = exact_quota(generator.random(flows), quota, Share(0))
        np.testing.assert_array_equal(
            draw_exact(inclusion, np.random.default_rng(seed)),
            pairwise_draw(inclusion, np.random.default_rng(seed)),
        )


def test_draws_keep_the_rates_and_never_favour_pairs() -> None:
    generator = np.random.default_rng(11)
    inclusion = exact_quota(np.array([1.0, 2, 3, 4, 5, 6, 7, 30]), Quota(3), Share(0.1))
    trials = 40000
    draws = np.stack([draw_exact(inclusion, generator) for _ in range(trials)]).astype(np.float64)
    margin = 4.5 * math.sqrt(0.25 / trials)
    np.testing.assert_allclose(draws.mean(axis=0), inclusion, atol=margin)
    covariance = np.cov(draws, rowvar=False)
    pairs = covariance[np.triu_indices(len(inclusion), k=1)]
    assert pairs.max() <= margin
    assert pairs.mean() < -margin
    absent = ~np.any(draws[:, :4] > 0, axis=1)
    assert np.count_nonzero(absent) / trials <= np.prod(1 - inclusion[:4]) + margin


def test_missed_share_estimate_is_unbiased() -> None:
    generator = np.random.default_rng(12)
    flows = 40
    malicious = generator.random(flows) < 0.4
    alerted = generator.random(flows) < 0.3
    inclusion = exact_quota(generator.random(flows), Quota(9), Share(0.1))
    estimates = np.array(
        [
            estimate_missed(draw_exact(inclusion, generator), inclusion, malicious, alerted)
            for _ in range(20000)
        ],
        dtype=np.float64,
    )
    error = np.std(estimates) / math.sqrt(len(estimates))
    assert estimates.mean() == pytest.approx(np.mean(malicious & ~alerted), abs=4 * error)
    nothing = np.zeros(0, dtype=np.bool_)
    assert estimate_missed(nothing, np.zeros(0), nothing, nothing) == 0
