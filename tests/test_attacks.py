from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from fedpatrol.attacks import (
    BlendingJob,
    add_false_counts,
    burst_arrivals,
    camouflaged_rows,
    dishonest_sites,
    hug_boundary,
    observe_credit,
    overclaimed_cells,
    schedule_campaigns,
    steady_arrivals,
)
from fedpatrol.config import study_config
from fedpatrol.core.patrol import coverage_credit
from fedpatrol.learning import initial_weights
from fedpatrol.types import (
    CellCount,
    DetectionStrength,
    DetectionThreshold,
    DishonestCount,
    FamilyName,
    FeatureCount,
    FlowMatrix,
    InvalidValueError,
    ModelBatch,
    ModelWeights,
    RoundIndex,
    ScoreVector,
    Seed,
    SiteCount,
)
from tests.support import score_flows

FAMILIES = tuple(FamilyName(name) for name in ("scanning", "backdoor", "ransomware"))


KNOWN = (FamilyName("ddos"), FamilyName("injection"))


@pytest.mark.parametrize(
    ("sites", "victims"), [(1, 1), (2, 1), (3, 1), (5, 2), (7, 2), (8, 4), (78, 4)]
)
def test_campaigns_start_early_at_a_limited_number_of_distinct_sites(
    sites: int, victims: int
) -> None:
    starts: set[int] = set()
    for seed in range(60):
        campaigns = schedule_campaigns(FAMILIES, SiteCount(sites), np.random.default_rng(seed))
        assert tuple(campaign.family for campaign in campaigns) == FAMILIES
        for campaign in campaigns:
            starts.add(campaign.start)
            assert len(set(campaign.victims)) == len(campaign.victims) == victims
            assert list(campaign.victims) == sorted(campaign.victims)
            assert max(campaign.victims) < sites
    assert starts == {2, 3, 4, 5}


def test_the_schedule_depends_only_on_its_generator() -> None:
    first, again, other = (
        schedule_campaigns(FAMILIES, SiteCount(12), np.random.default_rng(seed))
        for seed in (3, 3, 4)
    )
    assert first == again
    assert first != other


def test_a_burst_floods_known_attacks_and_multiplies_novel_flows() -> None:
    steady = steady_arrivals()
    assert (steady.benign, steady.per_campaign, steady.known) == (300, 3, 0)
    assert steady.known_family is None
    for index in (0, 3, 8, 19):
        assert burst_arrivals(RoundIndex(index), KNOWN) == steady
    for index in (4, 5, 6, 7):
        burst = burst_arrivals(RoundIndex(index), KNOWN)
        assert (burst.benign, burst.known) == (210, 90)
        assert burst.per_campaign == 5 * steady.per_campaign
        assert burst.known_family == KNOWN[index % 2]


def test_camouflage_keeps_the_least_covered_rows() -> None:
    generator = np.random.default_rng(0)
    cells = generator.integers(0, 10, size=1000)
    credit = generator.random(10)
    kept = camouflaged_rows(cells, credit, generator)
    dropped = np.setdiff1d(np.arange(1000), kept)
    assert len(kept) == len(np.unique(kept)) == 150
    assert credit[cells[kept]].max() <= credit[cells[dropped]].min()


@pytest.mark.parametrize(("rows", "kept"), [(0, 0), (1, 1), (25, 25), (26, 25), (167, 26)])
def test_camouflage_keeps_enough_rows_of_small_families(rows: int, kept: int) -> None:
    chosen = camouflaged_rows(np.zeros(rows, dtype=np.int64), np.zeros(4), np.random.default_rng(0))
    assert len(chosen) == len(np.unique(chosen)) == kept


def test_camouflage_breaks_ties_between_equally_covered_rows_at_random() -> None:
    cells = np.repeat(np.arange(4), 250)
    credit = np.array([0.0, 0.0, 1.0, 1.0])
    generator = np.random.default_rng(1)
    counts = np.zeros(1000)
    for _ in range(400):
        counts[camouflaged_rows(cells, credit, generator)] += 1
    assert not np.any(counts[500:])
    assert np.all(np.abs(counts[:500] / 400 - 0.3) < 0.12)


def test_the_attacker_averages_the_credit_seen_so_far() -> None:
    strength = DetectionStrength(0.25)
    rates = np.array([[0.0, 0.1, 1.0], [0.0, 0.4, 1.0]])
    current = coverage_credit(rates, strength).sum(axis=0)
    first = observe_credit(None, rates, strength)
    np.testing.assert_allclose(first, current)
    later = observe_credit(first, np.zeros_like(rates), strength)
    memory = study_config().attacks.camouflage.credit_memory
    np.testing.assert_allclose(later, memory * current)
    assert first[0] < first[1] < first[2]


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


FEATURES = 6


ROUNDING = 1e-4


def _model(seed: int) -> ModelWeights:
    return initial_weights(FeatureCount(FEATURES), Seed(seed))


def _models(count: int) -> ModelBatch:
    return np.stack([_model(seed) for seed in range(count)])


def _flows(count: int, seed: int) -> FlowMatrix:
    return np.random.default_rng(seed).normal(0, 3, size=(count, FEATURES)).astype(np.float32)


def _job(
    flows: FlowMatrix,
    benign: FlowMatrix,
    threshold: float,
    local_threshold: float | None = None,
) -> BlendingJob:
    return BlendingJob(
        flows=flows,
        benign=benign,
        threshold=DetectionThreshold(threshold),
        generator=np.random.default_rng(0),
        local_threshold=None if local_threshold is None else DetectionThreshold(local_threshold),
    )


def _jobs(count: int) -> list[BlendingJob]:
    jobs: list[BlendingJob] = []
    for index in range(count):
        weights = _model(index)
        flows = _flows(40 + 7 * index, 10 + index)
        pool = _flows(400, 50 + index)
        logits = score_flows(weights, pool).logits
        benign = pool[np.argsort(logits)[:80]]
        threshold = float(np.median(score_flows(weights, flows).logits))
        jobs.append(replace(_job(flows, benign, threshold), generator=np.random.default_rng(index)))
    return jobs


def test_blended_flows_stay_below_the_target_and_quiet_flows_are_unchanged() -> None:
    margin = study_config().attacks.boundary.margin
    jobs = _jobs(4)
    for seed, blended in enumerate(hug_boundary([_models(4)], jobs)):
        weights, job = _model(seed), jobs[seed]
        target = job.threshold - margin
        before = score_flows(weights, job.flows).logits
        after = score_flows(weights, blended.flows).logits
        quiet = before < target
        assert 0 < np.count_nonzero(quiet) < len(before)
        np.testing.assert_array_equal(blended.flows[quiet], job.flows[quiet])
        assert np.all(np.abs(blended.flows[~quiet] - job.flows[~quiet]) > 0)
        assert np.all(blended.evading[quiet])
        assert np.all(after[blended.evading] < target + ROUNDING)
        assert np.all(after[~blended.evading] >= target - ROUNDING)
        assert np.count_nonzero(blended.evading) > np.count_nonzero(quiet)


def test_blending_stops_close_to_the_boundary() -> None:
    models = _models(1)
    weights = _model(0)
    pool = _flows(400, 1)
    logits = score_flows(weights, pool).logits
    loud, quiet = pool[[logits.argmax()]], pool[[logits.argmin()]]
    threshold = float(logits.max() + logits.min()) / 2
    settings = study_config().attacks.boundary
    (blended,) = hug_boundary([models], [_job(loud, quiet, threshold)])
    share = (blended.flows - loud) / (quiet - loud)
    step = settings.largest_blend * 0.5**settings.search_steps
    less = np.add(loud, (share - step) * (quiet - loud), dtype=np.float32)
    target = threshold - settings.margin
    assert np.all(blended.evading)
    assert share.max() <= settings.largest_blend + ROUNDING
    assert score_flows(weights, blended.flows).logits.item() < target
    assert score_flows(weights, less).logits.item() >= target - ROUNDING


def test_flows_that_cannot_evade_are_reported() -> None:
    models = _models(1)
    flows, benign = _flows(5, 2), _flows(9, 3)
    (blended,) = hug_boundary([models], [_job(flows, benign, -1000.0)])
    assert not blended.evading.any()
    assert np.all(np.isfinite(blended.flows))


def test_each_job_gets_the_result_it_would_get_alone() -> None:
    models = _models(3)
    jobs = _jobs(3)
    together = hug_boundary([models], jobs)
    for index, expected in enumerate(together):
        (alone,) = hug_boundary([models[[index]]], [_jobs(3)[index]])
        np.testing.assert_allclose(alone.flows, expected.flows, atol=0.05)
        np.testing.assert_array_equal(alone.evading, expected.evading)


@pytest.mark.parametrize("threshold", [-1000.0, 1000.0])
def test_sites_without_flows_are_accepted(threshold: float) -> None:
    models = _models(2)
    empty = np.zeros((0, FEATURES), dtype=np.float32)
    benign = _flows(9, 3)
    first, second = hug_boundary(
        [models], [_job(empty, benign, threshold), _job(benign[:2], benign, 1000.0)]
    )
    assert first.flows.shape == (0, FEATURES)
    assert first.evading.shape == (0,)
    np.testing.assert_array_equal(second.flows, benign[:2])


def test_an_evader_that_knows_two_models_stays_below_the_target_of_both() -> None:
    first, second = _model(0), _model(1)
    pool, margin = _flows(800, 50), study_config().attacks.boundary.margin

    def loudest(flows: FlowMatrix) -> ScoreVector:
        return np.maximum(score_flows(first, flows).logits, score_flows(second, flows).logits)

    benign = pool[np.argsort(loudest(pool))[:80]]
    flows = _flows(60, 10)
    threshold = float(np.median(loudest(flows)))
    (blended,) = hug_boundary([first[None], second[None]], [_job(flows, benign, threshold)])
    assert blended.evading.any()
    for weights in (first, second):
        found = score_flows(weights, blended.flows[blended.evading]).logits
        assert found.max() < threshold - margin + ROUNDING


def test_distinct_local_threshold_evades_both_thresholds() -> None:
    first, second = _model(0), _model(1)
    pool, margin = _flows(800, 50), study_config().attacks.boundary.margin
    benign = pool[np.argsort(score_flows(first, pool).logits)[:80]]
    flows = _flows(40, 10)
    shared_tau = float(np.median(score_flows(first, flows).logits))
    local_tau = float(np.median(score_flows(second, flows).logits)) - 0.5
    (blended,) = hug_boundary(
        [first[None], second[None]], [_job(flows, benign, shared_tau, local_tau)]
    )
    if blended.evading.any():
        assert (
            score_flows(first, blended.flows[blended.evading]).logits.max()
            < shared_tau - margin + ROUNDING
        )
        assert (
            score_flows(second, blended.flows[blended.evading]).logits.max()
            < local_tau - margin + ROUNDING
        )
