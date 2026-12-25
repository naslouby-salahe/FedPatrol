from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.attacks.evasion import BlendingJob, hug_boundary
from fedpatrol.config import study_config
from fedpatrol.learning.network import initial_weights
from fedpatrol.types import (
    DetectionThreshold,
    FeatureCount,
    FlowMatrix,
    ModelBatch,
    ModelWeights,
    ScoreVector,
    Seed,
)
from tests.support.models import score_flows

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
