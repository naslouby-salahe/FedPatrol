from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice

import numpy as np

from fedpatrol.attacks.evasion import BlendingJob, hug_boundary
from fedpatrol.baselines.centralized import (
    LabelSources,
    centralized_network,
    centralized_trees,
    pool_labels,
)
from fedpatrol.config import study_config
from fedpatrol.evaluation.metrics import SiteScores, measure_detection
from fedpatrol.evaluation.outcomes import DetectionQuality
from fedpatrol.federation.inspection import site_quota
from fedpatrol.federation.setup import FederationSetup, RunRequest
from fedpatrol.federation.stream import open_randomness
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import score_batch
from fedpatrol.learning.thresholds import conformal_threshold
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    FalsePositiveRate,
    FlowCount,
    FlowMatrix,
    Method,
    ModelBatch,
    ModelWeights,
    ScoreVector,
)


@dataclass(frozen=True, slots=True)
class TrainedModel:
    request: RunRequest
    setup: FederationSetup
    weights: ModelWeights
    evasion: np.random.Generator
    target_rates: tuple[FalsePositiveRate, ...] | None


def evaluation_queries(setup: FederationSetup) -> tuple[FlowMatrix, ...]:
    return (
        *(site.threshold for site in setup.sites),
        *(site.test for site in setup.sites),
        np.concatenate(list(setup.known.evaluation.values())),
        *setup.novel.evaluation.values(),
    )


def _site_scores(
    setup: FederationSetup,
    scores: Sequence[ScoreVector],
    evaders: Sequence[ScoreVector],
    target_rates: tuple[FalsePositiveRate, ...] | None,
) -> tuple[SiteScores, ...]:
    ordered = iter(scores)
    thresholds = [next(ordered) for _ in setup.sites]
    tests = [next(ordered) for _ in setup.sites]
    known = next(ordered)
    novel = dict(zip(setup.novel.evaluation, ordered, strict=True))
    evading = iter(evaders)
    rates = [None] * len(setup.sites) if target_rates is None else list(target_rates)
    return tuple(
        SiteScores(
            threshold_scores=threshold_scores,
            test_scores=test_scores,
            family_scores=novel,
            known_scores=known,
            evader_scores={family: next(evading) for family in novel} if evaders else {},
            target_rate=target_rate,
        )
        for threshold_scores, test_scores, target_rate in zip(thresholds, tests, rates, strict=True)
    )


def _evader_jobs(model: TrainedModel, scores: Sequence[ScoreVector]) -> list[BlendingJob]:
    settings = study_config()
    if not model.request.attack.is_evading:
        return []
    rate = settings.detection.false_positive_rate
    return [
        BlendingJob(
            flows=flows[: settings.federation.evader_flows],
            benign=site.stream,
            threshold=conformal_threshold(threshold_scores, rate),
            generator=model.evasion,
            local_threshold=None,
        )
        for site, threshold_scores in zip(model.setup.sites, scores, strict=False)
        for flows in model.setup.novel.evaluation.values()
    ]


def _score_blends(owners: ModelBatch, jobs: Sequence[BlendingJob]) -> list[ScoreVector]:
    if not jobs:
        return []
    blended = hug_boundary([owners], jobs)
    return [scores.logits for scores in score_batch(owners, [found.flows for found in blended])]


def _score_evaders(
    models: Sequence[TrainedModel], scores: Sequence[Sequence[ScoreVector]]
) -> list[list[ScoreVector]]:
    jobs = [_evader_jobs(model, found) for model, found in zip(models, scores, strict=True)]
    sizes = [len(own) for own in jobs]
    owners = np.repeat(np.stack([model.weights for model in models]), sizes, axis=0)
    scored = iter(_score_blends(owners, [job for own in jobs for job in own]))
    return [list(islice(scored, size)) for size in sizes]


@step
def assess_models(models: Sequence[TrainedModel]) -> tuple[DetectionQuality, ...]:
    queries = [evaluation_queries(model.setup) for model in models]
    weights = np.stack([model.weights for model in models])
    owners = np.repeat(weights, [len(own) for own in queries], axis=0)
    scored = iter(score_batch(owners, [flows for own in queries for flows in own]))
    scores = [[next(scored).logits for _ in own] for own in queries]
    evaders = _score_evaders(models, scores)
    return tuple(
        measure_detection(_site_scores(model.setup, found, evading, model.target_rates))
        for model, found, evading in zip(models, scores, evaders, strict=True)
    )


def _joined(parts: Sequence[Verdicts]) -> Verdicts:
    return Verdicts(
        flows=np.concatenate([part.flows for part in parts]),
        labels=np.concatenate([part.labels for part in parts]),
        inclusion=np.concatenate([part.inclusion for part in parts]),
    )


@step
def assess_centralized(request: RunRequest, setup: FederationSetup) -> DetectionQuality:
    settings = study_config()
    per_window = site_quota(request.options.budget, settings.attacks.arrivals.window_flows)
    rows = pool_labels(
        LabelSources(
            bootstrap=_joined(setup.first_labels),
            benign_by_site=tuple(site.stream for site in setup.sites),
            known_by_family=tuple(pool.flows for pool in setup.known.stream.values()),
            novel_by_family=tuple(pool.flows for pool in setup.novel.stream.values()),
        ),
        FlowCount(setup.site_count * settings.federation.rounds * per_window),
        open_randomness(request.seed).selection,
    )
    fit = centralized_trees if request.method is Method.CENTRALIZED_TREES else centralized_network
    scores: tuple[ScoreVector, ...] = fit(rows, evaluation_queries(setup), request.seed)
    return measure_detection(_site_scores(setup, scores, (), None))
