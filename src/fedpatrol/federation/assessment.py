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
from fedpatrol.datasets.sites import SiteFlows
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
    FamilyName,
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
    site_weights: ModelBatch | None
    exposed_by_site: tuple[frozenset[FamilyName], ...] | None


def evaluation_queries(setup: FederationSetup) -> tuple[FlowMatrix, ...]:
    return (
        *(site.threshold for site in setup.sites),
        *(site.test for site in setup.sites),
        np.concatenate(list(setup.known.evaluation.values())),
        *setup.novel.evaluation.values(),
    )


def _site_scores(
    model: TrainedModel,
    scores: Sequence[ScoreVector],
    evaders: Sequence[ScoreVector],
) -> tuple[SiteScores, ...]:
    setup = model.setup
    ordered = iter(scores)
    thresholds = [next(ordered) for _ in setup.sites]
    tests = [next(ordered) for _ in setup.sites]
    known = next(ordered)
    novel = dict(zip(setup.novel.evaluation, ordered, strict=True))
    evading = iter(evaders)
    rates = [None] * len(setup.sites) if model.target_rates is None else list(model.target_rates)
    exposed = (
        [None] * len(setup.sites) if model.exposed_by_site is None else list(model.exposed_by_site)
    )
    return tuple(
        SiteScores(
            threshold_scores=threshold_scores,
            test_scores=test_scores,
            family_scores=novel,
            known_scores=known,
            evader_scores={family: next(evading) for family in novel} if evaders else {},
            target_rate=target_rate,
            exposed_families=site_exposed,
        )
        for threshold_scores, test_scores, target_rate, site_exposed in zip(
            thresholds, tests, rates, exposed, strict=True
        )
    )


def _site_evader_jobs(
    model: TrainedModel, site: SiteFlows, threshold_scores: ScoreVector
) -> list[BlendingJob]:
    settings = study_config()
    if not model.request.attack.is_evading:
        return []
    threshold = conformal_threshold(threshold_scores, settings.detection.false_positive_rate)
    return [
        BlendingJob(
            flows=flows[: settings.federation.evader_flows],
            benign=site.stream,
            threshold=threshold,
            generator=model.evasion,
            local_threshold=None,
        )
        for flows in model.setup.novel.evaluation.values()
    ]


def _evader_jobs(model: TrainedModel, scores: Sequence[ScoreVector]) -> list[BlendingJob]:
    return [
        job
        for site, threshold_scores in zip(model.setup.sites, scores, strict=False)
        for job in _site_evader_jobs(model, site, threshold_scores)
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


def _assess_per_site(model: TrainedModel, weights: ModelBatch) -> DetectionQuality:
    setup = model.setup
    novel_names = list(setup.novel.evaluation)
    novel_rows = list(setup.novel.evaluation.values())
    known_rows = np.concatenate(list(setup.known.evaluation.values()))
    rates = [None] * len(setup.sites) if model.target_rates is None else list(model.target_rates)
    exposed = (
        [None] * len(setup.sites) if model.exposed_by_site is None else list(model.exposed_by_site)
    )
    sites: list[SiteScores] = []
    for index, site in enumerate(setup.sites):
        queries = (site.threshold, site.test, known_rows, *novel_rows)
        owners = np.repeat(weights[[index]], len(queries), axis=0)
        threshold_scores, test_scores, known_scores, *novel_scores = (
            entry.logits for entry in score_batch(owners, queries)
        )
        evading = _score_blends(
            np.repeat(weights[[index]], len(novel_rows), axis=0),
            _site_evader_jobs(model, site, threshold_scores),
        )
        sites.append(
            SiteScores(
                threshold_scores=threshold_scores,
                test_scores=test_scores,
                family_scores=dict(zip(novel_names, novel_scores, strict=True)),
                known_scores=known_scores,
                evader_scores=dict(zip(novel_names, evading, strict=True)) if evading else {},
                target_rate=rates[index],
                exposed_families=exposed[index],
            )
        )
    return measure_detection(sites)


def _assess_shared(shared: Sequence[TrainedModel]) -> list[DetectionQuality]:
    if not shared:
        return []
    queries = [evaluation_queries(model.setup) for model in shared]
    weights = np.stack([model.weights for model in shared])
    owners = np.repeat(weights, [len(own) for own in queries], axis=0)
    scored = iter(score_batch(owners, [flows for own in queries for flows in own]))
    scores = [[next(scored).logits for _ in own] for own in queries]
    evaders = _score_evaders(shared, scores)
    return [
        measure_detection(_site_scores(model, own_scores, evading))
        for model, own_scores, evading in zip(shared, scores, evaders, strict=True)
    ]


@step
def assess_models(models: Sequence[TrainedModel]) -> tuple[DetectionQuality, ...]:
    shared = iter(_assess_shared([model for model in models if model.site_weights is None]))
    return tuple(
        next(shared) if model.site_weights is None else _assess_per_site(model, model.site_weights)
        for model in models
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
    return measure_detection(
        _site_scores(
            TrainedModel(
                request,
                setup,
                np.empty(0, dtype=np.float32),
                open_randomness(request.seed).evasion,
                None,
                None,
                None,
            ),
            scores,
            (),
        )
    )
