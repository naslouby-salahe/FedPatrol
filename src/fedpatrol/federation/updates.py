from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice

import numpy as np

from fedpatrol.baselines.anomaly import fit_anomaly_scorer
from fedpatrol.config import study_config
from fedpatrol.federation.setup import FederationSetup, RunOptions, draw_seed
from fedpatrol.learning.aggregation import aggregate
from fedpatrol.learning.buffer import VerdictBuffer, Verdicts
from fedpatrol.learning.proximal import ProximalJob, train_proximal
from fedpatrol.learning.training import TrainingJob, TrainingPlan, train_batch
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    FlowCount,
    FlowMatrix,
    LearnerRule,
    LocalModelRule,
    Method,
    ModelBatch,
    ModelWeights,
    Proximity,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
    SiteIndex,
    SiteMask,
)


class SiteLearners:
    def __init__(
        self,
        setup: FederationSetup,
        local_model: LocalModelRule | None,
        generator: np.random.Generator,
    ) -> None:
        self.local_model: LocalModelRule | None = local_model
        self.weights: ModelWeights = setup.first_weights
        self.held: ModelBatch = np.repeat(self.weights[np.newaxis], setup.site_count, axis=0)
        self.latest: ModelBatch = self.held.copy()
        self.separate: ModelBatch = self.held.copy()
        self.buffers: tuple[VerdictBuffer, ...] = tuple(
            VerdictBuffer(draw_seed(generator)) for _ in setup.sites
        )
        self.imputer_weights: list[Share] = [Share(1)] * setup.site_count
        self.anomaly_scorers: tuple[Callable[[FlowMatrix], ScoreVector], ...] = ()
        for buffer, start in zip(self.buffers, setup.buffer_starts, strict=True):
            buffer.add(start)

    def fit_anomaly(self, setup: FederationSetup, generator: np.random.Generator) -> None:
        self.anomaly_scorers = tuple(
            fit_anomaly_scorer(site.bootstrap, draw_seed(generator)) for site in setup.sites
        )

    def distribute(self, present: SiteMask) -> None:
        self.held[present] = self.weights

    def distribute_local(self, present: SiteMask) -> None:
        self.held[present] = self.separate[present]

    def local_models(self) -> ModelBatch | None:
        match self.local_model:
            case LocalModelRule.LATEST:
                return self.latest
            case LocalModelRule.SEPARATE:
                return self.separate
            case None:
                return None


@dataclass(frozen=True, slots=True)
class SiteLesson:
    site: SiteIndex
    window: FlowMatrix
    inspected: SelectionMask
    verdicts: Verdicts
    memory: Verdicts
    seed: Seed


@dataclass(frozen=True, slots=True)
class RunLessons:
    learners: SiteLearners
    lessons: tuple[SiteLesson, ...]
    method: Method


def training_plan(options: RunOptions) -> TrainingPlan:
    settings = study_config().federation.training
    is_proximal = options.learner in {LearnerRule.PROXIMAL, LearnerRule.PROXIMAL_REPLAY}
    is_weighted = options.learner is LearnerRule.WEIGHTED_BUFFER
    least = settings.smallest_proximity if is_proximal else Proximity(0)
    return TrainingPlan(
        epochs=settings.proximal_epochs if is_proximal else settings.epochs,
        learning_rate=settings.learning_rate,
        proximity=max(options.proximity, least),
        inclusion_power=settings.inclusion_power if is_weighted else Share(0),
    )


def _train_proximally(
    runs: Sequence[RunLessons], options: RunOptions, start: ModelBatch
) -> ModelBatch:
    update = train_proximal(
        start,
        [
            ProximalJob(
                window=lesson.window,
                inspected=lesson.inspected,
                verdicts=lesson.verdicts,
                memory=lesson.memory,
                imputer_weight=run.learners.imputer_weights[lesson.site],
                seed=lesson.seed,
            )
            for run in runs
            for lesson in run.lessons
        ],
        training_plan(options),
        options.learner,
    )
    imputer_weights = iter(update.imputer_weights)
    for run in runs:
        for lesson in run.lessons:
            run.learners.imputer_weights[lesson.site] = next(imputer_weights)
    return update.models


def _train_from_buffers(
    runs: Sequence[RunLessons], options: RunOptions, start: ModelBatch
) -> ModelBatch:
    jobs = [
        TrainingJob(run.learners.buffers[lesson.site].contents(), lesson.seed)
        for run in runs
        for lesson in run.lessons
    ]
    return train_batch(start, jobs, training_plan(options))


def _train_separately(runs: Sequence[RunLessons], options: RunOptions) -> None:
    chosen = [run for run in runs if run.learners.local_model is LocalModelRule.SEPARATE]
    if not chosen:
        return
    sites = [[lesson.site for lesson in run.lessons] for run in chosen]
    start = np.concatenate(
        [run.learners.separate[own] for run, own in zip(chosen, sites, strict=True)]
    )
    trained = iter(_train_from_buffers(chosen, options, start))
    for run, own in zip(chosen, sites, strict=True):
        run.learners.separate[own] = np.stack(list(islice(trained, len(own))))


def _merge(run: RunLessons, trained: ModelBatch) -> None:
    learners = run.learners
    learners.latest[[lesson.site for lesson in run.lessons]] = trained
    learners.weights = aggregate(
        learners.weights,
        tuple(trained),
        [FlowCount(len(lesson.window)) for lesson in run.lessons],
        Share(0),
    )


@step
def train_sites(runs: Sequence[RunLessons], options: RunOptions) -> None:
    if not runs:
        return
    shared = [run for run in runs if run.method is not Method.LOCAL_ONLY]
    isolated = [run for run in runs if run.method is Method.LOCAL_ONLY]
    _train_separately(isolated, options)
    if not shared:
        return
    sizes = [len(run.lessons) for run in shared]
    start = np.repeat(np.stack([run.learners.weights for run in shared]), sizes, axis=0)
    is_buffered = options.learner in {LearnerRule.BUFFERED, LearnerRule.WEIGHTED_BUFFER}
    train = _train_from_buffers if is_buffered else _train_proximally
    trained = train(shared, options, start)
    _train_separately(shared, options)
    for run, models in zip(shared, np.split(trained, np.cumsum(sizes)[:-1]), strict=True):
        _merge(run, models)
