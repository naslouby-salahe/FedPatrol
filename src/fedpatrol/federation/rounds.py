from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from itertools import islice

import numpy as np

from fedpatrol.attacks import (
    BlendingJob,
    hug_boundary,
    observe_credit,
)
from fedpatrol.baselines import (
    LabelSources,
    Selection,
    WindowView,
    centralized_network,
    centralized_trees,
    fit_anomaly_scorer,
    pool_labels,
)
from fedpatrol.config import study_config
from fedpatrol.core.patrol import detection_strength, passes_benign_reference, verdict_affinity
from fedpatrol.datasets.flows import SiteFlows
from fedpatrol.evaluation import (
    DetectionQuality,
    InspectionQuality,
    SiteScores,
    measure_detection,
)
from fedpatrol.federation.alerts import reassign
from fedpatrol.federation.distance import ScoredFlows, adjusted_site
from fedpatrol.federation.inspection import (
    InspectionRound,
    InspectionTally,
    RoundAllocation,
    RunSize,
    SiteInput,
    SiteInspection,
    SiteReading,
    VerdictDesk,
    WindowResult,
    average_traffic,
    inspect_windows,
    read_windows,
    reported_labels,
    site_quota,
)
from fedpatrol.federation.setup import (
    FederationSetup,
    Randomness,
    RunOptions,
    RunRequest,
    RunStream,
    StreamMoment,
    claims_in_attacked_cells,
    draw_seed,
    draw_windows,
    open_randomness,
    open_stream,
    present_sites,
)
from fedpatrol.learning import (
    ProximalJob,
    TrainingJob,
    TrainingPlan,
    VerdictBuffer,
    Verdicts,
    aggregate,
    conformal_threshold,
    score_batch,
    train_batch,
    train_proximal,
)
from fedpatrol.runtime.logs import (
    stage,
    step,
    tracked,
)
from fedpatrol.types import (
    AlertRule,
    BudgetShare,
    CalibrationRule,
    CellMask,
    CellRates,
    FalsePositiveRate,
    FamilyName,
    FlowCount,
    FlowMatrix,
    ItemCount,
    LearnerRule,
    LocalModelRule,
    Method,
    ModelBatch,
    ModelWeights,
    OperationName,
    Proximity,
    PursuitRule,
    Quota,
    RoundIndex,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
    SiteIndex,
    SiteMask,
    UpdateRule,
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
    if options.updates is UpdateRule.LOCAL:
        _train_separately(runs, options)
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


def deployment_scores(
    model: TrainedModel, queries: Sequence[FlowMatrix], final: list[ScoreVector]
) -> list[ScoreVector]:
    share = model.request.options.anchor_share
    if not share or model.request.method not in {Method.FEDPATROL, Method.PLANNED_PATROL}:
        return final
    limit = study_config().detection.anchor_limit
    initial = np.repeat(model.setup.first_weights[np.newaxis], len(queries), axis=0)
    original = score_batch(initial, queries)
    return [
        latest
        + share * np.clip(first.logits - latest, -limit, limit) * np.exp(-np.abs(first.logits))
        for first, latest in zip(original, final, strict=True)
    ]


def _score_blends(
    model: TrainedModel, owners: ModelBatch, jobs: Sequence[BlendingJob]
) -> ScoredFlows:
    if not jobs:
        return ScoredFlows((), (), ())
    blended = hug_boundary([owners], jobs)
    flows = [found.flows for found in blended]
    final = [scores.logits for scores in score_batch(owners, flows)]
    return ScoredFlows(flows, final, deployment_scores(model, flows, final))


def _distance_sites(
    model: TrainedModel,
    sites: tuple[SiteScores, ...],
    ordinary: ScoredFlows,
    diagnostic: ScoredFlows,
) -> tuple[SiteScores, ...]:
    share = model.request.options.distance_share
    if not share or model.request.method not in {Method.FEDPATROL, Method.PLANNED_PATROL}:
        return sites
    count = len(sites)
    common = range(2 * count, len(ordinary.queries))
    result: list[SiteScores] = []
    for index, site in enumerate(sites):
        indices = (index, index + count, *common)
        width = len(site.evader_scores)
        own = slice(index * width, (index + 1) * width)
        batch = ScoredFlows(
            [*(ordinary.queries[i] for i in indices), *diagnostic.queries[own]],
            [*(ordinary.final[i] for i in indices), *diagnostic.final[own]],
            [*(ordinary.corrected[i] for i in indices), *diagnostic.corrected[own]],
        )
        result.append(adjusted_site(site, model.setup.sites[index].bootstrap, batch, share))
    return tuple(result)


def _detector_sites(
    model: TrainedModel, queries: Sequence[FlowMatrix], final: list[ScoreVector]
) -> tuple[SiteScores, ...]:
    jobs = _evader_jobs(model, final)
    owners = np.repeat(model.weights[np.newaxis], len(jobs), axis=0)
    evading = _score_blends(model, owners, jobs)
    scores = deployment_scores(model, queries, final)
    sites = _site_scores(model, scores, evading.corrected)
    ordinary = ScoredFlows(queries, final, scores)
    return _distance_sites(model, sites, ordinary, evading)


def _assess_per_site(model: TrainedModel, weights: ModelBatch) -> DetectionQuality:
    sites: list[SiteScores] = []
    common = evaluation_queries(model.setup)[2 * model.setup.site_count :]
    for index, site in enumerate(model.setup.sites):
        single = replace(
            model,
            setup=replace(model.setup, sites=(site,)),
            weights=weights[index],
            target_rates=None if model.target_rates is None else (model.target_rates[index],),
            exposed_by_site=None
            if model.exposed_by_site is None
            else (model.exposed_by_site[index],),
        )
        queries = (site.threshold, site.test, *common)
        owners = np.repeat(weights[[index]], len(queries), axis=0)
        final = [entry.logits for entry in score_batch(owners, queries)]
        sites.extend(_detector_sites(single, queries, final))
    return measure_detection(sites)


def _assess_shared(shared: Sequence[TrainedModel]) -> list[DetectionQuality]:
    if not shared:
        return []
    queries = [evaluation_queries(model.setup) for model in shared]
    weights = np.stack([model.weights for model in shared])
    owners = np.repeat(weights, [len(own) for own in queries], axis=0)
    scored = iter(score_batch(owners, [flows for own in queries for flows in own]))
    scores = [[next(scored).logits for _ in own] for own in queries]
    return [
        measure_detection(_detector_sites(model, own, final))
        for model, own, final in zip(shared, queries, scores, strict=True)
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


def _window_result(reading: SiteReading, found: SiteInspection | None) -> WindowResult:
    nothing = np.zeros(len(reading.window.malicious), dtype=np.bool_)
    return WindowResult(
        campaigns=reading.window.campaigns,
        alerted=reading.alerted,
        confirmed=nothing if found is None else found.selection.mask & found.reported,
        inspected=nothing if found is None else found.selection.mask,
    )


def _window_view(
    reading: SiteReading, hot: CellMask, desk: VerdictDesk, affinity: ScoreVector | None
) -> WindowView:
    return WindowView(
        scores=reading.scores.logits,
        cells=reading.window.cells,
        hot=hot,
        threshold=reading.threshold,
        novelty=reading.novelty,
        visits=desk.visits,
        local=reading.local,
        shared_embeddings=reading.scores.embeddings,
        anomaly=reading.anomaly,
        affinity=affinity,
    )


def _round_allocation(
    readings: Sequence[SiteReading],
    inspections: Mapping[SiteIndex, SiteInspection],
    quotas: Sequence[Quota],
) -> RoundAllocation:
    extra = 0
    false = 0
    caught = 0
    swaps = promoted_false = displaced_false = promoted_caught = displaced_caught = 0
    for index, reading in enumerate(readings):
        record = inspections.get(SiteIndex(index))
        additional = reading.additional
        benign = ~reading.window.malicious
        extra += np.count_nonzero(additional).item()
        false += np.count_nonzero(additional & benign).item()
        missed = reading.window.campaigns >= 0
        if record is not None:
            missed &= ~(record.selection.mask & record.reported)
        caught += np.count_nonzero(additional & missed).item()
        if reading.reassigned is not None:
            added = reading.promoted
            removed = reading.displaced
            swaps += np.count_nonzero(added).item()
            promoted_false += np.count_nonzero(added & benign).item()
            displaced_false += np.count_nonzero(removed & benign).item()
            promoted_caught += np.count_nonzero(added & missed).item()
            displaced_caught += np.count_nonzero(removed & missed).item()
    return RoundAllocation(
        tuple(item.selection for item in inspections.values()),
        quotas,
        FlowCount(sum(len(reading.window.malicious) for reading in readings)),
        FlowCount(extra),
        FlowCount(false),
        FlowCount(caught),
        FlowCount(swaps),
        FlowCount(promoted_false),
        FlowCount(displaced_false),
        FlowCount(promoted_caught),
        FlowCount(displaced_caught),
    )


def _audit_windows(
    tally: InspectionTally,
    readings: Sequence[SiteReading],
    inspections: Mapping[SiteIndex, SiteInspection],
    quotas: Sequence[Quota],
) -> None:
    for quota, (site, inspection) in zip(quotas, inspections.items(), strict=True):
        tally.add_budget(inspection.selection.mask, quota)
        reading = readings[site]
        predicted = (
            reading.scores.logits - reading.threshold > study_config().detection.audit_margin
        )
        tally.add_estimate(inspection, predicted)


class FederatedRun:
    def __init__(self, request: RunRequest, setup: FederationSetup) -> None:
        self.request: RunRequest = request
        self.setup: FederationSetup = setup
        self.randomness: Randomness = open_randomness(request.seed)
        self.stream: RunStream = open_stream(request, setup, self.randomness.schedule)
        self.learners: SiteLearners = SiteLearners(
            setup, request.local_model, self.randomness.training
        )
        if request.method is Method.CELEST:
            self.learners.fit_anomaly(setup, self.randomness.selection)
        self.desk: VerdictDesk = VerdictDesk(
            request, self.stream.dishonest, setup.codebook.cell_count
        )
        self.tally: InspectionTally = InspectionTally(
            self.stream.campaigns, request.options.verdict_delay, setup.site_count
        )
        self.credit: CellRates | None = None
        self.present: SiteMask = np.ones(setup.site_count, dtype=np.bool_)
        self.site_rounds: ItemCount = ItemCount(0)

    def open_round(self, round_index: RoundIndex) -> list[SiteInput]:
        self.present = present_sites(
            self.setup.site_count, self.request.options.dropout, self.randomness.dropout
        )
        self.site_rounds = ItemCount(self.site_rounds + len(self.present_indices()))
        if self.request.has_local_updates:
            self.learners.distribute_local(self.present)
        else:
            self.learners.distribute(self.present)
        windows = draw_windows(self.stream, StreamMoment(round_index, self.credit), self.randomness)
        local, scorers = self.learners.local_models(), self.learners.anomaly_scorers
        return [
            SiteInput(
                held=self.learners.held[[site]].ravel(),
                local=None if local is None else local[[site]].ravel(),
                calibration=flows.threshold,
                observed=flows.stream,
                window=windows[site],
                codebook=self.setup.codebook,
                attack=self.request.attack,
                ood=self.request.options.ood,
                anomaly_scorer=scorers[site] if scorers else None,
                evasion=self.randomness.evasion,
            )
            for site, flows in enumerate(self.setup.sites)
        ]

    def present_indices(self) -> list[SiteIndex]:
        return [SiteIndex(site) for site in range(len(self.present)) if self.present[site]]

    def quotas(self, readings: Sequence[SiteReading]) -> tuple[Quota, ...]:
        is_unlimited = self.request.method is Method.FULL_INSPECTION
        return tuple(
            site_quota(
                BudgetShare(1 if is_unlimited else self.stream.budgets[site]),
                FlowCount(len(readings[site].window.malicious)),
            )
            for site in self.present_indices()
        )

    def ask_for_inspections(self, readings: Sequence[SiteReading]) -> InspectionRound:
        quotas = self.quotas(readings)
        return InspectionRound(
            request=self.request,
            federation=self.setup.site_count,
            views=_inspection_views(self, readings, quotas),
            quotas=quotas,
            overclaimed=claims_in_attacked_cells(
                self.stream, self.present, [reading.window for reading in readings]
            ),
            generator=self.randomness.selection,
        )

    def close_round(
        self,
        round_index: RoundIndex,
        readings: Sequence[SiteReading],
        selections: Sequence[Selection],
    ) -> RunLessons:
        wrong = self.request.options.wrong_verdicts
        reported = [
            reported_labels(reading.window, wrong, self.randomness.noise) for reading in readings
        ]
        inspections = {
            site: SiteInspection(
                site, readings[site].window, selection, reported[site], readings[site].alerted
            )
            for site, selection in zip(self.present_indices(), selections, strict=True)
        }
        self._record(round_index, readings, inspections)
        memories = [buffer.contents() for buffer in self.learners.buffers]
        self.desk.submit(round_index, tuple(inspections.values()))
        self.desk.settle(round_index, self.present, self.learners.buffers, self.randomness.reports)
        rates = np.stack([selection.cell_rates for selection in selections])
        self.credit = observe_credit(self.credit, rates, detection_strength(self.setup.site_count))
        seeds = [draw_seed(self.randomness.training) for _ in readings]
        return RunLessons(
            learners=self.learners,
            lessons=tuple(
                SiteLesson(
                    site=inspection.site,
                    window=inspection.window.flows,
                    inspected=inspection.selection.mask,
                    verdicts=inspection.verdicts,
                    memory=memories[inspection.site],
                    seed=seeds[inspection.site],
                )
                for inspection in inspections.values()
            ),
            method=self.request.method,
        )

    def _record(
        self,
        round_index: RoundIndex,
        readings: Sequence[SiteReading],
        inspections: Mapping[SiteIndex, SiteInspection],
    ) -> None:
        quotas = self.quotas(readings)
        _audit_windows(self.tally, readings, inspections, quotas)
        for index, reading in enumerate(readings):
            found = inspections.get(SiteIndex(index))
            self.tally.record_burden(SiteIndex(index), reading, found)
            self.tally.add_window(_window_result(reading, found), round_index)
        allocation = _round_allocation(readings, inspections, quotas)
        self.tally.record_round(round_index, allocation)

    def finish(self) -> InspectionQuality:
        size = RunSize(
            cells=self.setup.codebook.cell_count,
            parameters=ItemCount(len(self.learners.weights)),
            sites=self.setup.site_count,
            site_rounds=self.site_rounds,
        )
        self.tally.report_estimate(self.request.method)
        return self.tally.quality(
            average_traffic(self.request, size), self.desk.pending_quiet_confirmations()
        )


def _inspection_views(
    run: FederatedRun, readings: Sequence[SiteReading], quotas: Sequence[Quota]
) -> tuple[WindowView, ...]:
    options = run.request.options
    use_history = run.request.coordination is not None and options.pursuit not in {
        PursuitRule.SHARED_MODEL,
        PursuitRule.WITHOUT_MEMORY,
    }
    hot = run.desk.hot_cells()
    views: list[WindowView] = []
    for site, quota in zip(run.present_indices(), quotas, strict=True):
        affinity = None
        if use_history and round(options.patrol_share * quota):
            history = run.learners.buffers[site].contents()
            affinity = verdict_affinity(readings[site].window.flows, history)
        views.append(_window_view(readings[site], hot, run.desk, affinity))
    return tuple(views)


def _online_thresholds(run: FederatedRun, readings: Sequence[SiteReading]) -> Sequence[SiteReading]:
    if run.request.options.calibration is not CalibrationRule.ONLINE_CURVED:
        return readings
    rates = run.desk.calibration.target_rates()
    result = list(readings)
    for site in run.present_indices():
        reading = readings[site]
        threshold = conformal_threshold(reading.calibration_scores, rates[site])
        result[site] = replace(reading, threshold=threshold)
    return result


def _alert_readings(
    run: FederatedRun, readings: Sequence[SiteReading], inspection: InspectionRound
) -> Sequence[SiteReading]:
    if run.request.options.alert is AlertRule.MODEL_ONLY or run.request.method not in {
        Method.FEDPATROL,
        Method.PLANNED_PATROL,
    }:
        return readings
    result = list(readings)
    for site, view in zip(run.present_indices(), inspection.views, strict=True):
        if view.affinity is None or not np.any(view.affinity > 0):
            continue
        history = run.learners.buffers[site].contents()
        reference = verdict_affinity(run.setup.sites[site].threshold, history)
        if reference is not None and len(reference):
            reading = readings[site]
            extra = (view.affinity > np.max(reference)) & ~reading.alerted
            if np.any(extra):
                pools = run.setup.sites[site]
                extra[extra] = passes_benign_reference(
                    reading.window.flows[extra], history, pools.bootstrap, pools.threshold
                )
                result[site] = replace(reading, additional=extra)
    return result


def _inspect_round(
    run: FederatedRun, index: RoundIndex, readings: Sequence[SiteReading]
) -> RunLessons:
    inspection = run.ask_for_inspections(readings)
    observed = list(_alert_readings(run, _online_thresholds(run, readings), inspection))
    selections = inspect_windows(inspection)
    if (
        run.request.method in {Method.FEDPATROL, Method.PLANNED_PATROL}
        and run.request.options.alert is AlertRule.VERDICT_MEMORY
    ):
        chosen = dict(zip(run.present_indices(), selections, strict=True))
        for site, reading in enumerate(observed):
            selection = chosen.get(SiteIndex(site))
            inclusion = (
                np.zeros(len(reading.scores.logits), dtype=np.float64)
                if selection is None
                else selection.inclusion
            )
            observed[site] = replace(reading, reassigned=reassign(reading, inclusion))
    return run.close_round(index, observed, selections)


@step
def advance(runs: Sequence[FederatedRun], round_index: RoundIndex) -> None:
    inputs = [run.open_round(round_index) for run in runs]
    read = iter(read_windows([site for sites in inputs for site in sites]))
    readings = [tuple(islice(read, len(sites))) for sites in inputs]
    lessons = [
        _inspect_round(run, round_index, seen) for run, seen in zip(runs, readings, strict=True)
    ]
    train_sites(
        [
            taught
            for run, taught in zip(runs, lessons, strict=True)
            if run.request.method is not Method.STATIC_MODEL
        ],
        runs[0].request.options,
    )


@stage
def complete_rounds(runs: Sequence[FederatedRun]) -> None:
    rounds = study_config().federation.rounds
    label = OperationName(advance.__qualname__)
    for index in tracked(range(rounds), ItemCount(rounds), label):
        advance(runs, RoundIndex(index))
