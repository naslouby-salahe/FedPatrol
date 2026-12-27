import math
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import (
    dataclass,
    replace,
)

import numpy as np

from fedpatrol.attacks import (
    BlendingJob,
    Campaign,
    add_false_counts,
    hug_boundary,
)
from fedpatrol.baselines import (
    BudgetSplit,
    Selection,
    WindowView,
    patrol_window,
    select_flows,
    split_window,
)
from fedpatrol.config import study_config
from fedpatrol.core.cells import (
    Codebook,
    HotCells,
)
from fedpatrol.core.patrol import (
    PatrolProblem,
    detection_strength,
    estimate_missed,
    plan_patrol,
)
from fedpatrol.evaluation import AuditEvidence, InspectionQuality, RoundEvidence
from fedpatrol.federation.burden import BurdenTally, BurdenWindow
from fedpatrol.federation.setup import (
    RunRequest,
    Window,
)
from fedpatrol.learning import (
    DeploymentCalibration,
    FlowScores,
    RoundFeedback,
    VerdictBuffer,
    Verdicts,
    conformal_threshold,
    novelty_distance,
    score_batch,
)
from fedpatrol.runtime.logs import (
    emit,
    step,
)
from fedpatrol.types import (
    Attack,
    BudgetShare,
    ByteCount,
    CalibrationRule,
    CampaignIndex,
    CampaignLabels,
    CellCount,
    CellCounts,
    CellMask,
    CoordinationRule,
    DetectionThreshold,
    FlowCount,
    FlowCounts,
    FlowMatrix,
    FrozenRecord,
    HotCellSharing,
    ItemCount,
    Kibibytes,
    LabelVector,
    LogEvent,
    LogField,
    LogLevel,
    Measurement,
    Method,
    MissedShareEstimate,
    ModelBatch,
    ModelWeights,
    OodRule,
    PursuitRule,
    Quota,
    RoundDelay,
    RoundIndex,
    ScoreVector,
    SelectionMask,
    Share,
    SiteCellMask,
    SiteCellMatrix,
    SiteCount,
    SiteIndex,
    SiteMask,
    SiteVector,
    Unit,
    VerdictDelay,
)


class SiteTraffic(FrozenRecord):
    coordination: ByteCount
    model: ByteCount


class RunSize(FrozenRecord):
    cells: CellCount
    parameters: ItemCount
    sites: SiteCount
    site_rounds: ItemCount


class RunTraffic(FrozenRecord):
    coordination_kibibytes: Kibibytes
    model_kibibytes: Kibibytes


def has_shared_hot_cells(request: RunRequest) -> bool:
    return request.options.sharing is HotCellSharing.SHARED and request.method in {
        Method.FEDPATROL,
        Method.PLANNED_PATROL,
        Method.LOCAL_PATROL,
        Method.RANDOM_PATROL,
        Method.CELL_COVERAGE,
    }


def _patrol_planning(request: RunRequest, cells: CellCount) -> ByteCount:
    numbers = np.dtype(np.float32).itemsize
    if (
        request.coordination is None
        or request.method is Method.LOCAL_ONLY
        or not request.options.patrol_share
    ):
        return ByteCount(0)
    match request.coordination:
        case CoordinationRule.UNCOORDINATED | CoordinationRule.UNIFORM:
            return ByteCount(0)
        case CoordinationRule.LINEAR:
            profile_and_budget, rates = cells + 1, cells
            return ByteCount(numbers * (profile_and_budget + rates))
        case _:
            steps = study_config().patrol.steps
            credits_sent, prices_received = (steps + 1) * cells, steps * cells
            chosen_step = np.dtype(np.uint32).itemsize
            return ByteCount(numbers * (credits_sent + prices_received) + chosen_step)


def _cell_reports(request: RunRequest, cells: CellCount) -> ByteCount:
    if not has_shared_hot_cells(request):
        return ByteCount(0)
    verdict_counts = 2 * cells * np.dtype(np.uint16).itemsize
    hot_mask = np.packbits(np.zeros(cells, dtype=np.bool_)).nbytes
    is_visit_driven = request.method is Method.CELL_COVERAGE
    visits = cells * np.dtype(np.uint32).itemsize if is_visit_driven else 0
    return ByteCount(verdict_counts + hot_mask + visits)


def traffic_per_round(request: RunRequest, size: RunSize) -> SiteTraffic:
    one_model = size.parameters * np.dtype(np.float32).itemsize
    flow_count = np.dtype(np.uint32).itemsize
    is_trained = request.method is not Method.STATIC_MODEL and not request.has_local_updates
    return SiteTraffic(
        coordination=ByteCount(
            _patrol_planning(request, size.cells) + _cell_reports(request, size.cells)
        ),
        model=ByteCount(2 * one_model + flow_count if is_trained else 0),
    )


def average_traffic(request: RunRequest, size: RunSize) -> RunTraffic:
    each_round = traffic_per_round(request, size)
    has_final = not request.has_local_updates
    final_download = (
        size.parameters * np.dtype(np.float32).itemsize * size.sites if has_final else 0
    )
    model = each_round.model + final_download / size.site_rounds
    kibibyte = Unit.BYTES_PER_KIBIBYTE
    return RunTraffic(
        coordination_kibibytes=Kibibytes(each_round.coordination / kibibyte),
        model_kibibytes=Kibibytes(model / kibibyte),
    )


@dataclass(frozen=True, slots=True)
class SiteInput:
    held: ModelWeights
    local: ModelWeights | None
    calibration: FlowMatrix
    observed: FlowMatrix
    window: Window
    codebook: Codebook
    attack: Attack
    ood: OodRule
    anomaly_scorer: Callable[[FlowMatrix], ScoreVector] | None
    evasion: np.random.Generator

    @property
    def fooled(self) -> tuple[ModelWeights, ModelWeights]:
        if self.attack is Attack.INFORMED_BOUNDARY and self.local is not None:
            return self.held, self.local
        return self.held, self.held


@dataclass(frozen=True, slots=True)
class SiteReading:
    calibration_scores: ScoreVector
    window: Window
    scores: FlowScores
    threshold: DetectionThreshold
    novelty: ScoreVector
    local: FlowScores | None
    anomaly: ScoreVector | None
    additional: SelectionMask
    reassigned: SelectionMask | None

    @property
    def _original(self) -> SelectionMask:
        return (self.scores.logits >= self.threshold) | self.additional

    @property
    def alerted(self) -> SelectionMask:
        return self._original if self.reassigned is None else self.reassigned

    @property
    def promoted(self) -> SelectionMask:
        return self.alerted & ~self._original

    @property
    def displaced(self) -> SelectionMask:
        return self._original & ~self.alerted


@dataclass(frozen=True, slots=True)
class InspectionRound:
    request: RunRequest
    federation: SiteCount
    views: tuple[WindowView, ...]
    quotas: tuple[Quota, ...]
    overclaimed: SiteCellMask
    generator: np.random.Generator


def site_quota(budget: BudgetShare, flows: FlowCount) -> Quota:
    allowed = budget.of(flows)
    nearest = round(allowed)
    return Quota(nearest if math.isclose(allowed, nearest) else math.floor(allowed))


def _fooled_models(sites: Sequence[SiteInput]) -> list[ModelBatch]:
    shared, others = (np.stack(models) for models in zip(*[s.fooled for s in sites], strict=True))
    return [shared] if np.array_equal(shared, others) else [shared, others]


def _score_local_calibration(
    inputs: Sequence[SiteInput],
) -> list[FlowScores | None]:
    models = {SiteIndex(i): site.local for i, site in enumerate(inputs) if site.local is not None}
    if not models:
        return [None] * len(inputs)
    scored = score_batch(
        np.stack(list(models.values())), [inputs[index].calibration for index in models]
    )
    by_site = dict(zip(models, scored, strict=True))
    return [by_site.get(SiteIndex(index)) for index in range(len(inputs))]


def _evade(
    inputs: Sequence[SiteInput],
    thresholds: Sequence[DetectionThreshold],
    local_thresholds: Sequence[DetectionThreshold | None],
) -> list[Window]:
    windows = [site.window for site in inputs]
    jobs: dict[SiteIndex, BlendingJob] = {}
    for index, (site, threshold, local_tau) in enumerate(
        zip(inputs, thresholds, local_thresholds, strict=True)
    ):
        novel = site.window.campaigns >= 0
        if site.attack.is_evading and np.any(novel):
            target_local = local_tau if site.attack is Attack.INFORMED_BOUNDARY else None
            jobs[SiteIndex(index)] = BlendingJob(
                site.window.flows[novel], site.observed, threshold, site.evasion, target_local
            )
    if not jobs:
        return windows
    models = _fooled_models([inputs[index] for index in jobs])
    for index, blended in zip(jobs, hug_boundary(models, tuple(jobs.values())), strict=True):
        window = windows[index]
        novel = window.campaigns >= 0
        flows, cells = window.flows.copy(), window.cells.copy()
        flows[novel] = blended.flows
        cells[novel] = inputs[index].codebook.assign(blended.flows)
        windows[index] = replace(window, flows=flows, cells=cells)
    return windows


def _score_locally(
    inputs: Sequence[SiteInput], windows: Sequence[Window]
) -> list[FlowScores | None]:
    models = {SiteIndex(i): site.local for i, site in enumerate(inputs) if site.local is not None}
    if not models:
        return [None] * len(inputs)
    scored = score_batch(
        np.stack(list(models.values())), [windows[index].flows for index in models]
    )
    by_site = dict(zip(models, scored, strict=True))
    return [by_site.get(SiteIndex(index)) for index in range(len(inputs))]


@dataclass(frozen=True, slots=True)
class _CalibrationReferences:
    shared: FlowScores
    local: FlowScores | None


def _score_anomaly(
    scorer: Callable[[FlowMatrix], ScoreVector] | None, flows: FlowMatrix
) -> ScoreVector | None:
    return None if scorer is None else scorer(flows)


def _novelty_for_site(
    site: SiteInput,
    shared: FlowScores,
    local: FlowScores | None,
    references: _CalibrationReferences,
) -> ScoreVector:
    if site.ood is OodRule.LOCAL_MANIFOLD and local is not None and references.local is not None:
        return novelty_distance(local.embeddings, references.local.embeddings)
    return novelty_distance(shared.embeddings, references.shared.embeddings)


@step
def read_windows(inputs: Sequence[SiteInput]) -> tuple[SiteReading, ...]:
    held = np.stack([site.held for site in inputs])
    calibration = score_batch(held, [site.calibration for site in inputs])
    local_calibration = _score_local_calibration(inputs)
    rate = study_config().detection.false_positive_rate
    thresholds = [conformal_threshold(scores.logits, rate) for scores in calibration]
    local_thresholds = [
        None if scores is None else conformal_threshold(scores.logits, rate)
        for scores in local_calibration
    ]
    windows = _evade(inputs, thresholds, local_thresholds)
    scored = score_batch(held, [window.flows for window in windows])
    local = _score_locally(inputs, windows)
    return tuple(
        SiteReading(
            calibration_scores=calibration[index].logits,
            reassigned=None,
            window=windows[index],
            additional=np.zeros(len(scored[index].logits), dtype=np.bool_),
            scores=scored[index],
            threshold=threshold,
            novelty=_novelty_for_site(
                inputs[index],
                scored[index],
                local[index],
                _CalibrationReferences(calibration[index], local_calibration[index]),
            ),
            local=local[index],
            anomaly=_score_anomaly(inputs[index].anomaly_scorer, windows[index].flows),
        )
        for index, threshold in enumerate(thresholds)
    )


def _inspect_with_plan(current: InspectionRound, rule: CoordinationRule) -> tuple[Selection, ...]:
    settings, options = study_config().patrol, current.request.options
    is_unspread = options.pursuit in {PursuitRule.UNSPREAD, PursuitRule.SHARED_MODEL}
    shares = BudgetSplit(
        patrol=options.patrol_share,
        spread=Share(0) if is_unspread else study_config().pursuit.spread_share,
        rule=options.pursuit,
    )
    splits = [
        split_window(view, quota, shares, current.generator)
        for view, quota in zip(current.views, current.quotas, strict=True)
    ]
    problem = PatrolProblem(
        profiles=np.stack([split.profile for split in splits]),
        budgets=np.array([split.budget for split in splits], dtype=np.float64),
        strength=detection_strength(current.federation),
        overclaiming=current.overclaimed,
    )
    plan = plan_patrol(problem, rule)
    return tuple(
        patrol_window(split, plan.rates[[site]].ravel(), settings.floor_share, current.generator)
        for site, split in enumerate(splits)
    )


@step
def inspect_windows(current: InspectionRound) -> tuple[Selection, ...]:
    rule = current.request.coordination
    if rule is not None:
        return _inspect_with_plan(current, rule)
    return tuple(
        select_flows(current.request.method, view, quota, current.generator)
        for view, quota in zip(current.views, current.quotas, strict=True)
    )


@dataclass(frozen=True, slots=True)
class SiteInspection:
    site: SiteIndex
    window: Window
    selection: Selection
    reported: LabelVector
    alerted: SelectionMask

    @property
    def verdicts(self) -> Verdicts:
        chosen = self.selection.mask
        return Verdicts(
            self.window.flows[chosen], self.reported[chosen], self.selection.inclusion[chosen]
        )


@dataclass(frozen=True, slots=True)
class _Delivery:
    due: RoundIndex
    inspection: SiteInspection


def reported_labels(
    window: Window, wrong_share: Share, generator: np.random.Generator
) -> LabelVector:
    return window.malicious ^ (generator.random(len(window.malicious)) < wrong_share)


class VerdictDesk:
    def __init__(self, request: RunRequest, dishonest: SiteMask, cells: CellCount) -> None:
        self._request: RunRequest = request
        self._dishonest: SiteMask = dishonest
        self._hot: HotCells = HotCells(cells)
        self._pending: list[_Delivery] = []
        self.visits: CellCounts = np.zeros(cells, dtype=np.float64)
        has_propensities = request.method in {Method.FEDPATROL, Method.PLANNED_PATROL}
        rule = request.options.calibration if has_propensities else CalibrationRule.FIXED
        self.calibration: DeploymentCalibration = DeploymentCalibration(
            rule, SiteCount(len(dishonest))
        )

    def pending_quiet_confirmations(self) -> FlowCount:
        count = 0
        for delivery in self._pending:
            record = delivery.inspection
            quiet = (record.window.campaigns >= 0) & ~record.alerted
            count += np.count_nonzero(quiet & record.selection.mask & record.reported).item()
        return FlowCount(count)

    def hot_cells(self) -> CellMask:
        hot = self._hot.mask()
        return hot if has_shared_hot_cells(self._request) else np.zeros_like(hot)

    def submit(self, round_index: RoundIndex, inspections: Sequence[SiteInspection]) -> None:
        due = RoundIndex(round_index + self._request.options.verdict_delay)
        self._pending.extend(_Delivery(due, inspection) for inspection in inspections)
        for inspection in inspections:
            self.visits += self._count(inspection, inspection.selection.mask)

    def settle(
        self,
        round_index: RoundIndex,
        present: SiteMask,
        buffers: Sequence[VerdictBuffer],
        generator: np.random.Generator,
    ) -> None:
        arrived = [
            delivery.inspection
            for delivery in self._pending
            if delivery.due <= round_index and present[delivery.inspection.site]
        ]
        self._pending = [
            delivery
            for delivery in self._pending
            if delivery.due > round_index or not present[delivery.inspection.site]
        ]
        malicious = self._empty_reports(SiteCount(len(present)))
        benign = self._empty_reports(SiteCount(len(present)))
        for inspection in arrived:
            buffers[inspection.site].add(inspection.verdicts)
            chosen = inspection.selection.mask
            self.calibration.update(
                inspection.site,
                RoundFeedback(
                    alerted=inspection.alerted,
                    inspected=chosen,
                    inclusion=inspection.selection.inclusion,
                    reported=inspection.reported,
                ),
            )
            malicious[inspection.site] += self._count(inspection, chosen & inspection.reported)
            benign[inspection.site] += self._count(inspection, chosen & ~inspection.reported)
        malicious = add_false_counts(malicious, self._dishonest, generator)
        malicious[~present] = 0
        if arrived:
            self._hot.update(malicious, benign)

    def _empty_reports(self, sites: SiteCount) -> SiteCellMatrix:
        return np.zeros((sites, len(self.visits)), dtype=np.float64)

    def _count(self, inspection: SiteInspection, rows: LabelVector) -> CellCounts:
        counts = np.bincount(inspection.window.cells[rows], minlength=len(self.visits))
        return counts.astype(np.float64)


@dataclass(frozen=True, slots=True)
class WindowResult:
    campaigns: CampaignLabels
    alerted: SelectionMask
    inspected: SelectionMask
    confirmed: SelectionMask


@dataclass(frozen=True, slots=True)
class RoundAllocation:
    selections: tuple[Selection, ...]
    quotas: Sequence[Quota]
    total: FlowCount
    extra_alerts: FlowCount
    extra_false_positives: FlowCount
    extra_novel_caught: FlowCount
    swapped_alerts: FlowCount
    promoted_false_positives: FlowCount
    displaced_false_positives: FlowCount
    promoted_novel_caught: FlowCount
    displaced_novel_caught: FlowCount

    def evidence(
        self, index: RoundIndex, novel: FlowCount, missed: FlowCount, inspected: FlowCount
    ) -> RoundEvidence:
        eligible = FlowCount(sum(len(s.mask) for s in self.selections))
        return RoundEvidence(
            index=index,
            novel=novel,
            missed=missed,
            inspected_novel=inspected,
            inspected=FlowCount(sum(np.count_nonzero(s.mask).item() for s in self.selections)),
            quota=FlowCount(sum(self.quotas)),
            eligible=eligible,
            unsupported=FlowCount(
                sum(np.count_nonzero(s.inclusion <= 0).item() for s in self.selections)
            ),
            absent=FlowCount(self.total - eligible),
            extra_alerts=self.extra_alerts,
            extra_false_positives=self.extra_false_positives,
            extra_novel_caught=self.extra_novel_caught,
            swapped_alerts=self.swapped_alerts,
            promoted_false_positives=self.promoted_false_positives,
            displaced_false_positives=self.displaced_false_positives,
            promoted_novel_caught=self.promoted_novel_caught,
            displaced_novel_caught=self.displaced_novel_caught,
        )


def _assisted_alert_mass(inspection: SiteInspection, predicted: SelectionMask) -> Share:
    selected = inspection.selection.mask & inspection.alerted
    inclusion = inspection.selection.inclusion[selected]
    residual = inspection.reported[selected].astype(np.float64) - predicted[selected]
    correction = np.sum(residual / np.maximum(inclusion, study_config().detection.propensity_floor))
    alerts = np.count_nonzero(inspection.alerted).item()
    estimate = alerts - np.count_nonzero(predicted & inspection.alerted).item() - correction
    return Share(np.clip(estimate, 0, alerts) / len(predicted))


class _AuditTally:
    def __init__(self, sites: SiteCount) -> None:
        self._estimated: list[MissedShareEstimate] = []
        self._quiet: list[Share] = []
        self._ht_num: SiteVector = np.zeros(sites, dtype=np.float64)
        self._ht_den: SiteVector = np.zeros(sites, dtype=np.float64)
        self._projected_num: SiteVector = np.zeros(sites, dtype=np.float64)
        self._assisted_num: SiteVector = np.zeros(sites, dtype=np.float64)
        self._projected_den: SiteVector = np.zeros(sites, dtype=np.float64)
        self._false_alerts: SiteVector = np.zeros(sites, dtype=np.float64)
        self._true_ben: SiteVector = np.zeros(sites, dtype=np.float64)
        self._site_rounds: FlowCounts = np.zeros(sites, dtype=np.int64)
        self._eligible: FlowCounts = np.zeros(sites, dtype=np.int64)
        self._unsupported: FlowCounts = np.zeros(sites, dtype=np.int64)
        self._quiet_estimated: SiteVector = np.zeros(sites, dtype=np.float64)
        self._quiet_actual: SiteVector = np.zeros(sites, dtype=np.float64)
        self._quiet_absolute_error: SiteVector = np.zeros(sites, dtype=np.float64)

    def add_estimate(self, inspection: SiteInspection, predicted: SelectionMask) -> None:
        alerted = inspection.alerted
        if not len(alerted):
            return
        selection = inspection.selection
        truth = inspection.window.malicious
        estimated = estimate_missed(
            selection.mask, selection.inclusion, inspection.reported, alerted
        )
        actual = Share(np.mean(truth & ~alerted))
        self._estimated.append(estimated)
        self._quiet.append(actual)
        flows = len(alerted)
        site = inspection.site
        settings = study_config().detection
        positives = selection.mask & inspection.reported
        weights = 1 / np.maximum(selection.inclusion[positives], settings.propensity_floor)
        numerator = (
            np.count_nonzero(alerted).item() - np.sum(weights * alerted[positives])
        ) / flows
        denominator = 1 - np.sum(weights) / flows
        self._ht_num[site] += numerator
        self._ht_den[site] += denominator
        self._assisted_num[site] += _assisted_alert_mass(inspection, predicted)
        self._projected_num[site] += max(numerator, 0)
        self._projected_den[site] += max(numerator, 0) + max(denominator - numerator, 0)
        benign = ~truth
        self._false_alerts[site] += np.mean(alerted & benign)
        self._true_ben[site] += np.mean(benign)
        self._site_rounds[site] += 1
        self._eligible[site] += flows
        self._unsupported[site] += np.count_nonzero(selection.inclusion <= 0)
        self._quiet_estimated[site] += estimated
        self._quiet_actual[site] += actual
        self._quiet_absolute_error[site] += abs(estimated - actual)

    def quiet_error(self) -> MissedShareEstimate:
        return (
            MissedShareEstimate(abs(np.mean(self._estimated) - np.mean(self._quiet)))
            if self._estimated
            else MissedShareEstimate(0)
        )

    def _fpr_error(self, numerator: SiteVector, denominator: SiteVector) -> Share:
        seen = self._site_rounds > 0
        if not np.any(seen):
            return Share(0)
        floor = study_config().detection.denominator_floor
        rounds = self._site_rounds[seen]
        estimated = np.clip(
            (numerator[seen] / rounds) / np.maximum(denominator[seen] / rounds, floor), 0, 1
        )
        actual = np.divide(
            self._false_alerts[seen],
            self._true_ben[seen],
            out=np.zeros_like(estimated),
            where=self._true_ben[seen] > 0,
        )
        return Share(np.mean(np.abs(estimated - actual)))

    def report_estimate(self, method: Method) -> None:
        if not self._estimated:
            return
        fields = {
            LogField.METHOD: method,
            LogField.ESTIMATED: MissedShareEstimate(np.mean(self._estimated)),
            LogField.ACTUAL: Share(np.mean(self._quiet)),
        }
        emit(LogLevel.DEBUG, LogEvent.QUIET_MALWARE_ESTIMATED, fields)

    def stream_rate(self) -> Share | None:
        valid = self._true_ben > 0
        if not np.any(valid):
            return None
        return Share(np.mean(self._false_alerts[valid] / self._true_ben[valid]))

    def raw_error(self) -> Share:
        return self._fpr_error(self._ht_num, self._ht_den)

    def projected_error(self) -> Share:
        return self._fpr_error(self._projected_num, self._projected_den)

    def assisted_error(self) -> Share:
        quiet = self._projected_den - self._projected_num
        return self._fpr_error(self._assisted_num, self._assisted_num + quiet)

    def evidence(self, burden: BurdenTally) -> tuple[AuditEvidence, ...]:
        assisted_den = self._assisted_num + (self._projected_den - self._projected_num)
        return tuple(
            AuditEvidence(
                site=SiteIndex(site),
                site_rounds=ItemCount(self._site_rounds.item(site)),
                eligible=FlowCount(self._eligible.item(site)),
                unsupported=FlowCount(self._unsupported.item(site)),
                ht_numerator=Measurement(self._ht_num.item(site)),
                ht_denominator=Measurement(self._ht_den.item(site)),
                projected_numerator=Measurement(self._projected_num.item(site)),
                projected_denominator=Measurement(self._projected_den.item(site)),
                assisted_numerator=Measurement(self._assisted_num.item(site)),
                assisted_denominator=Measurement(assisted_den.item(site)),
                **burden.evidence(SiteIndex(site)),
                false_alerts=Measurement(self._false_alerts.item(site)),
                true_benign=Measurement(self._true_ben.item(site)),
                quiet_estimated=Measurement(self._quiet_estimated.item(site)),
                quiet_actual=Measurement(self._quiet_actual.item(site)),
                quiet_absolute_error=Measurement(self._quiet_absolute_error.item(site)),
            )
            for site in range(len(self._site_rounds))
        )


class InspectionTally:
    def __init__(
        self, campaigns: Sequence[Campaign], delay: VerdictDelay, sites: SiteCount
    ) -> None:
        self._campaigns: tuple[Campaign, ...] = tuple(campaigns)
        self._delay: VerdictDelay = delay
        self._discovered: dict[CampaignIndex, RoundIndex] = {}
        self._rounds: list[RoundEvidence] = []
        self._novel: FlowCount = FlowCount(0)
        self._missed: FlowCount = FlowCount(0)
        self._inspected: FlowCount = FlowCount(0)
        self._shares: list[Share] = []
        self._violations: list[Share] = []
        self._burden: BurdenTally = BurdenTally(sites)
        self._audit: _AuditTally = _AuditTally(sites)

    def record_round(self, index: RoundIndex, allocation: RoundAllocation) -> None:
        self._rounds.append(allocation.evidence(index, self._novel, self._missed, self._inspected))

    def add_window(self, result: WindowResult, round_index: RoundIndex) -> None:
        novel = result.campaigns >= 0
        confirmed = novel & result.confirmed
        missed = novel & ~result.alerted & ~confirmed
        self._novel = FlowCount(self._novel + len(np.flatnonzero(novel)))
        self._missed = FlowCount(self._missed + len(np.flatnonzero(missed)))
        inspected = novel & result.inspected
        self._inspected = FlowCount(self._inspected + len(np.flatnonzero(inspected)))
        known_from = RoundIndex(round_index + self._delay)
        if known_from >= study_config().federation.rounds:
            return
        for index in range(len(self._campaigns)):
            if np.any(np.isin(result.campaigns[confirmed], index)):
                _ = self._discovered.setdefault(CampaignIndex(index), known_from)

    def add_budget(self, inspected: SelectionMask, quota: Quota) -> None:
        flows, used = len(inspected), np.count_nonzero(inspected).item()
        self._shares.append(Share(used / flows))
        self._violations.append(Share(max(used - quota, 0) / flows))

    def add_estimate(self, inspection: SiteInspection, predicted: SelectionMask) -> None:
        self._audit.add_estimate(inspection, predicted)

    def record_burden(
        self, site: SiteIndex, reading: SiteReading, found: SiteInspection | None
    ) -> None:
        self._burden.record(
            site,
            BurdenWindow(
                malicious=reading.window.malicious,
                campaigns=reading.window.campaigns,
                alerted=reading.alerted,
                additional=reading.additional,
                promoted=reading.promoted,
                displaced=reading.displaced,
                confirmed=None if found is None else found.selection.mask & found.reported,
            ),
        )

    def report_estimate(self, method: Method) -> None:
        self._audit.report_estimate(method)

    def _delays(self) -> list[RoundDelay]:
        horizon = study_config().federation.rounds
        return [
            RoundDelay(self._discovered.get(CampaignIndex(index), horizon) - campaign.start)
            for index, campaign in enumerate(self._campaigns)
        ]

    def quality(self, traffic: RunTraffic, pending: FlowCount) -> InspectionQuality:
        novel = max(self._novel, 1)
        return InspectionQuality(
            audits=self._audit.evidence(self._burden),
            assisted_fpr_audit_error=self._audit.assisted_error(),
            stream_false_positive_rate=self._audit.stream_rate(),
            rounds=tuple(self._rounds),
            novel_flows=self._novel,
            missed_malware=Share(self._missed / novel),
            horizon_missed_malware=Share((self._missed + pending) / novel),
            inspected_malware=Share(self._inspected / novel),
            discovery_delay=RoundDelay(np.mean(self._delays())),
            undiscovered_families=Share(1 - len(self._discovered) / len(self._campaigns)),
            mean_inspected_share=Share(np.mean(self._shares)),
            mean_budget_violation=Share(np.mean(self._violations)),
            largest_budget_violation=max(self._violations),
            fpr_audit_error=self._audit.raw_error(),
            projected_fpr_audit_error=self._audit.projected_error(),
            quiet_audit_error=self._audit.quiet_error(),
            coordination_kibibytes=traffic.coordination_kibibytes,
            model_kibibytes=traffic.model_kibibytes,
        )
