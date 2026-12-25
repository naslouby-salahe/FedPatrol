import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fedpatrol.attacks.evasion import BlendingJob, hug_boundary
from fedpatrol.baselines.selection import (
    BudgetSplit,
    Selection,
    WindowView,
    patrol_window,
    select_flows,
    split_window,
)
from fedpatrol.config import study_config
from fedpatrol.core.cells import Codebook
from fedpatrol.core.game import PatrolProblem, detection_strength, plan_patrol
from fedpatrol.federation.setup import RunRequest
from fedpatrol.federation.stream import Window
from fedpatrol.learning.network import FlowScores, score_batch
from fedpatrol.learning.thresholds import conformal_threshold, novelty_distance
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    Attack,
    BudgetShare,
    CoordinationRule,
    DetectionThreshold,
    FlowCount,
    FlowMatrix,
    ModelBatch,
    ModelWeights,
    PursuitRule,
    Quota,
    ScoreVector,
    SelectionMask,
    Share,
    SiteCellMask,
    SiteCount,
    SiteIndex,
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
    evasion: np.random.Generator

    @property
    def fooled(self) -> tuple[ModelWeights, ModelWeights]:
        if self.attack is Attack.INFORMED_BOUNDARY and self.local is not None:
            return self.held, self.local
        return self.held, self.held


@dataclass(frozen=True, slots=True)
class SiteReading:
    window: Window
    scores: FlowScores
    threshold: DetectionThreshold
    novelty: ScoreVector
    local: FlowScores | None

    @property
    def alerted(self) -> SelectionMask:
        return self.scores.logits >= self.threshold


@dataclass(frozen=True, slots=True)
class InspectionRound:
    request: RunRequest
    federation: SiteCount
    views: tuple[WindowView, ...]
    quotas: tuple[Quota, ...]
    overclaimed: SiteCellMask
    generator: np.random.Generator


def site_quota(budget: BudgetShare, flows: FlowCount) -> Quota:
    allowed = budget * flows
    nearest = round(allowed)
    return Quota(nearest if math.isclose(allowed, nearest) else math.floor(allowed))


def _fooled_models(sites: Sequence[SiteInput]) -> list[ModelBatch]:
    shared, others = (np.stack(models) for models in zip(*[s.fooled for s in sites], strict=True))
    return [shared] if np.array_equal(shared, others) else [shared, others]


def _evade(inputs: Sequence[SiteInput], thresholds: Sequence[DetectionThreshold]) -> list[Window]:
    windows = [site.window for site in inputs]
    jobs: dict[SiteIndex, BlendingJob] = {}
    for index, (site, threshold) in enumerate(zip(inputs, thresholds, strict=True)):
        novel = site.window.campaigns >= 0
        if site.attack.is_evading and np.any(novel):
            flows = site.window.flows[novel]
            jobs[SiteIndex(index)] = BlendingJob(flows, site.observed, threshold, site.evasion)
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


@step
def read_windows(inputs: Sequence[SiteInput]) -> tuple[SiteReading, ...]:
    held = np.stack([site.held for site in inputs])
    calibration = score_batch(held, [site.calibration for site in inputs])
    rate = study_config().detection.false_positive_rate
    thresholds = [conformal_threshold(scores.logits, rate) for scores in calibration]
    windows = _evade(inputs, thresholds)
    scored = score_batch(held, [window.flows for window in windows])
    local = _score_locally(inputs, windows)
    return tuple(
        SiteReading(
            window=windows[index],
            scores=scored[index],
            threshold=threshold,
            novelty=novelty_distance(scored[index].embeddings, calibration[index].embeddings),
            local=local[index],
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
