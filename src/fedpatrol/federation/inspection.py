import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fedpatrol.attacks.evasion import BlendingJob, hug_boundary
from fedpatrol.baselines.selection import (
    Selection,
    WindowView,
    patrol_window,
    select_flows,
    split_window,
)
from fedpatrol.config import study_config
from fedpatrol.core.cells import Codebook
from fedpatrol.core.game import PatrolProblem, detection_strength, plan_patrols
from fedpatrol.federation.setup import RunRequest
from fedpatrol.federation.stream import Window
from fedpatrol.learning.network import FlowScores, score_batch
from fedpatrol.learning.thresholds import conformal_threshold, novelty_distance
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BudgetShare,
    DetectionThreshold,
    FlowCount,
    FlowMatrix,
    Method,
    ModelWeights,
    Quota,
    ScoreVector,
    SelectionMask,
    SiteCount,
    SiteIndex,
    SiteMask,
)


@dataclass(frozen=True, slots=True)
class SiteInput:
    held: ModelWeights
    latest: ModelWeights | None
    calibration: FlowMatrix
    window: Window
    codebook: Codebook
    evasion: np.random.Generator | None


@dataclass(frozen=True, slots=True)
class SiteReading:
    window: Window
    scores: FlowScores
    threshold: DetectionThreshold
    novelty: ScoreVector
    local_scores: ScoreVector | None

    @property
    def alerted(self) -> SelectionMask:
        return self.scores.logits >= self.threshold


@dataclass(frozen=True, slots=True)
class InspectionRound:
    request: RunRequest
    federation: SiteCount
    views: tuple[WindowView, ...]
    quotas: tuple[Quota, ...]
    dishonest: SiteMask
    generator: np.random.Generator


def site_quota(budget: BudgetShare, flows: FlowCount) -> Quota:
    allowed = budget * flows
    nearest = round(allowed)
    return Quota(nearest if math.isclose(allowed, nearest) else math.floor(allowed))


def _evade(inputs: Sequence[SiteInput], thresholds: Sequence[DetectionThreshold]) -> list[Window]:
    windows = [site.window for site in inputs]
    jobs: dict[SiteIndex, BlendingJob] = {}
    for index, (site, threshold) in enumerate(zip(inputs, thresholds, strict=True)):
        novel = site.window.campaigns >= 0
        if site.evasion is not None and np.any(novel):
            flows = site.window.flows[novel]
            jobs[SiteIndex(index)] = BlendingJob(flows, site.calibration, threshold, site.evasion)
    if not jobs:
        return windows
    models = np.stack([inputs[index].held for index in jobs])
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
) -> list[ScoreVector | None]:
    models = {SiteIndex(i): site.latest for i, site in enumerate(inputs) if site.latest is not None}
    if not models:
        return [None] * len(inputs)
    scored = score_batch(
        np.stack(list(models.values())), [windows[index].flows for index in models]
    )
    by_site = dict(zip(models, scored, strict=True))
    return [
        by_site[index].logits if index in by_site else None
        for index in map(SiteIndex, range(len(inputs)))
    ]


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
            local_scores=local[index],
        )
        for index, threshold in enumerate(thresholds)
    )


def _inspect_with_plan(current: InspectionRound) -> tuple[Selection, ...]:
    settings, options = study_config().patrol, current.request.options
    splits = [
        split_window(view, quota, options.patrol_share)
        for view, quota in zip(current.views, current.quotas, strict=True)
    ]
    problem = PatrolProblem(
        profiles=np.stack([split.profile for split in splits]),
        budgets=np.array([split.budget for split in splits], dtype=np.float64),
        strength=detection_strength(current.federation),
        overclaiming=current.dishonest,
    )
    (plan,) = plan_patrols([problem], options.coordination)
    return tuple(
        patrol_window(split, plan.rates[[site]].ravel(), settings.floor_share, current.generator)
        for site, split in enumerate(splits)
    )


@step
def inspect_windows(current: InspectionRound) -> tuple[Selection, ...]:
    if current.request.method is Method.FEDPATROL:
        return _inspect_with_plan(current)
    return tuple(
        select_flows(current.request.method, view, quota, current.generator)
        for view, quota in zip(current.views, current.quotas, strict=True)
    )
