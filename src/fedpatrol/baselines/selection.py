from dataclasses import dataclass, replace

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core.cells import cell_profile
from fedpatrol.core.game import plan_alone
from fedpatrol.core.pursuit import PursuitView, robust_standing, select_pursuit
from fedpatrol.core.rounding import draw_exact, exact_quota
from fedpatrol.learning.network import FlowScores
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BudgetShare,
    CellCount,
    CellCounts,
    CellMask,
    CellRates,
    CellVector,
    ClusterCount,
    DetectionThreshold,
    InclusionVector,
    InvalidValueError,
    Method,
    Quota,
    RowIndices,
    ScoreVector,
    SelectionMask,
    Share,
)


@dataclass(frozen=True, slots=True)
class WindowView:
    scores: ScoreVector
    cells: CellVector
    hot: CellMask
    threshold: DetectionThreshold
    novelty: ScoreVector
    visits: CellCounts
    local: FlowScores | None


@dataclass(frozen=True, slots=True)
class Selection:
    mask: SelectionMask
    inclusion: InclusionVector
    cell_rates: CellRates


@dataclass(frozen=True, slots=True)
class WindowSplit:
    pursued: SelectionMask
    patrolled_cells: CellVector
    quota: Quota
    budget: BudgetShare
    profile: CellRates


@step
def select_flows(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    if method is Method.STATIC_MODEL or quota == 0:
        return _treat_all_alike(view, Share(0))
    if method is Method.FULL_INSPECTION or quota >= len(view.scores):
        return _treat_all_alike(view, Share(1))
    samplers = {
        Method.NOVELTY_SAMPLING: _sample_novelty,
        Method.CONFORMAL_DEFERRAL: _defer_conformally,
        Method.SCORE_AND_RANDOM: _take_top_and_random,
    }
    if method in samplers:
        return samplers[method](view, quota, generator)
    if method in {Method.LOCAL_PATROL, Method.RANDOM_PATROL, Method.CELL_COVERAGE}:
        return _pursue_and_patrol(method, view, quota, generator)
    return _inspect_exactly(view, _ranked_rows(method, view, quota, generator))


def _ranked_rows(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    match method:
        case Method.LOGO:
            return _clustered_uncertain(view, quota, generator)
        case Method.KAFAL:
            return _highest(_disagreement(view), quota)
        case Method.SCORE_RANKING:
            return _highest(view.scores, quota)
        case _:
            raise InvalidValueError(f"{method} has no rule for a single window")


def _treat_all_alike(view: WindowView, rate: Share) -> Selection:
    return Selection(
        mask=np.full(len(view.scores), rate == 1),
        inclusion=np.full(len(view.scores), rate, dtype=np.float64),
        cell_rates=np.full(len(view.hot), rate, dtype=np.float64),
    )


def _highest(priorities: ScoreVector, quota: Quota) -> RowIndices:
    return np.argsort(-priorities, kind="stable")[:quota]


def _mean_by_cell(view: WindowView, inclusion: InclusionVector, unseen_rate: Share) -> CellRates:
    flows = np.bincount(view.cells, minlength=len(view.hot))
    inspected = np.bincount(view.cells, weights=inclusion, minlength=len(view.hot))
    return np.where(flows > 0, inspected / np.maximum(flows, 1), unseen_rate)


def _inspect_exactly(view: WindowView, rows: RowIndices) -> Selection:
    mask = np.zeros(len(view.scores), dtype=np.bool_)
    mask[rows] = True
    inclusion = mask.astype(np.float64)
    return Selection(
        mask=mask, inclusion=inclusion, cell_rates=_mean_by_cell(view, inclusion, Share(0))
    )


def split_window(view: WindowView, quota: Quota, patrol_share: Share) -> WindowSplit:
    patrol_quota = Quota(round(patrol_share * quota))
    pursued = select_pursuit(
        PursuitView(
            scores=view.scores,
            threshold=view.threshold,
            cells=view.cells,
            hot=view.hot,
            novelty=view.novelty,
        ),
        Quota(quota - patrol_quota),
    )
    remaining = view.cells[~pursued]
    return WindowSplit(
        pursued=pursued,
        patrolled_cells=remaining,
        quota=patrol_quota,
        budget=BudgetShare(patrol_quota / max(len(remaining), 1)),
        profile=cell_profile(remaining, CellCount(len(view.hot))),
    )


def patrol_window(
    split: WindowSplit, rates: CellRates, floor_share: Share, generator: np.random.Generator
) -> Selection:
    inclusion = split.pursued.astype(np.float64)
    inclusion[~split.pursued] = exact_quota(
        rates[split.patrolled_cells], split.quota, Share(floor_share * split.budget)
    )
    return Selection(mask=draw_exact(inclusion, generator), inclusion=inclusion, cell_rates=rates)


def _pursue_and_patrol(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    settings = study_config()
    split = split_window(view, quota, settings.patrol.patrol_share)
    if method is Method.LOCAL_PATROL:
        rates = plan_alone(split.profile, split.budget)
        return patrol_window(split, rates, settings.patrol.floor_share, generator)
    weights = 1 / (1 + view.visits) if method is Method.CELL_COVERAGE else np.ones(len(view.hot))
    chosen = patrol_window(split, weights, settings.baselines.coverage_floor_share, generator)
    seen, first_flow = np.unique(weights[split.patrolled_cells], return_index=True)
    applied = chosen.inclusion[~split.pursued][first_flow]
    return replace(chosen, cell_rates=np.interp(weights, seen, applied))


def _local_view(method: Method, view: WindowView) -> FlowScores:
    if view.local is None:
        raise InvalidValueError(f"{method} needs scores from the model trained at the site")
    return view.local


def _clustered_uncertain(
    view: WindowView, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    from sklearn.cluster import KMeans

    local = _local_view(Method.LOGO, view)
    doubt = np.exp(-np.logaddexp(0, np.abs(local.logits)))
    clusters = KMeans(
        n_clusters=ClusterCount(quota),
        n_init=study_config().baselines.cluster_restarts,
        random_state=generator.integers(np.iinfo(np.int32).max).item(),
    ).fit_predict(local.embeddings.astype(np.float64) * doubt[:, None])
    certainty = np.abs(view.scores)
    by_cluster = np.lexsort((certainty, clusters))
    _, first_places, sizes = np.unique(clusters[by_cluster], return_index=True, return_counts=True)
    turns = np.empty(len(clusters), dtype=np.int64)
    turns[by_cluster] = np.arange(len(clusters)) - np.repeat(first_places, sizes)
    return np.lexsort((certainty, turns))[:quota]


def _probability(scores: ScoreVector) -> ScoreVector:
    floor = study_config().baselines.disagreement.probability_floor
    return np.clip(np.exp(-np.logaddexp(0, -scores)), floor, 1 - floor)


def _disagreement(view: WindowView) -> ScoreVector:
    local = _probability(_local_view(Method.KAFAL, view).logits)
    shared = _probability(view.scores)
    divergence = local * np.log(local / shared) + (1 - local) * np.log((1 - local) / (1 - shared))
    entropy = -shared * np.log(shared) - (1 - shared) * np.log(1 - shared)
    return divergence + study_config().baselines.disagreement.entropy_weight * entropy


def _sample_novelty(view: WindowView, quota: Quota, generator: np.random.Generator) -> Selection:
    settings = study_config().baselines.novelty
    suspicion = (
        settings.boundary_weight * robust_standing(-np.abs(view.scores - view.threshold))
        + settings.distance_weight * robust_standing(view.novelty)
        + settings.score_weight * robust_standing(view.scores)
    )
    floor = Share(study_config().patrol.floor_share * quota / len(view.scores))
    inclusion = exact_quota(1 / (1 + np.exp(-settings.steepness * suspicion)), quota, floor)
    return Selection(
        mask=draw_exact(inclusion, generator),
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, floor),
    )


def _deferral_rates(scores: ScoreVector, cutoffs: ScoreVector, floor: Share) -> InclusionVector:
    steepness = study_config().baselines.conformal_deferral.steepness
    return floor + (1 - floor) * np.exp(-np.logaddexp(0, steepness * (cutoffs - scores)))


def _defer_conformally(view: WindowView, quota: Quota, generator: np.random.Generator) -> Selection:
    settings = study_config().baselines.conformal_deferral
    budget = BudgetShare(quota / len(view.scores))
    floor = Share(study_config().patrol.floor_share * budget)
    seen = view.scores[: settings.calibration_flows]
    lowest, highest = seen.min() - settings.margin_below, seen.max() + settings.margin_above
    cutoffs = np.linspace(lowest, highest, settings.steps)
    expected = _deferral_rates(seen[:, None], cutoffs, floor).sum(axis=0)
    is_affordable = (expected + 1) / (len(seen) + 1) <= budget
    cutoff = np.append(cutoffs[is_affordable], highest)[:1]
    inclusion = _deferral_rates(view.scores, cutoff, floor)
    return Selection(
        mask=generator.random(len(inclusion)) < inclusion,
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, floor),
    )


def _take_top_and_random(
    view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    top_quota = Quota(round(study_config().baselines.top_score_share * quota))
    random_rate = Share((quota - top_quota) / (len(view.scores) - top_quota))
    inclusion = np.full(len(view.scores), random_rate, dtype=np.float64)
    inclusion[_highest(view.scores, top_quota)] = 1
    return Selection(
        mask=draw_exact(inclusion, generator),
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, random_rate),
    )
