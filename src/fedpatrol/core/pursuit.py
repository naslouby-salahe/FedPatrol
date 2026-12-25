from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning.network import FlowScores
from fedpatrol.types import (
    CellMask,
    CellVector,
    ClusterCount,
    DetectionThreshold,
    FeatureMatrix,
    PursuitRule,
    Quota,
    RowIndices,
    ScoreVector,
    SelectionMask,
    Share,
)


@dataclass(frozen=True, slots=True)
class PursuitView:
    scores: ScoreVector
    threshold: DetectionThreshold
    cells: CellVector
    hot: CellMask
    novelty: ScoreVector
    second_opinion: FlowScores | None
    spread_share: Share
    rule: PursuitRule


def robust_standing(values: ScoreVector) -> ScoreVector:
    if not len(values):
        return values
    settings = study_config().pursuit
    offsets = values - np.median(values)
    spread = np.median(np.abs(offsets), keepdims=True)
    standing = offsets / (settings.normal_consistency * spread + settings.deviation_floor)
    return np.clip(standing, -settings.largest_standing, settings.largest_standing)


def cluster_order(clusters: CellVector, ranking: ScoreVector, quota: Quota) -> RowIndices:
    by_cluster = np.lexsort((ranking, clusters))
    sorted_clusters = clusters[by_cluster]
    cuts = np.flatnonzero(np.diff(sorted_clusters)) + 1
    first_places = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(sorted_clusters)]])
    sizes = ends - first_places
    turns = np.empty(len(clusters), dtype=np.int64)
    turns[by_cluster] = np.arange(len(clusters)) - np.repeat(first_places, sizes)
    return np.lexsort((ranking, turns))[:quota]


def cluster_points(
    points: FeatureMatrix, wanted: Quota, generator: np.random.Generator
) -> CellVector:
    from sklearn.cluster import KMeans

    distinct = len(np.unique(points, axis=0))
    count = min(wanted, distinct)
    if count <= 1:
        return np.zeros(len(points), dtype=np.int64)
    return (
        KMeans(
            n_clusters=ClusterCount(count),
            n_init=study_config().pursuit.cluster_restarts,
            random_state=generator.integers(np.iinfo(np.int32).max).item(),
        )
        .fit_predict(points)
        .astype(np.int64)
    )


def _doubt_clusters(
    opinion: FlowScores, quota: Quota, generator: np.random.Generator
) -> CellVector:
    doubt = np.exp(-np.logaddexp(0, np.abs(opinion.logits)))
    return cluster_points(opinion.embeddings.astype(np.float64) * doubt[:, None], quota, generator)


def spread_over_doubt(
    opinion: FlowScores, scores: ScoreVector, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    clusters = _doubt_clusters(opinion, quota, generator)
    return cluster_order(clusters, np.abs(scores), quota)


def _opinion_strength(opinion: ScoreVector, scores: ScoreVector, rule: PursuitRule) -> ScoreVector:
    match rule:
        case PursuitRule.SITE_SCORE:
            return opinion
        case PursuitRule.UNSIGNED:
            return np.abs(opinion - scores)
        case _:
            return opinion - scores


def _priority_scores(view: PursuitView, rows: RowIndices) -> ScoreVector:
    settings = study_config().pursuit
    scores = view.scores[rows]
    priority = settings.boundary_weight * robust_standing(
        -np.abs(scores - view.threshold)
    ) + settings.novelty_weight * robust_standing(view.novelty[rows])
    if view.second_opinion is not None:
        strength = _opinion_strength(view.second_opinion.logits[rows], scores, view.rule)
        priority = priority + settings.opinion_weight * robust_standing(strength)
    return priority


def _hottest(view: PursuitView, quota: Quota, priority: ScoreVector | None) -> RowIndices:
    quiet = np.flatnonzero((view.scores < view.threshold) & view.hot[view.cells])
    key = view.scores[quiet] if priority is None else priority[quiet]
    ranked = np.argsort(-key, kind="stable")
    return quiet[ranked[: round(study_config().pursuit.hot_share * quota)]]


def _spread_pick(
    view: PursuitView, left: RowIndices, spread: Quota, generator: np.random.Generator
) -> RowIndices:
    opinion = view.second_opinion
    if opinion is None:
        return np.empty(0, dtype=np.int64)
    doubted = FlowScores(opinion.logits[left], opinion.embeddings[left])
    if view.rule is PursuitRule.PRIORITY_CLUSTERED:
        clusters = _doubt_clusters(doubted, spread, generator)
        ranking = -_priority_scores(view, left)
        return left[cluster_order(clusters, ranking, spread)]
    return left[spread_over_doubt(doubted, view.scores[left], spread, generator)]


def select_pursuit(
    view: PursuitView, quota: Quota, generator: np.random.Generator
) -> SelectionMask:
    flows = len(view.scores)
    if quota >= flows:
        return np.ones(flows, dtype=np.bool_)
    selected = np.zeros(flows, dtype=np.bool_)
    if quota == 0:
        return selected
    hot_priority = (
        _priority_scores(view, np.arange(flows, dtype=np.int64))
        if view.rule is PursuitRule.PRIORITY_CLUSTERED
        else None
    )
    selected[_hottest(view, quota, hot_priority)] = True
    remaining = Quota(quota - np.count_nonzero(selected).item())
    opinion = view.second_opinion
    spread = Quota(0 if opinion is None else round(view.spread_share * remaining))
    available = np.flatnonzero(~selected)
    priority = _priority_scores(view, available)
    selected[available[np.argsort(-priority, kind="stable")[: remaining - spread]]] = True
    if opinion is not None and spread:
        selected[_spread_pick(view, np.flatnonzero(~selected), spread, generator)] = True
    return selected
