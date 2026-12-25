from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning.network import FlowScores
from fedpatrol.types import (
    CellMask,
    CellVector,
    ClusterCount,
    DetectionThreshold,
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


def spread_over_doubt(
    opinion: FlowScores, scores: ScoreVector, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    from sklearn.cluster import KMeans

    doubt = np.exp(-np.logaddexp(0, np.abs(opinion.logits)))
    clusters = KMeans(
        n_clusters=ClusterCount(quota),
        n_init=study_config().pursuit.cluster_restarts,
        random_state=generator.integers(np.iinfo(np.int32).max).item(),
    ).fit_predict(opinion.embeddings.astype(np.float64) * doubt[:, None])
    certainty = np.abs(scores)
    by_cluster = np.lexsort((certainty, clusters))
    _, first_places, sizes = np.unique(clusters[by_cluster], return_index=True, return_counts=True)
    turns = np.empty(len(clusters), dtype=np.int64)
    turns[by_cluster] = np.arange(len(clusters)) - np.repeat(first_places, sizes)
    return np.lexsort((certainty, turns))[:quota]


def _hottest(view: PursuitView, quota: Quota) -> RowIndices:
    quiet = np.flatnonzero((view.scores < view.threshold) & view.hot[view.cells])
    ranked = np.argsort(-view.scores[quiet], kind="stable")
    return quiet[ranked[: round(study_config().pursuit.hot_share * quota)]]


def _opinion_strength(opinion: ScoreVector, scores: ScoreVector, rule: PursuitRule) -> ScoreVector:
    match rule:
        case PursuitRule.SITE_SCORE:
            return opinion
        case PursuitRule.UNSIGNED:
            return np.abs(opinion - scores)
        case _:
            return opinion - scores


def _most_suspicious(view: PursuitView, available: RowIndices, quota: Quota) -> RowIndices:
    settings = study_config().pursuit
    scores = view.scores[available]
    priority = settings.boundary_weight * robust_standing(
        -np.abs(scores - view.threshold)
    ) + settings.novelty_weight * robust_standing(view.novelty[available])
    if view.second_opinion is not None:
        strength = _opinion_strength(view.second_opinion.logits[available], scores, view.rule)
        priority = priority + settings.opinion_weight * robust_standing(strength)
    return available[np.argsort(-priority, kind="stable")[:quota]]


def select_pursuit(
    view: PursuitView, quota: Quota, generator: np.random.Generator
) -> SelectionMask:
    flows = len(view.scores)
    if quota >= flows:
        return np.ones(flows, dtype=np.bool_)
    selected = np.zeros(flows, dtype=np.bool_)
    if quota == 0:
        return selected
    selected[_hottest(view, quota)] = True
    remaining = Quota(quota - np.count_nonzero(selected).item())
    opinion = view.second_opinion
    spread = Quota(0 if opinion is None else round(view.spread_share * remaining))
    available = np.flatnonzero(~selected)
    selected[_most_suspicious(view, available, Quota(remaining - spread))] = True
    if opinion is not None and spread:
        left = np.flatnonzero(~selected)
        doubted = FlowScores(opinion.logits[left], opinion.embeddings[left])
        selected[left[spread_over_doubt(doubted, view.scores[left], spread, generator)]] = True
    return selected
