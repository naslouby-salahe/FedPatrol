from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    CellMask,
    CellVector,
    DetectionThreshold,
    Quota,
    ScoreVector,
    SelectionMask,
)


@dataclass(frozen=True, slots=True)
class PursuitView:
    scores: ScoreVector
    threshold: DetectionThreshold
    cells: CellVector
    hot: CellMask
    novelty: ScoreVector


def robust_standing(values: ScoreVector) -> ScoreVector:
    if not len(values):
        return values
    settings = study_config().pursuit
    offsets = values - np.median(values)
    spread = np.median(np.abs(offsets), keepdims=True)
    standing = offsets / (settings.normal_consistency * spread + settings.deviation_floor)
    return np.clip(standing, -settings.largest_standing, settings.largest_standing)


def select_pursuit(view: PursuitView, quota: Quota) -> SelectionMask:
    flows = len(view.scores)
    if quota >= flows:
        return np.ones(flows, dtype=np.bool_)
    selected = np.zeros(flows, dtype=np.bool_)
    if quota == 0:
        return selected
    settings = study_config().pursuit
    quiet_in_hot = np.flatnonzero((view.scores < view.threshold) & view.hot[view.cells])
    ranked = np.argsort(-view.scores[quiet_in_hot], kind="stable")
    selected[quiet_in_hot[ranked[: round(settings.hot_share * quota)]]] = True
    available = np.flatnonzero(~selected)
    nearness = -np.abs(view.scores[available] - view.threshold)
    priority = settings.boundary_weight * robust_standing(
        nearness
    ) + settings.novelty_weight * robust_standing(view.novelty[available])
    remaining = quota - np.count_nonzero(selected)
    selected[available[np.argsort(-priority, kind="stable")[:remaining]]] = True
    return selected
