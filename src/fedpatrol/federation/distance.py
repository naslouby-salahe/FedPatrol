from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.evaluation import SiteScores
from fedpatrol.types import FlowMatrix, ScoreVector, Share


@dataclass(frozen=True, slots=True)
class ScoredFlows:
    queries: Sequence[FlowMatrix]
    final: Sequence[ScoreVector]
    corrected: Sequence[ScoreVector]


def distance_bonus(bootstrap: FlowMatrix, queries: FlowMatrix, final: ScoreVector) -> ScoreVector:
    from sklearn.neighbors import NearestNeighbors

    settings = study_config().detection
    limit = settings.distance_limit
    weight = np.clip(final + limit, 0, 1)
    active = weight > 0
    bonus = np.zeros(len(final), dtype=np.float64)
    if len(bootstrap) < settings.distance_neighbors or not active.any():
        return bonus
    neighbors = NearestNeighbors(
        n_neighbors=settings.distance_neighbors, algorithm="brute", n_jobs=1
    ).fit(bootstrap.astype(np.float64))
    distances, _ = neighbors.kneighbors(queries[active].astype(np.float64))
    evidence = np.log(np.maximum(distances[:, -1], 1))
    bonus[active] = np.minimum(evidence, limit) * weight[active]
    return bonus


def adjusted_site(
    site: SiteScores, bootstrap: FlowMatrix, batch: ScoredFlows, share: Share
) -> SiteScores:
    lengths = [len(rows) for rows in batch.queries]
    bonus = distance_bonus(bootstrap, np.concatenate(batch.queries), np.concatenate(batch.final))
    parts = np.split(bonus, np.cumsum(lengths)[:-1])
    scores = iter(
        score + share * change for score, change in zip(batch.corrected, parts, strict=True)
    )
    return replace(
        site,
        threshold_scores=next(scores),
        test_scores=next(scores),
        known_scores=next(scores),
        family_scores={family: next(scores) for family in site.family_scores},
        evader_scores={family: next(scores) for family in site.evader_scores},
    )
