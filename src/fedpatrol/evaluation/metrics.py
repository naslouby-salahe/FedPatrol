from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import DetectionQuality
from fedpatrol.learning.thresholds import conformal_threshold
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    DetectionThreshold,
    FalsePositiveRate,
    FamilyName,
    InvalidValueError,
    MeasureVector,
    ScoreVector,
    Share,
)


@dataclass(frozen=True, slots=True)
class SiteScores:
    threshold_scores: ScoreVector
    test_scores: ScoreVector
    family_scores: Mapping[FamilyName, ScoreVector]
    known_scores: ScoreVector
    evader_scores: Mapping[FamilyName, ScoreVector]


@dataclass(frozen=True, slots=True)
class _RankingQuality:
    ranking: Share
    precision: Share


def _alert_share(scores: ScoreVector, threshold: DetectionThreshold) -> Share:
    return Share(np.mean(scores >= threshold))


def _matched_threshold(test_scores: ScoreVector, rate: FalsePositiveRate) -> DetectionThreshold:
    return DetectionThreshold(np.quantile(test_scores, 1 - rate))


def _family_detection(
    families: Mapping[FamilyName, ScoreVector], threshold: DetectionThreshold
) -> MeasureVector:
    return np.array([_alert_share(scores, threshold) for scores in families.values()])


def _average(shares: Iterable[Share | np.float64]) -> Share:
    return Share(np.mean(np.array(list(shares))))


def _family_ranking(benign: ScoreVector, malicious: ScoreVector) -> _RankingQuality:
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.concatenate([np.zeros(len(benign)), np.ones(len(malicious))])
    scores = np.concatenate([benign, malicious])
    return _RankingQuality(
        ranking=Share(roc_auc_score(labels, scores)),
        precision=Share(average_precision_score(labels, scores)),
    )


def _pooled_matched_detection(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> Share:
    threshold = _matched_threshold(np.concatenate([site.test_scores for site in sites]), rate)
    families = sorted({family for site in sites for family in site.family_scores})
    pooled = {
        family: np.concatenate(
            [site.family_scores[family] for site in sites if family in site.family_scores]
        )
        for family in families
    }
    return _average(_family_detection(pooled, threshold))


def _require_scores(sites: Sequence[SiteScores]) -> None:
    if not sites:
        raise InvalidValueError("Detection cannot be measured without sites")
    for site in sites:
        needed = (site.test_scores, site.known_scores, *site.family_scores.values())
        if not site.family_scores or not all(map(len, (*needed, *site.evader_scores.values()))):
            raise InvalidValueError("Every site needs test, known and novel family scores")


@step
def measure_detection(sites: Sequence[SiteScores]) -> DetectionQuality:
    _require_scores(sites)
    rates = study_config().detection
    usual, strict = rates.false_positive_rate, rates.strict_false_positive_rate
    own = [conformal_threshold(site.threshold_scores, usual) for site in sites]
    own_strict = [conformal_threshold(site.threshold_scores, strict) for site in sites]
    matched = [_matched_threshold(site.test_scores, usual) for site in sites]
    matched_strict = [_matched_threshold(site.test_scores, strict) for site in sites]

    def false_positives(thresholds: Sequence[DetectionThreshold]) -> Share:
        return _average(map(_alert_share, [site.test_scores for site in sites], thresholds))

    def by_site(thresholds: Sequence[DetectionThreshold]) -> list[MeasureVector]:
        return list(map(_family_detection, [site.family_scores for site in sites], thresholds))

    matched_by_site = by_site(matched)
    rankings = [
        [_family_ranking(site.test_scores, scores) for scores in site.family_scores.values()]
        for site in sites
    ]
    evaders = [
        _family_detection(site.evader_scores, threshold).mean()
        for site, threshold in zip(sites, matched, strict=True)
        if site.evader_scores
    ]
    return DetectionQuality(
        false_positive_rate=false_positives(own),
        strict_false_positive_rate=false_positives(own_strict),
        novel_detection=_average(shares.mean() for shares in by_site(own)),
        strict_novel_detection=_average(shares.mean() for shares in by_site(own_strict)),
        matched_detection=_average(shares.mean() for shares in matched_by_site),
        strict_matched_detection=_average(shares.mean() for shares in by_site(matched_strict)),
        weakest_family_detection=_average(shares.min() for shares in matched_by_site),
        ranking_quality=_average(_average(each.ranking for each in site) for site in rankings),
        precision_quality=_average(_average(each.precision for each in site) for site in rankings),
        known_detection=_average(map(_alert_share, [site.known_scores for site in sites], matched)),
        evader_detection=_average(evaders) if evaders else None,
        pooled_matched_detection=_pooled_matched_detection(sites, usual),
    )
