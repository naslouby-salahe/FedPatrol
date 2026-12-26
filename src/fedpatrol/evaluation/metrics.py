from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import DetectionQuality
from fedpatrol.learning.thresholds import conformal_threshold, just_above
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
    target_rate: FalsePositiveRate | None
    exposed_families: frozenset[FamilyName] | None


@dataclass(frozen=True, slots=True)
class _RankingQuality:
    ranking: Share
    precision: Share


def _alert_share(scores: ScoreVector, threshold: DetectionThreshold) -> Share:
    return Share(np.mean(scores >= threshold))


def _matched_threshold(test_scores: ScoreVector, rate: FalsePositiveRate) -> DetectionThreshold:
    return just_above(DetectionThreshold(np.quantile(test_scores, 1 - rate)))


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
        ranking=Share(min(roc_auc_score(labels, scores), 1)),
        precision=Share(min(average_precision_score(labels, scores), 1)),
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


@dataclass(frozen=True, slots=True)
class _SiteAlerts:
    sites: tuple[SiteScores, ...]
    thresholds: tuple[DetectionThreshold, ...]

    @property
    def false_positives(self) -> Share:
        return _average(
            _alert_share(site.test_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        )

    @property
    def known_detection(self) -> Share:
        return _average(
            _alert_share(site.known_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        )

    @property
    def novel_by_site(self) -> list[MeasureVector]:
        return [
            _family_detection(site.family_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        ]

    @property
    def novel_detection(self) -> Share:
        return _average(shares.mean() for shares in self.novel_by_site)

    @property
    def evader_detection(self) -> Share | None:
        evaders = [
            _family_detection(site.evader_scores, threshold).mean()
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.evader_scores
        ]
        return _average(evaders) if evaders else None

    @property
    def attacked_detection(self) -> Share | None:
        values = [
            _alert_share(scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.exposed_families is not None
            for family, scores in site.family_scores.items()
            if family in site.exposed_families
        ]
        return _average(values) if values else None

    @property
    def unexposed_detection(self) -> Share | None:
        values = [
            _alert_share(scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.exposed_families is not None
            for family, scores in site.family_scores.items()
            if family not in site.exposed_families
        ]
        return _average(values) if values else None


def _at_own_thresholds(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> _SiteAlerts:
    thresholds = (conformal_threshold(site.threshold_scores, rate) for site in sites)
    return _SiteAlerts(tuple(sites), tuple(thresholds))


def _at_calibrated_thresholds(
    sites: Sequence[SiteScores], fallback: FalsePositiveRate
) -> _SiteAlerts:
    thresholds = (
        conformal_threshold(
            site.threshold_scores, fallback if site.target_rate is None else site.target_rate
        )
        for site in sites
    )
    return _SiteAlerts(tuple(sites), tuple(thresholds))


def _at_matched_thresholds(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> _SiteAlerts:
    thresholds = (_matched_threshold(site.test_scores, rate) for site in sites)
    return _SiteAlerts(tuple(sites), tuple(thresholds))


@step
def measure_detection(sites: Sequence[SiteScores]) -> DetectionQuality:
    _require_scores(sites)
    rates = study_config().detection
    usual, strict = rates.false_positive_rate, rates.strict_false_positive_rate
    own = _at_calibrated_thresholds(sites, usual)
    own_strict = _at_own_thresholds(sites, strict)
    matched = _at_matched_thresholds(sites, usual)
    rankings = [
        [_family_ranking(site.test_scores, scores) for scores in site.family_scores.values()]
        for site in sites
    ]
    return DetectionQuality(
        false_positive_rate=own.false_positives,
        strict_false_positive_rate=own_strict.false_positives,
        novel_detection=own.novel_detection,
        strict_novel_detection=own_strict.novel_detection,
        matched_detection=matched.novel_detection,
        strict_matched_detection=_at_matched_thresholds(sites, strict).novel_detection,
        weakest_family_detection=_average(shares.min() for shares in matched.novel_by_site),
        ranking_quality=_average(_average(each.ranking for each in site) for site in rankings),
        precision_quality=_average(_average(each.precision for each in site) for site in rankings),
        known_detection=matched.known_detection,
        evader_detection=matched.evader_detection,
        pooled_matched_detection=_pooled_matched_detection(sites, usual),
        attacked_site_detection=matched.attacked_detection,
        unexposed_peer_detection=matched.unexposed_detection,
    )
