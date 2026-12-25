import math
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    CalibrationRule,
    DetectionThreshold,
    EmbeddingMatrix,
    FalsePositiveRate,
    FlowCounts,
    InclusionVector,
    InvalidValueError,
    LabelVector,
    ScoreVector,
    SelectionMask,
    SiteCount,
    SiteIndex,
    SiteVector,
)


@dataclass(frozen=True, slots=True)
class RoundFeedback:
    alerted: SelectionMask
    inspected: SelectionMask
    inclusion: InclusionVector
    reported: LabelVector


def just_above(threshold: DetectionThreshold) -> DetectionThreshold:
    return DetectionThreshold(math.nextafter(threshold, math.inf))


def conformal_threshold(scores: ScoreVector, rate: FalsePositiveRate) -> DetectionThreshold:
    count = len(scores)
    if not count:
        raise InvalidValueError("A detection threshold needs benign calibration scores")
    level = min(math.ceil((1 - rate) * (count + 1)) / count, 1)
    return just_above(DetectionThreshold(np.quantile(scores, level)))


def novelty_distance(embeddings: EmbeddingMatrix, reference: EmbeddingMatrix) -> ScoreVector:
    settings = study_config().learning.novelty
    if len(reference) < settings.fewest_reference_flows:
        return np.zeros(len(embeddings))
    known = reference.astype(np.float64)
    spread = known.var(axis=0)
    floor = max(settings.variance_floor_share * np.median(spread), settings.variance_floor)
    squared = np.square(embeddings - known.mean(axis=0)) / (spread + floor)
    return np.sqrt(squared.mean(axis=1))


class DeploymentCalibration:
    def __init__(self, rule: CalibrationRule, sites: SiteCount) -> None:
        self._rule: CalibrationRule = rule
        self._numerator: SiteVector = np.zeros(sites, dtype=np.float64)
        self._denominator: SiteVector = np.zeros(sites, dtype=np.float64)
        self._rounds: FlowCounts = np.zeros(sites, dtype=np.int64)

    def update(self, site: SiteIndex, feedback: RoundFeedback) -> None:
        flows = len(feedback.alerted)
        if self._rule is CalibrationRule.FIXED or not flows:
            return
        settings = study_config().detection
        positives = feedback.inspected & feedback.reported
        weights = 1 / np.maximum(feedback.inclusion[positives], settings.propensity_floor)
        alerted_positives = np.sum(weights * feedback.alerted[positives])
        self._numerator[site] += (np.count_nonzero(feedback.alerted) - alerted_positives) / flows
        self._denominator[site] += 1 - np.sum(weights) / flows
        self._rounds[site] += 1

    def target_rates(self) -> tuple[FalsePositiveRate, ...]:
        settings = study_config().detection
        target = settings.false_positive_rate
        if self._rule is CalibrationRule.FIXED:
            return tuple(target for _ in range(len(self._rounds)))
        counts = np.maximum(self._rounds, 1)
        observed = self._numerator / counts
        benign = np.maximum(self._denominator / counts, settings.denominator_floor)
        estimated = np.clip(observed / benign, 0, 1)
        adjusted = target - settings.calibration_step * (estimated - target)
        clamped = np.clip(adjusted, settings.smallest_target_rate, settings.largest_target_rate)
        rates: SiteVector = np.where(self._rounds > 0, clamped, np.float64(target))
        return tuple(FalsePositiveRate(np.mean(rates[[site]])) for site in range(len(self._rounds)))
