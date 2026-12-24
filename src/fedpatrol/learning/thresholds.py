import math

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    DetectionThreshold,
    EmbeddingMatrix,
    FalsePositiveRate,
    InvalidValueError,
    ScoreVector,
)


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
