import math
from collections.abc import Sequence

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    FlowCount,
    InvalidValueError,
    ModelBatch,
    ModelWeights,
    Share,
)


def average_models(models: Sequence[ModelWeights], sizes: Sequence[FlowCount]) -> ModelWeights:
    if not sum(sizes):
        raise InvalidValueError("Averaging models needs at least one flow")
    stacked = np.stack(models).astype(np.float64)
    return np.average(stacked, axis=0, weights=sizes).astype(np.float32)


def _clipped(changes: ModelBatch) -> ModelBatch:
    settings = study_config().learning.aggregation
    if len(changes) < settings.fewest_to_clip:
        return changes
    norms = np.linalg.norm(changes.astype(np.float64), axis=1)
    limit = max(settings.clip_multiplier * np.median(norms), settings.smallest_norm_limit)
    scale = limit / np.maximum(norms, limit)
    return (changes * scale[:, np.newaxis]).astype(np.float32)


def aggregate(
    current: ModelWeights,
    updates: Sequence[ModelWeights],
    sizes: Sequence[FlowCount],
    trim: Share,
) -> ModelWeights:
    if not updates:
        return current.copy()
    count = len(updates)
    changes = _clipped(np.stack(updates) - current)
    dropped = min(math.floor(trim * count), (count - 1) // 2)
    if not dropped or count < study_config().learning.aggregation.fewest_to_trim:
        return current + average_models(tuple(changes), sizes)
    middle = np.sort(changes, axis=0)[dropped : count - dropped]
    return current + middle.mean(axis=0, dtype=np.float64).astype(np.float32)
