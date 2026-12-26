import numpy as np

from fedpatrol.config import study_config
from fedpatrol.federation.inspection import SiteReading
from fedpatrol.types import InclusionVector, SelectionMask


def reassign(reading: SiteReading, inclusion: InclusionVector) -> SelectionMask:
    selected = reading.additional.copy()
    margin = reading.scores.logits - reading.threshold
    model = margin >= 0
    slots = np.count_nonzero(model & ~selected).item()
    if not slots:
        return selected
    settings = study_config().detection
    tail = settings.novelty_tail
    novelty = reading.novelty
    percentile = np.searchsorted(np.sort(novelty), novelty, side="right") / len(novelty)
    bonus = settings.novelty_bonus * np.clip((percentile - (1 - tail)) / tail, 0, 1)
    priority = margin + bonus * (inclusion < 1)
    priority[model & (inclusion >= 1)] = np.inf
    priority[selected] = -np.inf
    selected[np.argsort(-priority, kind="stable")[:slots]] = True
    return selected
