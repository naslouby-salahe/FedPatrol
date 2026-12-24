from array import array

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    InclusionVector,
    InvalidValueError,
    LabelVector,
    MissedShareEstimate,
    Quota,
    ScoreVector,
    SelectionMask,
    Share,
)


def exact_quota(weights: ScoreVector, quota: Quota, floor: Share) -> InclusionVector:
    flows = len(weights)
    if quota == 0 or flows == 0:
        return np.zeros(flows, dtype=np.float64)
    if quota >= flows:
        return np.ones(flows, dtype=np.float64)
    smallest = study_config().patrol.smallest_share
    lowest = min(max(floor, smallest), quota / flows)
    positive = np.maximum(weights, smallest)
    ordered = np.sort(positive)
    running = np.concatenate([[0], np.cumsum(ordered)])
    scales = np.sort(np.concatenate([lowest / ordered, 1 / ordered]))
    at_floor = np.searchsorted(ordered, lowest / scales, side="right")
    below_one = np.maximum(np.searchsorted(ordered, 1 / scales), at_floor)
    totals = (
        lowest * at_floor + flows - below_one + scales * (running[below_one] - running[at_floor])
    )
    return np.clip(np.interp(quota, totals, scales) * positive, lowest, 1)


def _settle_pairs(rates: InclusionVector, draws: InclusionVector) -> SelectionMask:
    has_won = [False] * len(rates)
    carried = 0
    held, *others = array("d", rates.tobytes())
    for challenger, (rate, draw) in enumerate(
        zip(others, array("d", draws.tobytes()), strict=True), start=1
    ):
        combined = held + rate
        is_full = combined >= 1
        carried_wins = draw * (2 - combined) < 1 - rate if is_full else draw * combined < held
        winner, loser = (carried, challenger) if carried_wins else (challenger, carried)
        if is_full:
            has_won[winner] = True
        carried = loser if is_full else winner
        held = combined - is_full
    has_won[carried] = 2 * held > 1
    return np.array(has_won, dtype=np.bool_)


def draw_exact(inclusion: InclusionVector, generator: np.random.Generator) -> SelectionMask:
    total = np.sum(inclusion)
    if abs(total - round(total)) > study_config().patrol.largest_quota_error:
        raise InvalidValueError(f"Inclusion rates add up to {total}, not to a whole quota")
    selected = inclusion >= 1
    undecided = generator.permutation(np.flatnonzero((inclusion > 0) & ~selected))[::-1]
    if len(undecided):
        draws = generator.random(len(undecided) - 1)
        selected[undecided] = _settle_pairs(inclusion[undecided], draws)
    return selected


def estimate_missed(
    inspected: SelectionMask,
    inclusion: InclusionVector,
    malicious: LabelVector,
    alerted: SelectionMask,
) -> MissedShareEstimate:
    if not len(inspected):
        return MissedShareEstimate(0)
    missed = inspected & malicious & ~alerted
    return MissedShareEstimate((1 / inclusion[missed]).sum() / len(inspected))
