import math

import pytest

from fedpatrol.types import CallCount, DurationSeconds, InvalidValueError, LogRetention, Percent


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0])
def test_durations_reject_impossible_values(value: float) -> None:
    with pytest.raises(InvalidValueError):
        DurationSeconds(value)


def test_counts_and_shares_reject_values_outside_their_range() -> None:
    with pytest.raises(InvalidValueError):
        CallCount(-1)
    with pytest.raises(InvalidValueError):
        LogRetention(0)
    with pytest.raises(InvalidValueError):
        Percent(101)
