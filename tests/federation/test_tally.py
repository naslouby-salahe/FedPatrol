import json

import numpy as np
import pytest

from fedpatrol.attacks.campaigns import Campaign
from fedpatrol.baselines.selection import Selection
from fedpatrol.federation.communication import RunTraffic
from fedpatrol.federation.stream import Window
from fedpatrol.federation.tally import InspectionTally, WindowResult
from fedpatrol.federation.verdicts import SiteInspection
from fedpatrol.types import (
    FamilyName,
    Kibibytes,
    LogEvent,
    Method,
    Quota,
    RoundIndex,
    SiteCount,
    SiteIndex,
    VerdictDelay,
)
from tests.support.run_log import logged

TRAFFIC = RunTraffic(coordination_kibibytes=Kibibytes(3), model_kibibytes=Kibibytes(5))


def _tally(delay: int = 0) -> InspectionTally:
    campaigns = [
        Campaign(family=FamilyName(name), start=RoundIndex(start), victims=(SiteIndex(0),))
        for name, start in (("backdoor", 2), ("injection", 4))
    ]
    return InspectionTally(campaigns, VerdictDelay(delay), SiteCount(2))


def _flags(text: str) -> np.ndarray:
    return np.array([letter == "x" for letter in text])


def _result(
    campaigns: list[int], alerted: str, inspected: str, confirmed: str | None = None
) -> WindowResult:
    return WindowResult(
        campaigns=np.array(campaigns),
        alerted=_flags(alerted),
        inspected=_flags(inspected),
        confirmed=_flags(inspected if confirmed is None else confirmed),
    )


def test_a_hand_computed_run() -> None:
    tally = _tally()
    tally.add_window(_result([-1, 0, 0, 0], "x...", "x..."), RoundIndex(2))
    tally.add_window(_result([-1, 0, 0, 1], ".x..", "..x."), RoundIndex(5))
    tally.add_window(_result([-1, 0, 1, 1], "..x.", "...."), RoundIndex(6))
    tally.add_budget(_flags("x..."), Quota(1))
    tally.add_budget(_flags("xx.."), Quota(1))
    quality = tally.quality(TRAFFIC)
    assert quality.novel_flows == 9
    assert quality.missed_malware == pytest.approx((3 + 1 + 2) / 9)
    assert quality.inspected_malware == pytest.approx(1 / 9)
    assert quality.discovery_delay == pytest.approx(((5 - 2) + (20 - 4)) / 2)
    assert quality.undiscovered_families == 0.5
    assert quality.mean_inspected_share == pytest.approx(3 / 8)
    assert quality.mean_budget_violation == pytest.approx(1 / 8)
    assert quality.largest_budget_violation == pytest.approx(1 / 4)
    assert (quality.coordination_kibibytes, quality.model_kibibytes) == (3, 5)


def test_an_inspected_flow_with_a_wrong_benign_verdict_is_still_missed() -> None:
    tally = _tally()
    tally.add_budget(_flags("x."), Quota(1))
    tally.add_window(_result([0, 0], "..", "x.", ".."), RoundIndex(3))
    quality = tally.quality(TRAFFIC)
    assert (quality.missed_malware, quality.inspected_malware) == (1, 0.5)
    assert quality.undiscovered_families == 1


@pytest.mark.parametrize(("found", "delay", "expected"), [(3, 2, 3), (17, 3, 18), (3, 0, 1)])
def test_a_campaign_is_known_only_once_its_verdict_arrives(
    found: int, delay: int, expected: int
) -> None:
    tally = _tally(delay)
    tally.add_budget(_flags("x"), Quota(1))
    tally.add_window(_result([0], ".", "x"), RoundIndex(found))
    tally.add_window(_result([0], ".", "x"), RoundIndex(found + 1))
    assert tally.quality(TRAFFIC).discovery_delay == pytest.approx((expected + 16) / 2)


def test_the_estimate_of_quiet_malware_is_logged_next_to_the_truth() -> None:
    tally = _tally()
    tally.report_estimate(Method.FEDPATROL)
    assert not logged(LogEvent.QUIET_MALWARE_ESTIMATED)
    window = Window(
        flows=np.zeros((4, 2), dtype=np.float32),
        cells=np.zeros(4, dtype=np.int64),
        malicious=_flags("xx.x"),
        campaigns=np.array([0, 0, -1, 0]),
    )
    selection = Selection(_flags("x..x"), np.array([0.5, 0.5, 0.5, 0.5]), np.zeros(1))
    inspection = SiteInspection(SiteIndex(0), window, selection, window.malicious, _flags("...x"))
    tally.add_estimate(inspection, _flags("...x"))
    tally.report_estimate(Method.FEDPATROL)
    (record,) = logged(LogEvent.QUIET_MALWARE_ESTIMATED)
    assert json.loads(json.dumps([record["estimated"], record["actual"]])) == [0.5, 0.5]
    tally.add_budget(_flags("x..x"), Quota(2))
    quality = tally.quality(TRAFFIC)
    assert quality.quiet_audit_error == pytest.approx(0.0)
    assert quality.fpr_audit_error == pytest.approx(0.0)
