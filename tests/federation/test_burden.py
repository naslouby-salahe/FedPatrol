from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.federation.burden import BurdenTally, BurdenWindow
from fedpatrol.types import SiteCount, SiteIndex
from tests.support import finished_run, run_options, run_request, shorten_study, small_setup


def test_additional_alarm_counts_exclude_confirmed_novel_flows_from_incremental_catches() -> None:
    tally = BurdenTally(SiteCount(2))
    site = SiteIndex(0)
    window = BurdenWindow(
        malicious=np.array([False, False, True, True, True, True]),
        campaigns=np.array([-1, -1, -1, 0, 1, 1]),
        alerted=np.array([True, False, True, True, True, False]),
        additional=np.array([True, False, False, True, True, False]),
        confirmed=np.array([False, False, False, True, False, False]),
    )
    for _ in range(2):
        tally.record(site, window)
    tally.record(site, replace(window, confirmed=None, additional=np.zeros(6, dtype=bool)))
    counts = tally.evidence(site)
    assert counts == {
        "active_benign": 4,
        "active_alerts": 8,
        "active_false_positives": 2,
        "active_novel": 6,
        "active_missed": 2,
        "extra_alerts": 6,
        "extra_false_positives": 2,
        "extra_novel_caught": 2,
        "absent_flows": 6,
        "absent_benign": 2,
        "absent_alerts": 4,
        "absent_false_positives": 1,
        "absent_novel": 3,
        "absent_missed": 1,
    }
    assert not any(tally.evidence(SiteIndex(1)).values())


def test_site_burden_reconciles_rounds_and_misses_during_dropout() -> None:
    shorten_study(rounds=10)
    request = run_request(options=run_options(dropout=0.3))
    quality = finished_run(request, small_setup()).finish()
    sites = quality.audits
    rounds = quality.rounds
    assert sum(s.eligible for s in sites) == sum(r.eligible for r in rounds)
    assert sum(s.absent_flows for s in sites) == sum(r.absent for r in rounds) > 0
    assert sum(s.active_novel + s.absent_novel for s in sites) == quality.novel_flows
    missed = sum(s.active_missed + s.absent_missed for s in sites)
    assert missed / quality.novel_flows == pytest.approx(quality.missed_malware)
    assert sum(s.extra_alerts for s in sites) == sum(r.extra_alerts for r in rounds)
    assert sum(s.extra_false_positives for s in sites) == sum(
        r.extra_false_positives for r in rounds
    )
    assert sum(s.extra_novel_caught for s in sites) == sum(r.extra_novel_caught for r in rounds)
