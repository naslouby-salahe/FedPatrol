from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.federation.burden import BurdenTally, BurdenWindow
from fedpatrol.federation.inspection import SiteReading
from fedpatrol.federation.setup import Window
from fedpatrol.learning import FlowScores
from fedpatrol.types import DetectionThreshold, SiteCount, SiteIndex
from tests.support import finished_run, run_options, run_request, shorten_study, small_setup


def test_additional_alarm_counts_exclude_confirmed_novel_flows_from_incremental_catches() -> None:
    tally = BurdenTally(SiteCount(2))
    site = SiteIndex(0)
    window = BurdenWindow(
        malicious=np.array([False, False, True, True, True, True]),
        campaigns=np.array([-1, -1, -1, 0, 1, 1]),
        alerted=np.array([True, False, True, True, True, False]),
        additional=np.array([True, False, False, True, True, False]),
        promoted=np.zeros(6, dtype=bool),
        displaced=np.zeros(6, dtype=bool),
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
        "swapped_alerts": 0,
        "promoted_false_positives": 0,
        "displaced_false_positives": 0,
        "promoted_novel_caught": 0,
        "displaced_novel_caught": 0,
        "absent_flows": 6,
        "absent_benign": 2,
        "absent_alerts": 4,
        "absent_false_positives": 1,
        "absent_novel": 3,
        "absent_missed": 1,
    }
    assert not any(tally.evidence(SiteIndex(1)).values())


def test_offline_swap_keeps_the_alarm_budget_and_counts_the_uninspected_catch() -> None:
    tally = BurdenTally(SiteCount(1))
    first = np.array([True, False])
    window = BurdenWindow(
        malicious=first,
        campaigns=np.array([0, -1]),
        alerted=first,
        additional=np.zeros(2, dtype=bool),
        promoted=first,
        displaced=~first,
        confirmed=None,
    )
    tally.record(SiteIndex(0), window)
    counts = tally.evidence(SiteIndex(0))
    assert counts["absent_alerts"] == counts["swapped_alerts"] == 1
    assert counts["promoted_novel_caught"] == counts["displaced_false_positives"] == 1
    assert counts["active_alerts"] == counts["absent_missed"] == 0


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
    assert sum(s.swapped_alerts for s in sites) == sum(r.swapped_alerts for r in rounds)
    assert sum(s.promoted_false_positives for s in sites) == sum(
        r.promoted_false_positives for r in rounds
    )
    assert sum(s.displaced_false_positives for s in sites) == sum(
        r.displaced_false_positives for r in rounds
    )
    assert sum(s.promoted_novel_caught for s in sites) == sum(
        r.promoted_novel_caught for r in rounds
    )
    assert sum(s.displaced_novel_caught for s in sites) == sum(
        r.displaced_novel_caught for r in rounds
    )


def test_alert_swaps_track_false_alarms_and_only_unresolved_novel_flows() -> None:
    window = Window(
        flows=np.zeros((8, 1), dtype=np.float32),
        cells=np.zeros(8, dtype=np.int64),
        malicious=np.array([False, False, True, True, False, True, True, True]),
        campaigns=np.array([-1, -1, 0, -1, -1, 1, 1, 2]),
    )
    initial = SiteReading(
        calibration_scores=np.zeros(8),
        reassigned=None,
        window=window,
        scores=FlowScores(np.array([1, -1, -1, 0, -1, -1, -1, -1], dtype=np.float64), window.flows),
        threshold=DetectionThreshold(0),
        novelty=np.zeros(8),
        local=None,
        anomaly=None,
        additional=np.array([False, True, True, False, False, False, False, False]),
    )
    displaced = np.arange(8) < 4
    promoted = ~displaced
    np.testing.assert_array_equal(initial.alerted, displaced)
    assert not initial.promoted.any()
    assert not initial.displaced.any()
    final = replace(initial, reassigned=promoted)
    np.testing.assert_array_equal(final.alerted, promoted)
    np.testing.assert_array_equal(final.promoted, promoted)
    np.testing.assert_array_equal(final.displaced, displaced)
    tally = BurdenTally(SiteCount(1))
    tally.record(
        SiteIndex(0),
        BurdenWindow(
            malicious=window.malicious,
            campaigns=window.campaigns,
            alerted=final.alerted,
            additional=final.additional,
            promoted=final.promoted,
            displaced=final.displaced,
            confirmed=np.array([False, False, False, False, False, False, False, True]),
        ),
    )
    counts = tally.evidence(SiteIndex(0))
    assert counts["active_alerts"] == counts["swapped_alerts"] == 4
    assert counts["extra_false_positives"] == counts["extra_novel_caught"] == 1
    assert counts["promoted_false_positives"] == counts["active_false_positives"] == 1
    assert counts["displaced_false_positives"] == 2
    assert counts["promoted_novel_caught"] == 2
    assert counts["displaced_novel_caught"] == counts["active_missed"] == 1
