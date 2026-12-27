from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.federation.alerts import reassign
from fedpatrol.federation.inspection import SiteReading
from fedpatrol.federation.setup import Window
from fedpatrol.learning import FlowScores
from fedpatrol.types import DetectionThreshold, ScoreVector


def _reading(logits: ScoreVector) -> SiteReading:
    count = len(logits)
    return SiteReading(
        calibration_scores=logits,
        reassigned=None,
        window=Window(
            flows=np.zeros((count, 1), dtype=np.float32),
            cells=np.zeros(count, dtype=np.int64),
            malicious=np.zeros(count, dtype=bool),
            campaigns=np.full(count, -1, dtype=np.int64),
        ),
        scores=FlowScores(logits=logits, embeddings=np.zeros((count, 1), dtype=np.float32)),
        threshold=DetectionThreshold(0),
        novelty=np.arange(count, dtype=np.float64),
        local=None,
        anomaly=None,
        additional=np.zeros(count, dtype=bool),
    )


def test_only_the_upper_tail_can_replace_a_model_alert() -> None:
    logits = np.full(80, -4.0)
    logits[0] = 0.1
    logits[-3:] = [-0.001, -0.8, -1.95]
    reading = _reading(logits)
    picked = reassign(reading, np.full(len(logits), 0.2))
    assert np.flatnonzero(picked).tolist() == [78]


def test_tied_maximum_novelty_uses_right_rank_and_stable_flow_order() -> None:
    reading = _reading(np.array([0.5, -1.0, -1.0]))
    reading.novelty[:] = [0, 1, 1]
    assert reassign(reading, np.full(3, 0.3)).tolist() == [False, True, False]


def test_certain_model_alerts_and_additional_alerts_are_protected() -> None:
    reading = _reading(np.array([0.0, 0.1, -0.01, -5.0, -0.1]))
    reading.additional[3] = True
    picked = reassign(reading, np.array([1, 0.1, 0.1, 0.1, 0.1]))
    assert np.flatnonzero(picked).tolist() == [0, 3, 4]
    assert np.flatnonzero(reading.additional).tolist() == [3]


def test_certain_quiet_flow_gets_no_bonus() -> None:
    reading = _reading(np.array([0.1, -0.01]))
    assert np.array_equal(reassign(reading, np.ones(2)), reading.alerted)


@pytest.mark.parametrize("size", [0, 1, 40, 300])
def test_alert_count_is_preserved_independently_of_truth(size: int) -> None:
    rng = np.random.default_rng(42)
    reading = _reading(rng.normal(size=size))
    reading.additional[:] = (rng.random(size) < 0.2) & ~reading.alerted
    inclusion = rng.choice(np.array([0.01, 0.5, 1.0]), size=size)
    picked = reassign(reading, inclusion)
    assert picked.sum() == reading.alerted.sum()
    assert np.all(picked[reading.additional])
    assert np.all(picked[reading.alerted & (inclusion == 1)])
    changed = replace(reading.window, malicious=~reading.window.malicious)
    assert np.array_equal(picked, reassign(replace(reading, window=changed), inclusion))
