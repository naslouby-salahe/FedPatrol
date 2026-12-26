import numpy as np
import pytest

from fedpatrol.baselines.selection import Selection
from fedpatrol.config import study_config
from fedpatrol.federation.stream import Window
from fedpatrol.federation.verdicts import SiteInspection, VerdictDesk, reported_labels
from fedpatrol.learning.buffer import VerdictBuffer
from fedpatrol.types import CellCount, Method, RoundIndex, Seed, Share, SiteIndex
from tests.support.federation import run_options, run_request

CELLS = 6
ALL_PRESENT = np.ones(2, dtype=np.bool_)


def _inspection(site: int, cell: int, *, malicious: bool = True) -> SiteInspection:
    window = Window(
        flows=np.full((4, 2), site, dtype=np.float32),
        cells=np.array([cell, cell, 0, 0]),
        malicious=np.array([malicious, malicious, False, False]),
        campaigns=np.array([0, 0, -1, -1]),
    )
    mask = np.array([True, False, True, False])
    selection = Selection(mask, np.array([0.5, 0.5, 1, 0]), np.zeros(CELLS))
    alerted = np.zeros(4, dtype=np.bool_)
    return SiteInspection(SiteIndex(site), window, selection, window.malicious, alerted)


def _desk(method: Method = Method.FEDPATROL, dishonest: int = 0, **changes: object) -> VerdictDesk:
    request = run_request(method, options=run_options(**changes))
    return VerdictDesk(request, np.arange(2) < dishonest, CellCount(CELLS))


def _buffers() -> tuple[VerdictBuffer, VerdictBuffer]:
    return VerdictBuffer(Seed(0)), VerdictBuffer(Seed(1))


def test_verdicts_hold_only_the_inspected_flows() -> None:
    verdicts = _inspection(1, 3).verdicts
    assert len(verdicts) == 2
    np.testing.assert_array_equal(verdicts.labels, [True, False])
    np.testing.assert_array_equal(verdicts.inclusion, [0.5, 1])


def test_verdicts_reach_the_owner_and_mark_hot_cells_at_once() -> None:
    desk, buffers = _desk(), _buffers()
    desk.submit(RoundIndex(0), (_inspection(0, 3), _inspection(1, 3)))
    desk.settle(RoundIndex(0), ALL_PRESENT, buffers, np.random.default_rng(0))
    assert (len(buffers[0]), len(buffers[1])) == (2, 2)
    np.testing.assert_array_equal(np.flatnonzero(desk.hot_cells()), [3])
    np.testing.assert_array_equal(desk.visits, [2, 0, 0, 2, 0, 0])


def test_late_verdicts_wait_for_their_round() -> None:
    desk, buffers = _desk(verdict_delay=2), _buffers()
    generator = np.random.default_rng(0)
    desk.submit(RoundIndex(0), (_inspection(0, 3), _inspection(1, 3)))
    for index in (0, 1):
        desk.settle(RoundIndex(index), ALL_PRESENT, buffers, generator)
        assert not len(buffers[0])
        assert not np.any(desk.hot_cells())
    desk.settle(RoundIndex(2), ALL_PRESENT, buffers, generator)
    desk.settle(RoundIndex(3), ALL_PRESENT, buffers, generator)
    assert len(buffers[0]) == 2
    assert desk.hot_cells()[3]


def test_an_absent_site_receives_its_verdicts_when_it_returns() -> None:
    desk, buffers = _desk(), _buffers()
    generator = np.random.default_rng(0)
    desk.submit(RoundIndex(0), (_inspection(0, 3), _inspection(1, 3)))
    desk.settle(RoundIndex(0), np.array([False, True]), buffers, generator)
    assert (len(buffers[0]), len(buffers[1])) == (0, 2)
    assert not np.any(desk.hot_cells())
    desk.settle(RoundIndex(1), ALL_PRESENT, buffers, generator)
    assert (len(buffers[0]), len(buffers[1])) == (2, 2)
    assert not desk.hot_cells()[3]


def test_methods_that_do_not_share_never_see_hot_cells() -> None:
    desk, buffers = _desk(Method.LOGO), _buffers()
    desk.submit(RoundIndex(0), (_inspection(0, 3),))
    desk.settle(RoundIndex(0), ALL_PRESENT, buffers, np.random.default_rng(0))
    assert not np.any(desk.hot_cells())
    assert len(buffers[0]) == 2


def test_a_dishonest_site_invents_malicious_cells_but_not_training_labels() -> None:
    desk, buffers = _desk(dishonest=1), _buffers()
    generator = np.random.default_rng(0)
    for index in range(2):
        desk.submit(RoundIndex(index), (_inspection(0, 0, malicious=False),))
        desk.settle(RoundIndex(index), ALL_PRESENT, buffers, generator)
    assert not np.any(desk.hot_cells())
    for index in range(2, 25):
        desk.submit(RoundIndex(index), (_inspection(0, 0, malicious=False),))
        desk.settle(RoundIndex(index), ALL_PRESENT, buffers, generator)
    assert np.any(desk.hot_cells())
    assert not np.any(buffers[0].contents().labels)
    assert study_config().attacks.false_malicious_flows > 0


@pytest.mark.parametrize("share", [0, 0.1, 1])
def test_wrong_verdicts_flip_the_given_share_of_labels(share: float) -> None:
    window = Window(
        flows=np.zeros((20_000, 1), dtype=np.float32),
        cells=np.zeros(20_000, dtype=np.int64),
        malicious=np.isin(np.arange(20_000) % 2, 0),
        campaigns=np.full(20_000, -1),
    )
    reported = reported_labels(window, Share(share), np.random.default_rng(0))
    assert np.mean(np.logical_xor(reported, window.malicious)) == pytest.approx(share, abs=0.01)
