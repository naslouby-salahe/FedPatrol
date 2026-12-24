import numpy as np
import pytest

from fedpatrol.federation.setup import RunRequest
from fedpatrol.federation.stream import (
    RunStream,
    StreamMoment,
    Window,
    claims_in_attacked_cells,
    draw_windows,
    open_randomness,
    open_stream,
    present_sites,
    site_budgets,
)
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    CellRates,
    Method,
    RoundIndex,
    Seed,
    Share,
    SiteCount,
)
from tests.support.federation import rows_of, run_options, run_request, small_setup


def _stream(request: RunRequest) -> RunStream:
    return open_stream(request, small_setup(), open_randomness(request.seed).schedule)


def _windows(
    request: RunRequest, round_index: int, credit: CellRates | None = None
) -> tuple[Window, ...]:
    moment = StreamMoment(RoundIndex(round_index), credit)
    return draw_windows(_stream(request), moment, open_randomness(request.seed))


def test_a_window_holds_its_flows_labels_cells_and_campaigns_together() -> None:
    request = run_request(attack=Attack.OPPORTUNISTIC)
    stream, setup = _stream(request), small_setup()
    novel = [pool.flows for pool in setup.novel.stream.values()]
    for site, window in enumerate(_windows(request, 6)):
        visiting = [index for index, item in enumerate(stream.campaigns) if site in item.victims]
        assert len(window.flows) == 300 + 3 * len(visiting)
        np.testing.assert_array_equal(window.malicious, window.campaigns >= 0)
        np.testing.assert_array_equal(window.cells, setup.codebook.assign(window.flows))
        assert set(window.campaigns[window.malicious]) == set(visiting)
        benign = rows_of(setup.sites[site].stream)
        assert rows_of(window.flows[~window.malicious]) <= benign
        for index in visiting:
            found = rows_of(window.flows[window.campaigns == index])
            assert found <= rows_of(novel[index])


def test_no_campaign_shows_before_it_starts() -> None:
    assert not any(np.any(window.malicious) for window in _windows(run_request(), 1))


def test_every_method_sees_the_same_stream() -> None:
    first = _windows(run_request(Method.FEDPATROL, Attack.OPPORTUNISTIC), 6)
    second = _windows(run_request(Method.SCORE_RANKING, Attack.OPPORTUNISTIC), 6)
    for one, other in zip(first, second, strict=True):
        np.testing.assert_array_equal(one.flows, other.flows)
        np.testing.assert_array_equal(one.campaigns, other.campaigns)
    assert _stream(run_request()).campaigns == _stream(run_request(Method.LOGO)).campaigns


def test_camouflage_changes_only_which_malicious_flows_arrive() -> None:
    setup = small_setup()
    credit = np.arange(setup.codebook.cell_count, dtype=np.float64)
    plain = _windows(run_request(attack=Attack.OPPORTUNISTIC), 6, credit)
    hidden = _windows(run_request(attack=Attack.CAMOUFLAGE), 6, credit)
    for one, other in zip(plain, hidden, strict=True):
        np.testing.assert_array_equal(one.malicious, other.malicious)
        np.testing.assert_array_equal(one.flows[~one.malicious], other.flows[~other.malicious])
    exposed, covered = (
        np.concatenate([credit[window.cells[window.malicious]] for window in windows])
        for windows in (plain, hidden)
    )
    assert np.mean(covered) < np.mean(exposed)


def test_a_burst_adds_known_attacks_that_belong_to_no_campaign() -> None:
    request = run_request(options=run_options(arrivals=ArrivalPattern.BURSTS))
    known = rows_of(*(pool.flows for pool in small_setup().known.stream.values()))
    for window in _windows(request, 5):
        flood = window.malicious & (window.campaigns < 0)
        assert np.count_nonzero(flood) == 90
        assert rows_of(window.flows[flood]) <= known


def test_random_streams_are_repeatable_and_independent() -> None:
    first, again = open_randomness(Seed(4)), open_randomness(Seed(4))
    draws = [first.schedule.random(), first.arrivals.random(), first.evasion.random()]
    draws += [first.dropout.random(), first.noise.random(), first.reports.random()]
    draws += [first.selection.random(), first.training.random()]
    assert len(set(draws)) == 8
    assert again.schedule.random() == draws[0]
    assert again.training.random() == draws[-1]


def test_budgets_spread_evenly_and_stay_within_the_limits() -> None:
    even = site_budgets(run_request(), SiteCount(4))
    np.testing.assert_allclose(even, 0.05)
    spread = site_budgets(run_request(options=run_options(budget_spread=0.3)), SiteCount(3))
    np.testing.assert_allclose(spread, [0.035, 0.05, 0.065])
    largest = site_budgets(
        run_request(options=run_options(budget=0.45, budget_spread=1)), SiteCount(3)
    )
    np.testing.assert_allclose(largest, [0.005, 0.45, 0.5])


@pytest.mark.parametrize(("dropout", "present"), [(0, 8), (0.3, 6), (1, 0)])
def test_dropout_leaves_out_an_exact_number_of_sites(dropout: float, present: int) -> None:
    generator = np.random.default_rng(0)
    masks = [present_sites(SiteCount(8), Share(dropout), generator) for _ in range(20)]
    assert {np.count_nonzero(mask) for mask in masks} == {present}
    assert len({mask.tobytes() for mask in masks}) == 1 or dropout == 0.3


def test_dishonest_sites_are_counted_exactly() -> None:
    request = run_request(options=run_options(dishonest_sites=3))
    assert np.count_nonzero(_stream(request).dishonest) == 3


def test_dishonest_sites_claim_the_cells_reached_by_the_campaigns_of_the_round() -> None:
    request = run_request(options=run_options(dishonest_sites=1))
    stream, windows = _stream(request), _windows(request, 6)
    present = np.ones(len(windows), dtype=np.bool_)
    claims = claims_in_attacked_cells(stream, present, windows)
    reached = np.unique(np.concatenate([each.cells[each.campaigns >= 0] for each in windows]))
    assert len(reached)
    np.testing.assert_array_equal(np.flatnonzero(claims[stream.dishonest]), reached)
    assert not np.any(claims[~stream.dishonest])
    assert len(claims_in_attacked_cells(stream, present & ~stream.dishonest, windows)) == 3
