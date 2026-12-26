from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from fedpatrol.config import study_config
from fedpatrol.datasets.flows import PreparedDataset
from fedpatrol.federation.setup import (
    FederationSetup,
    RunRequest,
    RunStream,
    StreamMoment,
    Window,
    claims_in_attacked_cells,
    data_digest,
    draw_windows,
    load_sites,
    open_randomness,
    open_stream,
    present_sites,
    set_up_federation,
    site_budgets,
)
from fedpatrol.paths import cached_arrays_path
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    CachedStage,
    CellRates,
    Concentration,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FamilyName,
    FamilySplit,
    FileDigest,
    InvalidValueError,
    LearnerRule,
    Method,
    RoundIndex,
    Seed,
    Share,
    SiteCount,
)
from tests.support import (
    LAYOUT,
    rows_of,
    run_options,
    run_request,
    small_dataset,
    small_setup,
)


def _with_changed_flow(prepared: PreparedDataset) -> PreparedDataset:
    first, *others = prepared.sites
    stream = first.stream.copy()
    stream[3, 0] += 1
    return replace(prepared, sites=(replace(first, stream=stream), *others))


def _set_up(
    prepared: PreparedDataset, families: FamilySplit = FamilySplit.VALIDATION
) -> FederationSetup:
    return set_up_federation(prepared, LAYOUT, Seed(1), families)


def _starting_points() -> int:
    folder = cached_arrays_path(CachedStage.STARTING_POINTS, FileDigest("any")).parent
    return len(list(folder.glob("*.npz")))


def test_no_flow_is_used_for_two_purposes() -> None:
    setup = small_setup()
    groups = [
        rows_of(*(site.bootstrap for site in setup.sites)),
        rows_of(*(site.threshold for site in setup.sites)),
        rows_of(*(site.stream for site in setup.sites)),
        rows_of(*(site.test for site in setup.sites)),
        rows_of(*(pool.flows for pool in setup.known.stream.values())),
        rows_of(*setup.known.evaluation.values()),
        rows_of(*(pool.flows for pool in setup.novel.stream.values())),
        rows_of(*setup.novel.evaluation.values()),
    ]
    everything: set[bytes] = set()
    for group in groups:
        assert not everything & group
        everything |= group
    assert all(groups)


def test_attack_rows_are_divided_by_the_configured_shares() -> None:
    setup = small_setup()
    for family, pool in setup.known.stream.items():
        assert (len(pool.flows), len(setup.known.evaluation[family])) == (24, 36)
    for family, pool in setup.novel.stream.items():
        assert (len(pool.flows), len(setup.novel.evaluation[family])) == (30, 30)


@pytest.mark.parametrize("families", list(FamilySplit))
def test_novel_families_follow_the_split_and_are_never_in_the_starting_labels(
    families: FamilySplit,
) -> None:
    prepared = small_dataset()
    setup = small_setup(families)
    is_final = families is FamilySplit.CONFIRMATION
    expected = prepared.test_families if is_final else prepared.validation_families
    assert tuple(setup.novel.stream) == expected
    allowed = rows_of(
        *(site.bootstrap for site in setup.sites),
        *(pool.flows for pool in setup.known.stream.values()),
    )
    for labelled in (*setup.first_labels, *setup.buffer_starts):
        assert rows_of(labelled.flows) <= allowed
        benign = rows_of(*(site.bootstrap for site in setup.sites))
        assert rows_of(labelled.flows[~labelled.labels]) <= benign
        assert not rows_of(labelled.flows[labelled.labels]) & benign


def test_the_first_model_never_depends_on_evaluation_calibration_or_novel_rows() -> None:
    prepared = small_dataset()
    novel = (*prepared.validation_families, *prepared.test_families)
    changed = replace(
        prepared,
        sites=tuple(
            replace(site, threshold=site.threshold + 1, stream=site.stream + 2, test=site.test + 3)
            for site in prepared.sites
        ),
        attacks={
            family: flows + 4 if family in novel else flows
            for family, flows in prepared.attacks.items()
        },
    )
    first, second = _set_up(prepared), _set_up(changed)
    np.testing.assert_array_equal(first.first_weights, second.first_weights)
    np.testing.assert_array_equal(first.codebook.centroids, second.codebook.centroids)
    assert _starting_points() == 2


def test_the_buffer_starts_with_a_few_benign_and_known_flows() -> None:
    start = study_config().federation.buffer_start
    for site, labelled in zip(small_setup().sites, small_setup().buffer_starts, strict=True):
        assert np.count_nonzero(~labelled.labels) == min(start.benign_flows, len(site.bootstrap))
        assert np.count_nonzero(labelled.labels) == start.known_flows


def test_the_starting_point_is_reused_for_the_same_data_and_rebuilt_for_one_changed_flow() -> None:
    prepared = small_dataset()
    first = _set_up(prepared)
    again = _set_up(prepared)
    np.testing.assert_array_equal(first.first_weights, again.first_weights)
    assert _starting_points() == 1
    changed = _with_changed_flow(prepared)
    assert data_digest(changed) != data_digest(prepared)
    _set_up(changed)
    assert _starting_points() == 2


def test_the_digest_covers_attacks_family_roles_and_nothing_random() -> None:
    prepared = small_dataset()
    digest = data_digest(prepared)
    assert digest == data_digest(small_dataset())
    family = prepared.test_families[0]
    attacks = {**prepared.attacks, family: prepared.attacks[family][:-1]}
    assert data_digest(replace(prepared, attacks=attacks)) != digest
    assert data_digest(replace(prepared, test_families=prepared.test_families[1:])) != digest


def test_layouts_and_datasets_that_do_not_fit_are_refused() -> None:
    strange = LAYOUT.model_copy(
        update={
            "dataset": Dataset.NBAIOT,
            "concentration": Concentration(1),
            "site_count": SiteCount(8),
        }
    )
    with pytest.raises(ConfigurationError, match="no sites laid out"):
        load_sites(strange, Seed(1))
    with pytest.raises(InvalidValueError, match="was given for"):
        set_up_federation(small_dataset(), strange, Seed(1), FamilySplit.VALIDATION)
    without = replace(small_dataset(), validation_families=())
    with pytest.raises(DataIntegrityError, match="lacks known"):
        _set_up(without)
    assert FamilyName("ddos") in small_dataset().attacks


@pytest.mark.parametrize("learner", list(LearnerRule))
def test_proximal_training_cannot_be_combined_with_late_verdicts(learner: LearnerRule) -> None:
    assert run_options(learner=learner).learner is learner
    if learner in {LearnerRule.PROXIMAL, LearnerRule.PROXIMAL_REPLAY}:
        with pytest.raises(ValidationError, match="current window"):
            run_options(learner=learner, verdict_delay=1)
    else:
        assert run_options(learner=learner, verdict_delay=1).verdict_delay == 1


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
