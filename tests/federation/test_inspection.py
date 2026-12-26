import json
from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.attacks import Campaign
from fedpatrol.baselines import Selection
from fedpatrol.config import study_config
from fedpatrol.core.patrol import (
    PatrolPlan,
    PatrolProblem,
    plan_alone,
)
from fedpatrol.federation import inspection
from fedpatrol.federation.inspection import (
    InspectionRound,
    InspectionTally,
    RunSize,
    RunTraffic,
    SiteInput,
    SiteInspection,
    SiteReading,
    VerdictDesk,
    WindowResult,
    average_traffic,
    has_shared_hot_cells,
    inspect_windows,
    read_windows,
    reported_labels,
    site_quota,
    traffic_per_round,
)
from fedpatrol.federation.rounds import FederatedRun
from fedpatrol.federation.setup import Window
from fedpatrol.learning import (
    VerdictBuffer,
    conformal_threshold,
)
from fedpatrol.types import (
    Attack,
    BudgetShare,
    CellCount,
    CoordinationRule,
    FamilyName,
    FlowCount,
    HotCellSharing,
    ItemCount,
    Kibibytes,
    LogEvent,
    Method,
    Objective,
    PursuitRule,
    Quota,
    RoundIndex,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
    VerdictDelay,
)
from tests.support import (
    SITES,
    logged,
    run_options,
    run_request,
    score_flows,
    small_setup,
)

SIZE = RunSize(
    cells=CellCount(64), parameters=ItemCount(1000), sites=SiteCount(8), site_rounds=ItemCount(160)
)


REPORTS = 2 * 64 * 2 + 8


MODEL = 2 * 4 * 1000 + 4


@pytest.mark.parametrize(
    ("method", "coordination", "model"),
    [
        (Method.FEDPATROL, REPORTS, MODEL),
        (Method.PLANNED_PATROL, REPORTS + 4 * (21 * 64 + 20 * 64) + 4, MODEL),
        (Method.LOCAL_PATROL, REPORTS, MODEL),
        (Method.CELL_COVERAGE, REPORTS + 4 * 64, MODEL),
        (Method.LOGO, 0, MODEL),
        (Method.LOCAL_ONLY, 0, 0),
        (Method.STATIC_MODEL, 0, 0),
    ],
)
def test_each_method_sends_only_what_it_needs(
    method: Method, coordination: int, model: int
) -> None:
    traffic = traffic_per_round(run_request(method), SIZE)
    assert (traffic.coordination, traffic.model) == (coordination, model)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"coordination": CoordinationRule.UNCOORDINATED}, REPORTS),
        ({"coordination": CoordinationRule.LINEAR}, REPORTS + 4 * (65 + 64)),
        ({"patrol_share": 0}, REPORTS),
        ({"sharing": HotCellSharing.WITHHELD}, 0),
        ({"coordination": CoordinationRule.LOG_ESCAPE}, REPORTS + 4 * 41 * 64 + 4),
    ],
)
def test_removed_parts_send_nothing(changes: dict[str, object], expected: int) -> None:
    request = run_request(options=run_options(**changes))
    assert traffic_per_round(request, SIZE).coordination == expected


def test_only_patrol_methods_share_hot_cells_and_only_when_allowed() -> None:
    sharing = {method for method in Method if has_shared_hot_cells(run_request(method))}
    assert sharing == {
        Method.FEDPATROL,
        Method.PLANNED_PATROL,
        Method.LOCAL_PATROL,
        Method.RANDOM_PATROL,
        Method.CELL_COVERAGE,
    }
    withheld = run_options(sharing=HotCellSharing.WITHHELD)
    assert not has_shared_hot_cells(run_request(options=withheld))


def test_the_average_adds_one_last_model_download_per_site() -> None:
    traffic = average_traffic(run_request(Method.LOCAL_PATROL), SIZE)
    assert traffic.coordination_kibibytes == pytest.approx(REPORTS / 1024)
    assert traffic.model_kibibytes == pytest.approx((MODEL + 4000 * 8 / 160) / 1024)
    local = average_traffic(run_request(Method.LOCAL_ONLY), SIZE)
    assert (local.coordination_kibibytes, local.model_kibibytes) == (0, 0)


def _inputs(attack: Attack = Attack.OPPORTUNISTIC) -> list[SiteInput]:
    run = FederatedRun(run_request(attack=attack), small_setup())
    return run.open_round(RoundIndex(6))


def _round(
    readings: tuple[SiteReading, ...], quota: int, method: Method, **changes: object
) -> InspectionRound:
    options = run_options(**{"patrol_share": 0.5, **changes})
    run = FederatedRun(run_request(method, options=options), small_setup())
    asked = run.ask_for_inspections(readings)
    hot = np.isin(np.arange(len(asked.views[0].hot)) % 5, 0)
    return replace(
        asked,
        views=tuple(replace(view, hot=hot) for view in asked.views),
        quotas=(Quota(quota),) * SITES,
    )


@pytest.mark.parametrize(
    ("budget", "flows", "quota"),
    [(0.05, 300, 15), (0.05, 303, 15), (0.05, 319, 15), (0.29, 100, 29), (0, 300, 0), (1, 7, 7)],
)
def test_the_quota_is_the_largest_whole_number_within_the_budget(
    budget: float, flows: int, quota: int
) -> None:
    assert site_quota(BudgetShare(budget), FlowCount(flows)) == quota


def test_thresholds_use_only_the_calibration_flows_of_the_site() -> None:
    inputs = _inputs()
    rate = study_config().detection.false_positive_rate
    changed = [
        replace(site, window=replace(site.window, flows=site.window.flows + 5)) for site in inputs
    ]
    for site, first, second in zip(
        inputs, read_windows(inputs), read_windows(changed), strict=True
    ):
        scores = score_flows(site.held, site.calibration).logits
        assert first.threshold == pytest.approx(conformal_threshold(scores, rate), abs=1e-5)
        assert first.threshold == second.threshold
    for site, flows in zip(inputs, small_setup().sites, strict=True):
        np.testing.assert_array_equal(site.calibration, flows.threshold)


def test_evading_flows_blend_with_streamed_and_never_with_calibration_flows() -> None:
    inputs = _inputs(Attack.BOUNDARY)
    for site, flows in zip(inputs, small_setup().sites, strict=True):
        np.testing.assert_array_equal(site.observed, flows.stream)
    first = read_windows(inputs)
    moved = [replace(site, observed=site.observed + 1) for site in inputs]
    changed = read_windows(moved)
    assert any(
        not np.array_equal(one.window.flows, other.window.flows)
        for one, other in zip(first, changed, strict=True)
    )


def test_only_an_informed_evader_avoids_the_model_of_the_site() -> None:
    for attack in Attack:
        for site in _inputs(attack):
            assert site.local is not None
            is_informed = attack is Attack.INFORMED_BOUNDARY
            avoided = site.local + 1 if is_informed else site.held
            moved = replace(site, local=site.local + 1)
            np.testing.assert_array_equal(moved.fooled, (site.held, avoided))


def test_an_informed_evader_changes_only_the_flows_of_its_own_site() -> None:
    def inputs(informed: int | None) -> list[SiteInput]:
        return [
            replace(
                site,
                local=-site.held * np.float32(0.5),
                evasion=np.random.default_rng(0),
                attack=Attack.INFORMED_BOUNDARY if index == informed else Attack.BOUNDARY,
            )
            for index, site in enumerate(_inputs(Attack.BOUNDARY))
        ]

    plain = read_windows(inputs(None))
    attacked = [index for index, one in enumerate(plain) if one.window.malicious.any()]
    changed = [
        index
        for index, (one, other) in enumerate(
            zip(plain, read_windows(inputs(attacked[0])), strict=True)
        )
        if not np.allclose(one.window.flows, other.window.flows, atol=0.05)
    ]
    assert changed == attacked[:1]


def test_only_novel_flows_evade_and_their_cells_follow() -> None:
    inputs = _inputs(Attack.BOUNDARY)
    margin = study_config().attacks.boundary.margin
    moved = 0
    for site, reading in zip(inputs, read_windows(inputs), strict=True):
        novel = site.window.malicious
        np.testing.assert_array_equal(reading.window.flows[~novel], site.window.flows[~novel])
        np.testing.assert_array_equal(
            reading.window.cells[novel], site.codebook.assign(reading.window.flows[novel])
        )
        before = score_flows(site.held, site.window.flows[novel]).logits
        needed = before >= reading.threshold - margin
        moved += np.count_nonzero(needed)
        assert np.all(
            np.any(np.not_equal(reading.window.flows[novel], site.window.flows[novel]), axis=1)[
                needed
            ]
        )
        assert np.all(reading.scores.logits[novel] <= np.maximum(before, reading.threshold) + 1e-4)
    assert moved


@pytest.mark.parametrize("method", [Method.FEDPATROL, Method.PLANNED_PATROL, Method.LOCAL_PATROL])
@pytest.mark.parametrize("quota", [0, 1, 15, None])
def test_every_site_inspects_exactly_its_quota(method: Method, quota: int | None) -> None:
    readings = read_windows(_inputs())
    everything = [Quota(len(reading.window.malicious)) for reading in readings]
    current = _round(readings, quota or 0, method)
    if quota is None:
        current = replace(current, quotas=tuple(everything))
    for asked, chosen in zip(current.quotas, inspect_windows(current), strict=True):
        assert np.count_nonzero(chosen.mask) == asked


@pytest.mark.parametrize("patrol_share", [0, 0.5, 1])
def test_the_patrol_share_divides_the_quota(patrol_share: float) -> None:
    readings = read_windows(_inputs())
    current = _round(readings, 16, Method.FEDPATROL, patrol_share=patrol_share)
    certain = 16 - round(16 * patrol_share)
    for chosen in inspect_windows(current):
        assert np.count_nonzero(chosen.mask) == 16
        assert np.count_nonzero(np.isin(chosen.inclusion, 1)) >= certain
        assert np.sum(chosen.inclusion) == pytest.approx(16)
        if not patrol_share:
            np.testing.assert_array_equal(chosen.mask, np.isin(chosen.inclusion, 1))


def test_fedpatrol_with_the_rates_of_local_patrol_inspects_the_same_flows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def plan_each_alone(problem: PatrolProblem, _rule: CoordinationRule) -> PatrolPlan:
        rates = np.stack(
            [
                plan_alone(
                    problem.profiles[[site]].ravel(), BudgetShare(problem.budgets[[site]].item())
                )
                for site in range(len(problem.budgets))
            ]
        )
        return PatrolPlan(rates, np.zeros(np.size(rates, axis=1)), Objective(0))

    readings = read_windows(_inputs())
    local = inspect_windows(_round(readings, 15, Method.LOCAL_PATROL))
    planned = inspect_windows(
        _round(readings, 15, Method.FEDPATROL, pursuit=PursuitRule.SHARED_MODEL)
    )
    monkeypatch.setattr(inspection, "plan_patrol", plan_each_alone)
    same = inspect_windows(_round(readings, 15, Method.FEDPATROL, pursuit=PursuitRule.SHARED_MODEL))
    for one, other in zip(local, same, strict=True):
        np.testing.assert_array_equal(one.mask, other.mask)
        np.testing.assert_array_equal(one.inclusion, other.inclusion)
        np.testing.assert_array_equal(one.cell_rates, other.cell_rates)
    assert any(
        not np.array_equal(one.inclusion, other.inclusion)
        for one, other in zip(local, planned, strict=True)
    )


def test_planned_patrol_is_fedpatrol_with_only_the_coordinated_plan_added() -> None:
    readings = read_windows(_inputs())
    planned = inspect_windows(_round(readings, 15, Method.PLANNED_PATROL))
    added = inspect_windows(
        _round(readings, 15, Method.FEDPATROL, coordination=CoordinationRule.LOG_ESCAPE)
    )
    standard = inspect_windows(_round(readings, 15, Method.FEDPATROL))
    for one, other in zip(planned, added, strict=True):
        np.testing.assert_array_equal(one.mask, other.mask)
        np.testing.assert_array_equal(one.inclusion, other.inclusion)
    assert any(
        not np.array_equal(one.inclusion, other.inclusion)
        for one, other in zip(planned, standard, strict=True)
    )


def test_fedpatrol_patrols_every_cell_of_a_site_at_the_same_rate() -> None:
    readings = read_windows(_inputs())
    for chosen in inspect_windows(_round(readings, 15, Method.FEDPATROL)):
        assert np.ptp(chosen.cell_rates) == 0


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
    quality = tally.quality(TRAFFIC, FlowCount(0))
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
    quality = tally.quality(TRAFFIC, FlowCount(0))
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
    assert tally.quality(TRAFFIC, FlowCount(0)).discovery_delay == pytest.approx(
        (expected + 16) / 2
    )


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
    quality = tally.quality(TRAFFIC, FlowCount(0))
    assert quality.quiet_audit_error == pytest.approx(0.0)
    assert quality.fpr_audit_error == pytest.approx(0.0)


def test_unequal_windows_have_zero_audit_error_under_full_inspection() -> None:
    tally = _tally()
    for n in (1, 9):
        alerts = np.full(n, n == 1)
        window = Window(
            np.zeros((n, 2), dtype=np.float32),
            np.zeros(n, dtype=np.int64),
            np.zeros(n, dtype=bool),
            np.full(n, -1),
        )
        selection = Selection(np.ones(n, dtype=bool), np.ones(n), np.zeros(1))
        tally.add_estimate(
            SiteInspection(SiteIndex(0), window, selection, window.malicious, alerts), alerts
        )
        tally.add_budget(selection.mask, Quota(n))
    assert tally.quality(TRAFFIC, FlowCount(0)).fpr_audit_error == 0


def test_inverse_probability_error_can_exceed_one_without_clipping() -> None:
    tally = _tally()
    window = Window(
        np.zeros((2, 2), dtype=np.float32),
        np.zeros(2, dtype=np.int64),
        _flags("x."),
        np.array([0, -1]),
    )
    selection = Selection(_flags("x."), np.array([0.1, 0.9]), np.zeros(1))
    tally.add_estimate(
        SiteInspection(SiteIndex(0), window, selection, window.malicious, _flags("..")),
        _flags(".."),
    )
    tally.add_budget(selection.mask, Quota(1))
    assert tally.quality(TRAFFIC, FlowCount(0)).quiet_audit_error == pytest.approx(4.5)


@pytest.mark.parametrize("quota", [1, 2, 3])
def test_small_positive_quotas_keep_the_requested_expected_patrol_share(quota: int) -> None:
    current = _round(read_windows(_inputs()), quota, Method.FEDPATROL, patrol_share=0.15)
    for chosen in inspect_windows(current):
        assert chosen.mask.sum() == quota
        assert chosen.inclusion.sum() == pytest.approx(quota)
        assert chosen.inclusion.min() == pytest.approx(0.15 * quota / (len(chosen.mask) - quota))
        assert chosen.inclusion.max() == pytest.approx(0.85)
        np.testing.assert_allclose(chosen.cell_rates, chosen.inclusion.min())


def test_local_memory_uses_only_verdicts_available_before_the_draw() -> None:
    readings = read_windows(_inputs())
    changed = tuple(
        replace(site, window=replace(site.window, malicious=~site.window.malicious))
        for site in readings
    )
    original = _round(readings, 15, Method.FEDPATROL)
    flipped = _round(changed, 15, Method.FEDPATROL)
    for before, after in zip(original.views, flipped.views, strict=True):
        assert before.affinity is not None
        np.testing.assert_array_equal(before.affinity, after.affinity)
    fractional = _round(readings, 3, Method.FEDPATROL, budget=0.01, patrol_share=0.15)
    assert all(view.affinity is None for view in fractional.views)
    shared = _round(readings, 15, Method.FEDPATROL, pursuit=PursuitRule.SHARED_MODEL)
    assert all(view.affinity is None for view in shared.views)


def test_projection_prevents_a_negative_alert_count_cancelling_a_later_false_alarm() -> None:
    tally = _tally()
    alerts = _flags("x.")
    for labels in (_flags("x."), _flags("..")):
        window = Window(
            np.zeros((2, 2), dtype=np.float32),
            np.zeros(2, dtype=np.int64),
            labels,
            np.array([-1, -1]),
        )
        selection = Selection(alerts, np.array([0.5, 0.5]), np.zeros(1))
        tally.add_estimate(SiteInspection(SiteIndex(0), window, selection, labels, alerts), alerts)
        tally.add_budget(alerts, Quota(1))
    quality = tally.quality(TRAFFIC, FlowCount(0))
    assert quality.fpr_audit_error == pytest.approx(1 / 3)
    assert quality.projected_fpr_audit_error == pytest.approx(0)


def test_horizon_counts_only_unalerted_positive_reports_still_awaiting_delivery() -> None:
    desk = _desk(verdict_delay=2)
    alerted = replace(_inspection(1, 3), alerted=_flags("x..."))
    desk.submit(RoundIndex(4), (_inspection(0, 3), alerted))
    tally = _tally(2)
    tally.add_budget(_flags("x..."), Quota(1))
    tally.add_window(_result([0, 0, 1, 1], "..x.", "x.x."), RoundIndex(4))
    quality = tally.quality(TRAFFIC, desk.pending_quiet_confirmations())
    assert quality.missed_malware == pytest.approx(0.5)
    assert quality.horizon_missed_malware == pytest.approx(0.75)
    buffers = _buffers()
    generator = np.random.default_rng(0)
    desk.settle(RoundIndex(6), np.array([False, True]), buffers, generator)
    assert desk.pending_quiet_confirmations() == 1
    desk.settle(RoundIndex(7), ALL_PRESENT, buffers, generator)
    assert desk.pending_quiet_confirmations() == 0


def test_site_audit_totals_retain_unsupported_flows_and_quiet_errors() -> None:
    tally = _tally()
    first = _inspection(0, 3)
    for labels in (_flags("xx.."), _flags("....")):
        chosen = replace(first, reported=labels)
        tally.add_estimate(chosen, chosen.alerted)
        tally.add_budget(chosen.selection.mask, Quota(2))
    quality = tally.quality(TRAFFIC, FlowCount(0))
    active, absent = quality.audits
    assert (active.site, active.site_rounds, active.eligible, active.unsupported) == (0, 2, 8, 2)
    assert (active.ht_numerator, active.ht_denominator) == (0, 1.5)
    assert (active.projected_numerator, active.projected_denominator) == (0, 1.5)
    assert (active.false_alerts, active.true_benign) == (0, 1)
    assert (active.quiet_estimated, active.quiet_actual) == (0.5, 1)
    assert active.quiet_absolute_error == 0.5
    assert quality.quiet_audit_error == pytest.approx(0.25)
    assert (absent.site, absent.site_rounds, absent.eligible, absent.unsupported) == (1, 0, 0, 0)


@pytest.mark.parametrize(
    ("prediction", "reported", "mass"),
    [("xx..", "xx..", 0), ("xx..", ".x..", 0.5), ("....", "xx..", 0), ("....", ".x..", 0.5)],
)
def test_score_assistance_corrects_only_with_selected_verdicts(
    prediction: str, reported: str, mass: float
) -> None:
    tally = _tally()
    chosen = replace(_inspection(0, 3), alerted=_flags("xx.."), reported=_flags(reported))
    tally.add_estimate(chosen, _flags(prediction))
    tally.add_budget(chosen.selection.mask, Quota(2))
    quality = tally.quality(TRAFFIC, FlowCount(0))
    active = quality.audits[0]
    assert active.assisted_numerator == mass
    assert active.assisted_denominator == mass + 0.5
    assert quality.assisted_fpr_audit_error == mass / (mass + 0.5)
