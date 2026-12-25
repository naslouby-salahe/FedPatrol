from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.core.game import PatrolPlan, PatrolProblem, plan_alone
from fedpatrol.federation import inspection
from fedpatrol.federation.inspection import (
    InspectionRound,
    SiteInput,
    SiteReading,
    inspect_windows,
    read_windows,
    site_quota,
)
from fedpatrol.federation.rounds import FederatedRun
from fedpatrol.learning.thresholds import conformal_threshold
from fedpatrol.types import (
    Attack,
    BudgetShare,
    CoordinationRule,
    FlowCount,
    Method,
    Objective,
    PursuitRule,
    Quota,
    RoundIndex,
)
from tests.support.federation import SITES, run_options, run_request, small_setup
from tests.support.models import score_flows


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
