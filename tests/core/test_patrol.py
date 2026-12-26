import math
from array import array
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.core.patrol import (
    PatrolProblem,
    PursuitView,
    best_response,
    cluster_points,
    coverage_credit,
    detection_strength,
    draw_exact,
    estimate_missed,
    exact_quota,
    passes_benign_reference,
    plan_alone,
    plan_patrol,
    robust_standing,
    select_pursuit,
    verdict_affinity,
)
from fedpatrol.learning import FlowScores, Verdicts
from fedpatrol.types import (
    BudgetShare,
    CellRates,
    CoordinationRule,
    DetectionStrength,
    DetectionThreshold,
    InclusionVector,
    InvalidValueError,
    PlanningError,
    PursuitRule,
    Quota,
    ScoreVector,
    SelectionMask,
    Share,
    SiteCellMatrix,
    SiteCount,
    SiteVector,
)
from tests.support import (
    REPOSITORY_STUDY,
    write_study_config,
)

ITERATED = [rule for rule in CoordinationRule if rule is not CoordinationRule.LINEAR]


HORIZON = 10


def federation(sites: int, cells: int, seed: int = 0, overclaimers: int = 0) -> PatrolProblem:
    generator = np.random.default_rng(seed)
    profiles = generator.dirichlet(np.full(cells, 0.05 * 20.0 ** (seed % 3)), size=sites)
    return PatrolProblem(
        profiles=(profiles + 0.002) / (1 + 0.002 * cells),
        budgets=generator.uniform(0.02, 0.09, sites),
        strength=detection_strength(SiteCount(sites)),
        overclaiming=np.repeat(np.arange(sites) < overclaimers, cells).reshape(sites, cells),
    )


def change_patrol_settings(changes: Mapping[str, float]) -> None:
    lines = REPOSITORY_STUDY.splitlines()
    names = [line.strip().split(":")[0] for line in lines]
    for name, number in changes.items():
        position = names.index(name, names.index("patrol"))
        lines[position] = f"  {name}: {number}"
    write_study_config("\n".join(lines))


def log_escape(credit: CellRates, aversion: float = 4) -> float:
    return -math.log(np.mean(np.exp(-aversion * credit))) / aversion


def attacker_mix(credit: CellRates) -> CellRates:
    weights = np.exp(-4 * credit)
    return weights / weights.sum(keepdims=True)


def spent(problem: PatrolProblem, rates: SiteCellMatrix) -> SiteVector:
    return (problem.profiles[:, None, :] @ rates[:, :, None]).ravel()


def bisected_response(prices: SiteCellMatrix, problem: PatrolProblem) -> SiteCellMatrix:
    sigma, floors = float(problem.strength), 0.3 * problem.budgets[:, None]

    def rates_at(multiplier: SiteVector) -> SiteCellMatrix:
        slope = np.exp(np.log(problem.profiles / prices) + multiplier[:, None])
        remaining = np.maximum(HORIZON - slope, 1e-200)
        escape = np.where(slope < HORIZON, slope * (1 - sigma) / (sigma * remaining), np.inf)
        return np.clip(-np.log(np.clip(escape, 1e-300, 1e300)) / HORIZON, floors, 1)

    low = np.full(len(problem.budgets), -80.0)
    high = np.full(len(problem.budgets), 80.0)
    for _ in range(50):
        middle = (low + high) / 2
        is_over = spent(problem, rates_at(middle)) > problem.budgets
        low, high = np.where(is_over, middle, low), np.where(is_over, high, middle)
    return rates_at(high)


def optimum(
    problem: PatrolProblem, prices: CellRates | None, sites: int, cells: int
) -> SiteCellMatrix:
    from scipy.optimize import minimize

    sigma = float(problem.strength)

    def objective(flat: SiteVector) -> float:
        credit = coverage_credit(flat.reshape(sites, cells), problem.strength).sum(axis=0)
        return -log_escape(credit) if prices is None else -float(prices @ credit)

    def gradient(flat: SiteVector) -> SiteVector:
        rates = flat.reshape(sites, cells)
        credit = coverage_credit(rates, problem.strength).sum(axis=0)
        fading = sigma * np.exp(-HORIZON * rates)
        slopes = HORIZON * fading / (1 - sigma + fading)
        return -((attacker_mix(credit) if prices is None else prices) * slopes).ravel()

    rows = np.zeros((sites, sites * cells))
    for site in range(sites):
        rows[site, site * cells : (site + 1) * cells] = problem.profiles[site]
    solution = minimize(
        objective,
        np.repeat(problem.budgets, cells),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.3 * float(budget), 1) for budget in np.repeat(problem.budgets, cells)],
        constraints={
            "type": "ineq",
            "fun": lambda flat: problem.budgets - rows @ flat,
            "jac": lambda _: -rows,
        },
        options={"maxiter": 500, "ftol": 1e-13},
    )
    assert solution.success, solution.message
    return solution.x.reshape(sites, cells)


def test_credit_is_zero_without_patrol_increasing_concave_and_bounded() -> None:
    rates = np.linspace(0, 1, 50)[None, :]
    credit = coverage_credit(rates, DetectionStrength(0.25)).ravel()
    assert credit[0] == 0
    assert np.all(np.diff(credit) > 0)
    assert np.all(np.diff(credit, n=2) < 0)
    assert credit[-1] < -math.log(0.75)
    direct = -np.log(0.75 + 0.25 * np.exp(-10 * rates.ravel()))
    np.testing.assert_allclose(credit, direct, atol=1e-15)


def test_strength_falls_with_the_number_of_sites() -> None:
    strengths = [detection_strength(SiteCount(sites)) for sites in (1, 4, 8, 40)]
    assert strengths == [0.5, 0.5, 0.25, 0.05]


@pytest.mark.parametrize("seed", range(5))
def test_best_response_spends_the_budget_and_matches_an_independent_optimizer(seed: int) -> None:
    problem = federation(1, 12, seed)
    prices = np.random.default_rng(seed).uniform(0.05, 1, 12)
    rates = best_response(prices[None, :], problem)
    reference = optimum(problem, prices, 1, 12)
    np.testing.assert_allclose(spent(problem, rates), problem.budgets, atol=1e-9)
    assert np.all(spent(problem, rates) <= problem.budgets + 1e-15)
    value = coverage_credit(rates, problem.strength) @ prices
    best = coverage_credit(reference, problem.strength) @ prices
    np.testing.assert_allclose(value, best, atol=1e-8)


@pytest.mark.parametrize("sites", [1, 3, 12])
def test_best_response_matches_a_plain_bisection(sites: int) -> None:
    for seed in range(30):
        problem = federation(sites, 64, seed)
        prices = np.random.default_rng(seed).dirichlet(np.ones(64), size=1)
        np.testing.assert_allclose(
            best_response(prices, problem), bisected_response(prices, problem), atol=1e-12
        )


@pytest.mark.parametrize("budget", [0.0, 1e-6, 0.5, 1.0, 1.5])
def test_best_response_handles_extreme_budgets_and_an_unpriced_empty_cell(budget: float) -> None:
    problem = PatrolProblem(
        profiles=np.array([[0.0, 0.7, 0.3]]),
        budgets=np.array([budget]),
        strength=DetectionStrength(0.25),
        overclaiming=np.zeros((1, 3), dtype=np.bool_),
    )
    rates = best_response(np.array([[0.5, 0.5, 0.0]]), problem)
    assert np.isfinite(rates).all()
    assert rates.min() >= min(0.3 * budget, 1)
    assert rates.max() <= 1
    assert np.all(spent(problem, rates) <= budget + 1e-15)


@pytest.mark.parametrize("rule", list(CoordinationRule))
@pytest.mark.parametrize(("sites", "cells"), [(1, 1), (1, 9), (2, 6), (8, 64)])
def test_plans_are_feasible_with_a_proper_attacker_mix(
    rule: CoordinationRule, sites: int, cells: int
) -> None:
    problem = federation(sites, cells)
    found = plan_patrol(problem, rule)
    assert found.rates.shape == (sites, cells)
    assert found.attacker_mix.shape == (cells,)
    assert found.attacker_mix.min() >= 0
    assert found.attacker_mix.sum() == pytest.approx(1, abs=1e-9)
    assert np.all(spent(problem, found.rates) <= problem.budgets + 1e-9)
    assert np.all(found.rates >= 0.3 * problem.budgets[:, None] - 1e-12)
    assert found.rates.max() <= 1


@pytest.mark.parametrize("rule", ITERATED)
@pytest.mark.parametrize("seed", range(4))
def test_objective_never_falls_below_uniform_patrol(rule: CoordinationRule, seed: int) -> None:
    problem = federation(6, 20, seed)
    planned = plan_patrol(problem, rule).objective
    uniform = np.repeat(problem.budgets[:, None], 20, axis=1)
    credit = coverage_credit(uniform, problem.strength).sum(axis=0)
    caught = 1 - np.exp(-credit)
    expected = log_escape(credit)
    if rule is CoordinationRule.ENTROPIC:
        expected = 1 - math.log(np.mean(np.exp(6 * np.exp(-credit)))) / 6
    elif rule is CoordinationRule.MIXTURE:
        expected = math.fsum([np.mean(caught), np.min(caught)]) / 2
    assert planned >= expected
    change_patrol_settings({"steps": 1})
    assert plan_patrol(problem, rule).objective >= expected
    assert rule is CoordinationRule.UNCOORDINATED or (
        plan_patrol(problem, rule).objective <= planned + 1e-12
    )


@pytest.mark.parametrize(("sites", "cells", "seed"), [(3, 6, 0), (4, 10, 1), (8, 16, 2)])
def test_log_escape_plan_is_within_a_thousandth_of_the_optimum(
    sites: int, cells: int, seed: int
) -> None:
    problem = federation(sites, cells, seed)
    reference = optimum(problem, None, sites, cells)
    best = log_escape(coverage_credit(reference, problem.strength).sum(axis=0))
    planned = plan_patrol(problem, CoordinationRule.LOG_ESCAPE).objective
    assert best - 1e-3 <= planned <= best + 1e-8


def test_reported_mix_and_objective_belong_to_the_returned_rates() -> None:
    problem = federation(8, 64)
    credit_of = coverage_credit
    for rule in (CoordinationRule.LOG_ESCAPE, CoordinationRule.UNCOORDINATED):
        found = plan_patrol(problem, rule)
        credit = credit_of(found.rates, problem.strength).sum(axis=0)
        np.testing.assert_allclose(found.attacker_mix, attacker_mix(credit), atol=1e-14)
        assert found.objective == pytest.approx(log_escape(credit), abs=1e-12)
    found = plan_patrol(problem, CoordinationRule.ENTROPIC)
    escapes = np.exp(-credit_of(found.rates, problem.strength).sum(axis=0))
    weights = np.exp(6 * escapes)
    np.testing.assert_allclose(found.attacker_mix, weights / weights.sum(keepdims=True), rtol=1e-12)


def test_coordination_beats_sites_planning_on_their_own() -> None:
    problem = federation(8, 64)
    together = plan_patrol(problem, CoordinationRule.LOG_ESCAPE).objective
    apart = plan_patrol(problem, CoordinationRule.UNCOORDINATED).objective
    assert together > apart + 0.01


def test_uncoordinated_plan_equals_separate_plans() -> None:
    problem = federation(5, 16)
    found = plan_patrol(problem, CoordinationRule.UNCOORDINATED)
    for site in range(5):
        chosen = slice(site, site + 1)
        single = PatrolProblem(
            problem.profiles[chosen],
            problem.budgets[chosen],
            problem.strength,
            problem.overclaiming[chosen],
        )
        rates = plan_patrol(single, CoordinationRule.LOG_ESCAPE).rates
        np.testing.assert_allclose(found.rates[chosen], rates, atol=1e-14)


def test_uniform_patrol_is_best_only_when_all_profiles_agree() -> None:
    change_patrol_settings({"log_escape_aversion": 10000, "steps": 60})
    varied = federation(6, 12, seed=1)
    budgets = np.full(6, 0.05)
    uniform = 6 * np.max(coverage_credit(np.full((1, 1), 0.05), varied.strength))
    same = PatrolProblem(
        np.repeat(varied.profiles[:1], 6, axis=0), budgets, varied.strength, varied.overclaiming
    )
    different = PatrolProblem(varied.profiles, budgets, varied.strength, varied.overclaiming)
    rule = CoordinationRule.LOG_ESCAPE
    assert plan_patrol(same, rule).objective == pytest.approx(uniform, abs=3e-4)
    assert plan_patrol(different, rule).objective > uniform + 0.02


def test_linear_plan_reaches_its_dual_bound() -> None:
    problem = federation(4, 8)
    found = plan_patrol(problem, CoordinationRule.LINEAR)
    assert found.rates.sum(axis=0).min() == pytest.approx(found.objective, abs=1e-9)
    gains = found.attacker_mix[None, :] / problem.profiles
    order = np.argsort(-gains, axis=1)
    prices = np.take_along_axis(np.repeat(found.attacker_mix[None, :], 4, axis=0), order, axis=1)
    sizes = np.take_along_axis(problem.profiles, order, axis=1)
    floors = 0.3 * problem.budgets[:, None]
    spare = problem.budgets[:, None] - floors * np.sum(sizes, axis=1, keepdims=True)
    before = np.cumsum(sizes, axis=1) - sizes
    extra = np.clip(spare / sizes - (1 - floors) * before / sizes, 0, 1 - floors)
    assert np.sum(prices * (floors + extra)) == pytest.approx(found.objective, abs=1e-9)


@pytest.mark.parametrize("overclaimers", [1, 3])
def test_overclaiming_sites_gain_at_most_the_credit_cap(overclaimers: int) -> None:
    problem = federation(8, 32, overclaimers=overclaimers)
    found = plan_patrol(problem, CoordinationRule.LOG_ESCAPE)
    cap = -math.log(1 - problem.strength)
    credit = coverage_credit(found.rates, problem.strength)
    believed: CellRates = credit[overclaimers:].sum(axis=0) + overclaimers * cap
    np.testing.assert_allclose(found.attacker_mix, attacker_mix(believed), atol=1e-14)
    overstated = found.objective - log_escape(credit.sum(axis=0))
    assert 0 < overstated <= overclaimers * cap
    floors = coverage_credit(0.3 * problem.budgets[overclaimers:, None], problem.strength)
    assert np.all(credit[overclaimers:].sum(axis=0) >= floors.sum() - 1e-12)


def test_a_claim_on_one_cell_draws_honest_patrols_away_from_it() -> None:
    honest = federation(6, 12)
    claims = np.zeros((6, 12), dtype=np.bool_)
    claims[0, 5] = True
    misled = plan_patrol(replace(honest, overclaiming=claims), CoordinationRule.LOG_ESCAPE)
    planned = plan_patrol(honest, CoordinationRule.LOG_ESCAPE)
    changes = np.sum(misled.rates[1:] - planned.rates[1:], axis=0)
    assert np.argmin(changes) == 5
    assert changes.min() < 0


def test_overclaims_do_not_matter_when_no_credit_is_shared() -> None:
    honest, dishonest = federation(6, 12), federation(6, 12, overclaimers=2)
    for rule in (CoordinationRule.LINEAR, CoordinationRule.UNCOORDINATED):
        first, second = plan_patrol(honest, rule), plan_patrol(dishonest, rule)
        np.testing.assert_array_equal(first.rates, second.rates)


def test_a_site_alone_favours_its_rare_cells() -> None:
    profile = np.array([0.7, 0.2, 0.1])
    rates = plan_alone(profile, BudgetShare(0.05))
    assert np.all(np.diff(rates) > 0)
    assert profile @ rates == pytest.approx(0.05, abs=1e-12)
    np.testing.assert_allclose(plan_alone(np.array([1.0]), BudgetShare(0.05)), [0.05])


def test_a_linear_plan_without_a_solution_is_reported() -> None:
    problem = federation(2, 3)
    impossible = PatrolProblem(
        10 * problem.profiles, problem.budgets, problem.strength, problem.overclaiming
    )
    with pytest.raises(PlanningError):
        plan_patrol(impossible, CoordinationRule.LINEAR)


def test_the_uniform_plan_gives_every_cell_the_budget_of_its_site() -> None:
    problem = federation(5, 40)
    rates = plan_patrol(problem, CoordinationRule.UNIFORM).rates
    np.testing.assert_array_equal(rates, np.repeat(problem.budgets[:, None], 40, axis=1))


def bisected_quota(weights: ScoreVector, quota: int, floor: float) -> InclusionVector:
    lowest = min(floor, quota / len(weights))
    low, high = -60.0, 60.0
    for _ in range(200):
        middle = (low + high) / 2
        if np.sum(np.clip(math.exp(middle) * weights, lowest, 1)) < quota:
            low = middle
        else:
            high = middle
    return np.clip(math.exp(high) * weights, lowest, 1)


def pairwise_draw(inclusion: InclusionVector, generator: np.random.Generator) -> SelectionMask:
    rates = array("d", inclusion.tobytes())
    undecided = np.flatnonzero((inclusion > 0) & (inclusion < 1)).astype(np.int64)
    waiting = array("q", generator.permutation(undecided).tobytes())
    draws = iter(array("d", generator.random(max(len(waiting) - 1, 0)).tobytes()))
    while len(waiting) >= 2:
        first, second = waiting.pop(), waiting.pop()
        raised = min(1 - rates[first], rates[second])
        lowered = min(rates[first], 1 - rates[second])
        if next(draws) < lowered / (raised + lowered):
            rates[first], rates[second] = rates[first] + raised, rates[second] - raised
            waiting.append(first if rates[first] < 1 - 1e-12 else second)
        else:
            rates[first], rates[second] = rates[first] - lowered, rates[second] + lowered
            waiting.append(second if rates[second] < 1 - 1e-12 else first)
    return np.array(rates) > 0.5


@pytest.mark.parametrize("seed", range(4))
def test_random_cases_meet_the_quota_exactly(seed: int) -> None:
    generator = np.random.default_rng(seed)
    for _ in range(150):
        flows = int(generator.integers(1, 200))
        quota = int(generator.integers(0, flows + 3))
        weights = generator.random(flows) ** generator.integers(1, 8)
        floor = Share(generator.random() * quota / (flows + quota))
        inclusion = exact_quota(weights, Quota(quota), floor)
        assert inclusion.sum() == pytest.approx(min(quota, flows), abs=1e-9)
        assert inclusion.min() >= min(floor, quota / flows)
        assert inclusion.max() <= 1
        assert draw_exact(inclusion, generator).sum() == min(quota, flows)


@pytest.mark.parametrize("seed", range(4))
def test_direct_solution_matches_a_plain_bisection(seed: int) -> None:
    generator = np.random.default_rng(seed)
    for _ in range(25):
        flows = int(generator.integers(2, 150))
        quota = int(generator.integers(1, flows))
        weights = generator.integers(1, 30, flows) / 30
        floor = Share(generator.random() * quota / flows)
        np.testing.assert_allclose(
            exact_quota(weights, Quota(quota), floor),
            bisected_quota(weights, quota, floor),
            atol=1e-11,
        )


def test_quota_edge_cases() -> None:
    weights = np.array([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(exact_quota(weights, Quota(0), Share(0.1)), np.zeros(3))
    np.testing.assert_array_equal(exact_quota(weights, Quota(3), Share(0.1)), np.ones(3))
    np.testing.assert_array_equal(exact_quota(weights, Quota(9), Share(0.1)), np.ones(3))
    np.testing.assert_allclose(exact_quota(weights, Quota(2), Share(0)), [0.5, 0.5, 1])
    np.testing.assert_allclose(exact_quota(weights, Quota(1), Share(1)), np.full(3, 1 / 3))
    assert not len(exact_quota(weights[:0], Quota(2), Share(0)))
    generator = np.random.default_rng(0)
    assert not len(draw_exact(weights[:0], generator))
    np.testing.assert_array_equal(draw_exact(weights, generator), [False, False, True])


def test_draw_rejects_rates_that_do_not_add_up_to_a_whole_quota() -> None:
    with pytest.raises(InvalidValueError):
        draw_exact(np.array([0.5, 0.2]), np.random.default_rng(0))


def test_draw_matches_the_plain_pairwise_procedure() -> None:
    generator = np.random.default_rng(8)
    for seed in range(200):
        flows = int(generator.integers(2, 120))
        quota = Quota(int(generator.integers(1, flows)))
        inclusion = exact_quota(generator.random(flows), quota, Share(0))
        np.testing.assert_array_equal(
            draw_exact(inclusion, np.random.default_rng(seed)),
            pairwise_draw(inclusion, np.random.default_rng(seed)),
        )


def test_draws_keep_the_rates_and_never_favour_pairs() -> None:
    generator = np.random.default_rng(11)
    inclusion = exact_quota(np.array([1.0, 2, 3, 4, 5, 6, 7, 30]), Quota(3), Share(0.1))
    trials = 40000
    draws = np.stack([draw_exact(inclusion, generator) for _ in range(trials)]).astype(np.float64)
    margin = 4.5 * math.sqrt(0.25 / trials)
    np.testing.assert_allclose(draws.mean(axis=0), inclusion, atol=margin)
    covariance = np.cov(draws, rowvar=False)
    pairs = covariance[np.triu_indices(len(inclusion), k=1)]
    assert pairs.max() <= margin
    assert pairs.mean() < -margin
    absent = ~np.any(draws[:, :4] > 0, axis=1)
    assert np.count_nonzero(absent) / trials <= np.prod(1 - inclusion[:4]) + margin


def test_missed_share_estimate_is_unbiased() -> None:
    generator = np.random.default_rng(12)
    flows = 40
    malicious = generator.random(flows) < 0.4
    alerted = generator.random(flows) < 0.3
    inclusion = exact_quota(generator.random(flows), Quota(9), Share(0.1))
    estimates = np.array(
        [
            estimate_missed(draw_exact(inclusion, generator), inclusion, malicious, alerted)
            for _ in range(20000)
        ],
        dtype=np.float64,
    )
    error = np.std(estimates) / math.sqrt(len(estimates))
    assert estimates.mean() == pytest.approx(np.mean(malicious & ~alerted), abs=4 * error)
    nothing = np.zeros(0, dtype=np.bool_)
    assert estimate_missed(nothing, np.zeros(0), nothing, nothing) == 0


def view(flows: int, seed: int = 0, hot_cells: tuple[int, ...] = ()) -> PursuitView:
    generator = np.random.default_rng(seed)
    hot = np.zeros(6, dtype=np.bool_)
    hot[list(hot_cells)] = True
    return PursuitView(
        scores=generator.normal(size=flows),
        threshold=DetectionThreshold(1),
        cells=generator.integers(0, 6, flows),
        hot=hot,
        novelty=generator.random(flows),
        second_opinion=None,
        spread_share=Share(0),
        rule=PursuitRule.SECOND_OPINION,
        patrol_quota=Quota(0),
        affinity=None,
    )


def _select(watched: PursuitView, quota: int) -> SelectionMask:
    return select_pursuit(watched, Quota(quota), np.random.default_rng(0))


def _with_opinion(watched: PursuitView, spread_share: float) -> PursuitView:
    generator = np.random.default_rng(9)
    flows = len(watched.scores)
    opinion = FlowScores(
        generator.normal(size=flows), generator.normal(size=(flows, 4)).astype(np.float32)
    )
    return replace(watched, second_opinion=opinion, spread_share=Share(spread_share))


@pytest.mark.parametrize("flows", [0, 1, 2, 37])
@pytest.mark.parametrize("quota", [0, 1, 2, 9, 60])
def test_selection_has_exactly_the_quota(flows: int, quota: int) -> None:
    for hot_cells in ((), (1, 3), (0, 1, 2, 3, 4, 5)):
        selected = _select(view(flows, quota, hot_cells), quota)
        assert np.count_nonzero(selected) == min(flows, quota)


def test_half_of_the_quota_goes_to_the_highest_quiet_scores_in_hot_cells() -> None:
    watched = view(80, seed=3, hot_cells=(2,))
    selected = _select(watched, 8)
    candidates = np.flatnonzero(np.equal(watched.cells, 2) & (watched.scores < 1))
    hot_count = round(study_config().pursuit.hot_share * 8)
    best = candidates[np.argsort(-watched.scores[candidates])[:hot_count]]
    assert selected[best].all()


def test_priority_clustered_pursuit_ranks_hot_cells_and_clusters_by_priority() -> None:
    watched = replace(
        _with_opinion(view(60, seed=5, hot_cells=(1, 2)), spread_share=0.67),
        rule=PursuitRule.PRIORITY_CLUSTERED,
    )
    selected = _select(watched, 9)
    assert np.count_nonzero(selected) == 9
    assert selected.dtype == np.bool_


def test_the_rest_goes_to_flows_near_the_threshold_or_unlike_benign_traffic() -> None:
    watched = view(80, seed=4)
    nearness = -np.abs(watched.scores - 1)
    priority = 0.6 * robust_standing(nearness) + 0.4 * robust_standing(watched.novelty)
    selected = _select(watched, 7)
    assert priority[selected].min() >= priority[~selected].max()


def test_standing_is_centred_scaled_and_limited() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 1000.0])
    np.testing.assert_allclose(
        robust_standing(values), [-2 / 1.4827, -1 / 1.4827, 0, 1 / 1.4827, 5], rtol=1e-12
    )
    np.testing.assert_array_equal(robust_standing(np.ones(4)), np.zeros(4))
    assert not len(robust_standing(np.array([], dtype=np.float64)))


@pytest.mark.parametrize("spread_share", [0, 0.33, 1])
@pytest.mark.parametrize("quota", [1, 2, 9, 36, 60])
def test_a_second_opinion_keeps_the_quota_exact(spread_share: float, quota: int) -> None:
    for hot_cells in ((), (1, 3)):
        watched = _with_opinion(view(37, quota, hot_cells), spread_share)
        assert np.count_nonzero(_select(watched, quota)) == min(37, quota)


def test_flows_that_only_the_site_model_suspects_are_pursued() -> None:
    watched = _with_opinion(view(80, seed=4), 0)
    opinion = watched.second_opinion
    assert opinion is not None
    logits = watched.scores.copy()
    logits[[5, 40]] += 50
    fooled = replace(watched, second_opinion=replace(opinion, logits=logits))
    assert _select(fooled, 4)[[5, 40]].all()
    assert not _select(replace(fooled, second_opinion=None), 4)[[5, 40]].any()


def test_the_versions_of_the_second_opinion_pursue_different_flows() -> None:
    quiet = np.zeros(60)
    generator = np.random.default_rng(2)
    shared = quiet + generator.normal(size=60) / 100
    own = shared + generator.normal(size=60) / 100
    shared[[7, 20, 33]] = [0, 0, -4]
    own[[7, 20, 33]] = [5, -4, -0.03]
    opinion = FlowScores(own, np.zeros((60, 4), dtype=np.float32))
    watched = replace(
        view(60),
        scores=shared,
        novelty=quiet,
        threshold=DetectionThreshold(-2),
        second_opinion=opinion,
    )
    chosen = {
        rule: _select(replace(watched, rule=rule), 3)
        for rule in (PursuitRule.SECOND_OPINION, PursuitRule.UNSIGNED, PursuitRule.SITE_SCORE)
    }
    own_side = {rule: mask[[7, 20, 33]].tolist() for rule, mask in chosen.items()}
    assert own_side[PursuitRule.SECOND_OPINION] == [True, False, True]
    assert own_side[PursuitRule.UNSIGNED] == [True, True, True]
    assert own_side[PursuitRule.SITE_SCORE] == [True, False, False]


def test_the_spread_part_takes_doubtful_flows_from_different_groups() -> None:
    generator = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 10)
    embeddings = (np.eye(4)[groups] * 20 + generator.normal(size=(40, 4)) / 10).astype(np.float32)
    watched = replace(
        view(40, seed=1),
        second_opinion=FlowScores(np.zeros(40), embeddings),
        spread_share=Share(1),
    )
    assert set(groups[_select(watched, 4)]) == {0, 1, 2, 3}


@pytest.mark.parametrize("coordinate", [0, 1])
def test_clusters_use_distinct_rows_even_when_the_first_coordinate_ties(coordinate: int) -> None:
    points = np.zeros((6, 2))
    points[:, coordinate] = [1, 2, 3, 1, 2, 3]
    generator = np.random.default_rng(9)
    labels = cluster_points(points, Quota(3), generator)
    np.testing.assert_array_equal(labels[:3], labels[3:])
    assert len(np.unique(labels)) == 3


def test_a_single_cluster_preserves_the_random_stream() -> None:
    generator = np.random.default_rng(11)
    points = np.eye(5)
    labels = cluster_points(points, Quota(1), generator)
    np.testing.assert_array_equal(labels, np.zeros(5, dtype=np.int64))
    assert generator.random() == np.random.default_rng(11).random()


def test_sparse_hot_cells_are_selected_even_below_the_hot_limit() -> None:
    watched = replace(view(80, seed=3, hot_cells=(2,)), rule=PursuitRule.PRIORITY_CLUSTERED)
    watched.cells[:] = 0
    watched.cells[0] = 2
    watched.scores[0] = -100
    selected = _select(watched, 9)
    assert selected[0]
    assert np.count_nonzero(selected) == 9


def test_alert_discount_breaks_symmetric_boundary_ties_in_favour_of_quiet_flows() -> None:
    watched = replace(view(2), scores=np.array([2.0, 0.0]), novelty=np.zeros(2))
    np.testing.assert_array_equal(_select(watched, 1), [True, False])
    np.testing.assert_array_equal(
        _select(replace(watched, patrol_quota=Quota(1)), 1), [False, True]
    )


@pytest.mark.parametrize("label", [False, True])
def test_verdict_affinity_needs_both_classes(*, label: bool) -> None:
    flows = np.eye(2, dtype=np.float32)
    history = Verdicts(flows, np.full(2, label), np.ones(2))
    assert verdict_affinity(flows, history) is None


def test_verdict_affinity_caps_duplicates_and_ignores_benign_neighbours() -> None:
    reference = np.array([[0.0], [4.0]], dtype=np.float32)
    history = Verdicts(reference, np.array([False, True]), np.ones(2))
    flows = np.arange(5, dtype=np.float32).reshape(-1, 1)
    affinity = verdict_affinity(flows, history)
    assert affinity is not None
    np.testing.assert_allclose(affinity, [0, 0, 0, np.log(3.0001 / 1.0001), 5])


def test_verdict_affinity_breaks_ties_only_with_whole_patrol_slots() -> None:
    watched = replace(
        view(2), scores=np.zeros(2), novelty=np.zeros(2), affinity=np.array([0.0, 1.0])
    )
    np.testing.assert_array_equal(_select(watched, 1), [True, False])
    np.testing.assert_array_equal(
        _select(replace(watched, patrol_quota=Quota(1)), 1), [False, True]
    )


def test_benign_references_can_each_veto_a_memory_alert() -> None:
    flows = np.array([[0.0], [5.0], [10.0]], dtype=np.float32)
    history = Verdicts(flows, np.array([False, True, False]), np.ones(3))
    retained = passes_benign_reference(flows, history, flows[:1], flows[-1:])
    np.testing.assert_array_equal(retained, [False, True, False])
    empty = replace(history, labels=np.zeros(3, dtype=bool))
    assert not passes_benign_reference(flows, empty, flows[:1], flows[-1:]).any()
