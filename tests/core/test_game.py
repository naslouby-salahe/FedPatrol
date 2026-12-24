import math
from collections.abc import Mapping

import numpy as np
import pytest

from fedpatrol.core.game import (
    PatrolPlan,
    PatrolProblem,
    best_response,
    coverage_credit,
    detection_strength,
    plan_alone,
    plan_patrols,
)
from fedpatrol.types import (
    BudgetShare,
    CellRates,
    CoordinationRule,
    DetectionStrength,
    PlanningError,
    SiteCellMatrix,
    SiteCount,
    SiteVector,
)
from tests.support.workspace import REPOSITORY_STUDY, write_study_config

ITERATED = [rule for rule in CoordinationRule if rule is not CoordinationRule.LINEAR]
HORIZON = 10


def federation(sites: int, cells: int, seed: int = 0, overclaimers: int = 0) -> PatrolProblem:
    generator = np.random.default_rng(seed)
    profiles = generator.dirichlet(np.full(cells, 0.05 * 20.0 ** (seed % 3)), size=sites)
    return PatrolProblem(
        profiles=(profiles + 0.002) / (1 + 0.002 * cells),
        budgets=generator.uniform(0.02, 0.09, sites),
        strength=detection_strength(SiteCount(sites)),
        overclaiming=np.arange(sites) < overclaimers,
    )


def change_patrol_settings(changes: Mapping[str, float]) -> None:
    lines = REPOSITORY_STUDY.splitlines()
    names = [line.strip().split(":")[0] for line in lines]
    for name, number in changes.items():
        position = names.index(name, names.index("patrol"))
        lines[position] = f"  {name}: {number}"
    write_study_config("\n".join(lines))


def plan(problem: PatrolProblem, rule: CoordinationRule) -> PatrolPlan:
    return plan_patrols([problem], rule)[0]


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
        overclaiming=np.array([False]),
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
    found = plan(problem, rule)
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
    planned = plan(problem, rule).objective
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
    assert plan(problem, rule).objective >= expected
    assert rule is CoordinationRule.UNCOORDINATED or (
        plan(problem, rule).objective <= planned + 1e-12
    )


@pytest.mark.parametrize(("sites", "cells", "seed"), [(3, 6, 0), (4, 10, 1), (8, 16, 2)])
def test_log_escape_plan_is_within_a_thousandth_of_the_optimum(
    sites: int, cells: int, seed: int
) -> None:
    problem = federation(sites, cells, seed)
    reference = optimum(problem, None, sites, cells)
    best = log_escape(coverage_credit(reference, problem.strength).sum(axis=0))
    planned = plan(problem, CoordinationRule.LOG_ESCAPE).objective
    assert best - 1e-3 <= planned <= best + 1e-8


def test_reported_mix_and_objective_belong_to_the_returned_rates() -> None:
    problem = federation(8, 64)
    credit_of = coverage_credit
    for rule in (CoordinationRule.LOG_ESCAPE, CoordinationRule.UNCOORDINATED):
        found = plan(problem, rule)
        credit = credit_of(found.rates, problem.strength).sum(axis=0)
        np.testing.assert_allclose(found.attacker_mix, attacker_mix(credit), atol=1e-14)
        assert found.objective == pytest.approx(log_escape(credit), abs=1e-12)
    found = plan(problem, CoordinationRule.ENTROPIC)
    escapes = np.exp(-credit_of(found.rates, problem.strength).sum(axis=0))
    weights = np.exp(6 * escapes)
    np.testing.assert_allclose(found.attacker_mix, weights / weights.sum(keepdims=True), rtol=1e-12)


def test_coordination_beats_sites_planning_on_their_own() -> None:
    problem = federation(8, 64)
    together = plan(problem, CoordinationRule.LOG_ESCAPE).objective
    apart = plan(problem, CoordinationRule.UNCOORDINATED).objective
    assert together > apart + 0.01


def test_uncoordinated_plan_equals_separate_plans() -> None:
    problem = federation(5, 16)
    found = plan(problem, CoordinationRule.UNCOORDINATED)
    for site in range(5):
        chosen = slice(site, site + 1)
        single = PatrolProblem(
            problem.profiles[chosen],
            problem.budgets[chosen],
            problem.strength,
            problem.overclaiming[chosen],
        )
        rates = plan(single, CoordinationRule.LOG_ESCAPE).rates
        np.testing.assert_allclose(found.rates[chosen], rates, atol=1e-14)


@pytest.mark.parametrize("rule", list(CoordinationRule))
def test_planning_runs_together_equals_planning_them_one_by_one(rule: CoordinationRule) -> None:
    whole = [federation(8, 16, seed, overclaimers=seed % 3) for seed in range(4)]
    problems = [
        PatrolProblem(
            problem.profiles[absent:],
            problem.budgets[absent:],
            problem.strength,
            problem.overclaiming[absent:],
        )
        for absent, problem in enumerate(whole)
    ]
    together = plan_patrols(problems, rule)
    assert len(together) == len(problems)
    for found, problem in zip(together, problems, strict=True):
        alone = plan(problem, rule)
        np.testing.assert_array_equal(found.rates, alone.rates)
        np.testing.assert_array_equal(found.attacker_mix, alone.attacker_mix)
        assert found.objective == alone.objective


def test_runs_with_different_strengths_cannot_be_planned_together() -> None:
    with pytest.raises(PlanningError):
        plan_patrols([federation(5, 4), federation(8, 4)], CoordinationRule.LOG_ESCAPE)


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
    assert plan(same, rule).objective == pytest.approx(uniform, abs=3e-4)
    assert plan(different, rule).objective > uniform + 0.02


def test_linear_plan_reaches_its_dual_bound() -> None:
    problem = federation(4, 8)
    found = plan(problem, CoordinationRule.LINEAR)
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
    found = plan(problem, CoordinationRule.LOG_ESCAPE)
    cap = -math.log(1 - problem.strength)
    credit = coverage_credit(found.rates, problem.strength)
    believed: CellRates = credit[overclaimers:].sum(axis=0) + overclaimers * cap
    np.testing.assert_allclose(found.attacker_mix, attacker_mix(believed), atol=1e-14)
    overstated = found.objective - log_escape(credit.sum(axis=0))
    assert 0 < overstated <= overclaimers * cap
    floors = coverage_credit(0.3 * problem.budgets[overclaimers:, None], problem.strength)
    assert np.all(credit[overclaimers:].sum(axis=0) >= floors.sum() - 1e-12)


def test_overclaims_do_not_matter_when_no_credit_is_shared() -> None:
    honest, dishonest = federation(6, 12), federation(6, 12, overclaimers=2)
    for rule in (CoordinationRule.LINEAR, CoordinationRule.UNCOORDINATED):
        first, second = plan(honest, rule), plan(dishonest, rule)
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
        plan(impossible, CoordinationRule.LINEAR)
