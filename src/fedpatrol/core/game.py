import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    BudgetShare,
    CellRates,
    CoordinationRule,
    DetectionStrength,
    GroupSizes,
    Objective,
    PlanningError,
    SiteCellMatrix,
    SiteCount,
    SiteMask,
    SiteVector,
    StepCount,
)


@dataclass(frozen=True, slots=True)
class PatrolProblem:
    profiles: SiteCellMatrix
    budgets: SiteVector
    strength: DetectionStrength
    overclaiming: SiteMask


@dataclass(frozen=True, slots=True)
class PatrolPlan:
    rates: SiteCellMatrix
    attacker_mix: CellRates
    objective: Objective


@dataclass(frozen=True, slots=True)
class _AttackerReply:
    objectives: SiteVector
    mixes: SiteCellMatrix
    prices: SiteCellMatrix


@dataclass(frozen=True, slots=True)
class _SoftMaximum:
    levels: SiteVector
    mixes: SiteCellMatrix


@dataclass(frozen=True, slots=True)
class _Search:
    rates: SiteCellMatrix
    reply: _AttackerReply


def detection_strength(sites: SiteCount) -> DetectionStrength:
    settings = study_config().patrol
    return DetectionStrength(min(settings.largest_strength, settings.expected_victims / sites))


def coverage_credit(rates: SiteCellMatrix, strength: DetectionStrength) -> SiteCellMatrix:
    return -np.log1p(strength * np.expm1(-study_config().patrol.campaign_horizon * rates))


def _lowest_rates(budgets: SiteVector) -> SiteVector:
    return np.clip(study_config().patrol.floor_share * budgets, 0, 1)


def best_response(prices: SiteCellMatrix, problem: PatrolProblem) -> SiteCellMatrix:
    settings = study_config().patrol
    horizon = settings.campaign_horizon
    odds = problem.strength / (1 - problem.strength)
    values = horizon * prices / np.maximum(problem.profiles, settings.smallest_share)
    floors = _lowest_rates(problem.budgets)[:, None]
    lowest, highest = np.exp(horizon * floors), math.exp(horizon)
    allowed = horizon * problem.budgets
    typical = horizon * prices.sum(axis=1) / (1 + np.exp(allowed) / odds)
    grid = math.exp2(settings.bisection_steps)
    spacing = 2 * settings.multiplier_range / grid
    over = np.zeros(len(allowed), dtype=np.float64)
    within = np.full(len(allowed), grid, dtype=np.float64)
    probe = np.rint((np.log(typical) + settings.multiplier_range) / spacing)
    probes = 0
    while np.any(within - over > 1):
        halfway = np.floor((over + within) / 2)
        is_open = within - over > 1
        probe = np.clip(
            probe if probes < settings.bisection_steps else halfway, over + 1, within - 1
        )
        scaled = values * np.exp(settings.multiplier_range - spacing * probe)[:, None]
        gains = np.clip(odds * (scaled - 1), lowest, highest)
        excess = (problem.profiles * np.log(gains)).sum(axis=1) - allowed
        is_free = (gains > lowest) & (gains < highest)
        slopes = (problem.profiles * is_free * odds * scaled / gains).sum(axis=1)
        distance = np.abs(excess) / (np.maximum(slopes, settings.smallest_share) * spacing)
        over = np.where(is_open & (excess > 0), probe, over)
        within = np.where(is_open & (excess <= 0), probe, within)
        probe = probe + np.where(excess > 0, 1, -1) * np.maximum(np.ceil(distance), 1)
        probes += 1
    scaled = values * np.exp(settings.multiplier_range - spacing * within)[:, None]
    gains = np.clip(odds * (scaled - 1), lowest, highest)
    return np.clip(np.log(gains) / horizon, floors, 1)


def _reported_credit(rates: SiteCellMatrix, problem: PatrolProblem) -> SiteCellMatrix:
    most = -math.log1p(-problem.strength)
    claimed = np.where(
        problem.overclaiming[:, None],
        study_config().patrol.overclaim_factor * most,
        coverage_credit(rates, problem.strength),
    )
    return np.clip(claimed, 0, most)


def _soft_maximum(exponents: SiteCellMatrix) -> _SoftMaximum:
    highest = exponents.max(axis=1, keepdims=True)
    weights = np.exp(exponents - highest)
    levels = highest[:, 0] + np.log(weights.mean(axis=1))
    return _SoftMaximum(levels, weights / weights.sum(axis=1, keepdims=True))


def _reply_to_log_escape(credit: SiteCellMatrix) -> _AttackerReply:
    aversion = study_config().patrol.log_escape_aversion
    worst = _soft_maximum(-aversion * credit)
    return _AttackerReply(-worst.levels / aversion, worst.mixes, worst.mixes)


def _reply_to_entropic(credit: SiteCellMatrix) -> _AttackerReply:
    sharpness = study_config().patrol.entropic_sharpness
    escapes = np.exp(-credit)
    worst = _soft_maximum(sharpness * escapes)
    return _AttackerReply(1 - worst.levels / sharpness, worst.mixes, worst.mixes * escapes)


def _reply_to_mixture(
    credit: SiteCellMatrix, mixes: SiteCellMatrix, turn: StepCount
) -> _AttackerReply:
    settings = study_config().patrol
    worst_share = settings.worst_cell_share
    escapes = np.exp(-credit)
    surprise = escapes / escapes.mean(axis=1, keepdims=True) - 1
    growth = np.minimum(2 / math.sqrt(turn) * surprise, settings.largest_growth_exponent)
    grown: SiteCellMatrix = np.maximum(mixes * np.exp(growth), settings.smallest_share)
    updated: SiteCellMatrix = grown / grown.sum(axis=1, keepdims=True)
    caught = 1 - escapes
    return _AttackerReply(
        (1 - worst_share) * caught.mean(axis=1) + worst_share * caught.min(axis=1),
        updated,
        ((1 - worst_share) / len(credit.T) + worst_share * updated) * escapes,
    )


def _sum_groups(credit: SiteCellMatrix, sizes: GroupSizes) -> SiteCellMatrix:
    groups = np.split(credit, np.cumsum(sizes)[:-1])
    return np.stack([np.add.reduce(group, axis=0) for group in groups])


def _iterate(problem: PatrolProblem, rule: CoordinationRule, sizes: GroupSizes) -> _Search:
    cells = problem.profiles.size // len(problem.profiles)

    def reply_to(rates: SiteCellMatrix, mixes: SiteCellMatrix, turn: StepCount) -> _AttackerReply:
        credit = _sum_groups(_reported_credit(rates, problem), sizes)
        if rule is CoordinationRule.ENTROPIC:
            return _reply_to_entropic(credit)
        if rule is CoordinationRule.MIXTURE:
            return _reply_to_mixture(credit, mixes, turn)
        return _reply_to_log_escape(credit)

    start = np.clip(problem.budgets, 0, 1)[:, None]
    rates = np.repeat(start, cells, axis=1)
    reply = reply_to(rates, np.full((len(sizes), cells), 1 / cells), StepCount(1))
    best = _Search(rates, reply)
    for turn in range(1, study_config().patrol.steps + 1):
        pace = 2 / (turn + 1)
        rates = (1 - pace) * rates + pace * best_response(
            np.repeat(reply.prices, sizes, axis=0), problem
        )
        reply = reply_to(rates, reply.mixes, StepCount(turn + 1))
        is_better = (reply.objectives > best.reply.objectives)[:, None]
        best = _Search(
            np.where(np.repeat(is_better, sizes, axis=0), rates, best.rates),
            _AttackerReply(
                np.maximum(reply.objectives, best.reply.objectives),
                np.where(is_better, reply.mixes, best.reply.mixes),
                np.where(is_better, reply.prices, best.reply.prices),
            ),
        )
    return best


def _plan_linear(problem: PatrolProblem) -> PatrolPlan:
    from scipy.optimize import linprog
    from scipy.sparse import csr_array

    sites, rates = len(problem.profiles), problem.profiles.size
    cells = rates // sites
    cell_rows = np.tile(np.arange(cells), sites)
    site_rows = cells + np.repeat(np.arange(sites), cells)
    constraints = csr_array(
        (
            np.concatenate([np.full(rates, -1.0), np.ones(cells), problem.profiles.ravel()]),
            (
                np.concatenate([cell_rows, np.arange(cells), site_rows]),
                np.concatenate([np.arange(rates), np.full(cells, rates), np.arange(rates)]),
            ),
        ),
        shape=(cells + sites, rates + 1),
    )
    lowest = np.append(np.repeat(_lowest_rates(problem.budgets), cells), -np.inf)
    solution = linprog(
        np.append(np.zeros(rates), -1),
        constraints,
        np.concatenate([np.zeros(cells), problem.budgets]),
        bounds=np.column_stack([lowest, np.append(np.ones(rates), np.inf)]),
        method="highs",
    )
    if not solution.success:
        raise PlanningError(f"The linear patrol plan failed: {solution.message}")
    return PatrolPlan(
        rates=solution.x[:rates].reshape(sites, cells),
        attacker_mix=-solution.ineqlin.marginals[:cells],
        objective=Objective(-solution.fun),
    )


def _join(problems: Sequence[PatrolProblem], rule: CoordinationRule) -> PatrolProblem:
    strengths = {problem.strength for problem in problems}
    if len(strengths) != 1:
        raise PlanningError(f"Plans made together need one detection strength, got {strengths}")
    overclaiming = np.concatenate([problem.overclaiming for problem in problems])
    return PatrolProblem(
        profiles=np.concatenate([problem.profiles for problem in problems]),
        budgets=np.concatenate([problem.budgets for problem in problems]),
        strength=strengths.pop(),
        overclaiming=overclaiming & (rule is not CoordinationRule.UNCOORDINATED),
    )


def plan_patrols(
    problems: Sequence[PatrolProblem], rule: CoordinationRule
) -> tuple[PatrolPlan, ...]:
    if rule is CoordinationRule.LINEAR:
        return tuple(_plan_linear(problem) for problem in problems)
    joined = _join(problems, rule)
    is_shared = rule is not CoordinationRule.UNCOORDINATED
    federations = np.array([len(problem.profiles) for problem in problems])
    groups = federations if is_shared else np.ones_like(federations, shape=len(joined.budgets))
    found = _iterate(joined, rule, groups)
    reply = found.reply
    if not is_shared:
        credit = coverage_credit(found.rates, joined.strength)
        reply = _reply_to_log_escape(_sum_groups(credit, federations))
    runs = len(problems)
    return tuple(
        PatrolPlan(rates, mix.ravel(), Objective(np.max(objective)))
        for rates, mix, objective in zip(
            np.split(found.rates, np.cumsum(federations)[:-1]),
            np.split(reply.mixes, runs),
            np.split(reply.objectives, runs),
            strict=True,
        )
    )


def plan_alone(profile: CellRates, budget: BudgetShare) -> CellRates:
    problem = PatrolProblem(
        profiles=profile[None, :],
        budgets=np.array([budget], dtype=np.float64),
        strength=study_config().patrol.strength_alone,
        overclaiming=np.zeros(1, dtype=np.bool_),
    )
    return best_response(np.full((1, len(profile)), 1 / len(profile)), problem).ravel()
