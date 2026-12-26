import math
from array import array
from dataclasses import (
    dataclass,
)

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning import FlowScores, Verdicts
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BudgetShare,
    CellMask,
    CellRates,
    CellVector,
    ClusterCount,
    CoordinationRule,
    DetectionStrength,
    DetectionThreshold,
    FeatureMatrix,
    FlowMatrix,
    GroupSizes,
    InclusionVector,
    InvalidValueError,
    LabelVector,
    MissedShareEstimate,
    Objective,
    PlanningError,
    PursuitRule,
    Quota,
    RowIndices,
    ScoreVector,
    SelectionMask,
    Share,
    SiteCellMask,
    SiteCellMatrix,
    SiteCount,
    SiteVector,
    StepCount,
)


@dataclass(frozen=True, slots=True)
class PatrolProblem:
    profiles: SiteCellMatrix
    budgets: SiteVector
    strength: DetectionStrength
    overclaiming: SiteCellMask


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
        problem.overclaiming,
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


@step
def plan_patrol(problem: PatrolProblem, rule: CoordinationRule) -> PatrolPlan:
    if rule is CoordinationRule.LINEAR:
        return _plan_linear(problem)
    federation = np.array([len(problem.profiles)])
    if rule is CoordinationRule.UNIFORM:
        flat = np.repeat(problem.budgets[:, None], len(problem.profiles.T), axis=1)
        reply = _reply_to_log_escape(_sum_groups(_reported_credit(flat, problem), federation))
        return PatrolPlan(flat, reply.mixes.ravel(), Objective(np.max(reply.objectives)))
    if rule is CoordinationRule.UNCOORDINATED:
        honest = PatrolProblem(
            problem.profiles, problem.budgets, problem.strength, np.zeros_like(problem.overclaiming)
        )
        found = _iterate(honest, rule, np.ones_like(federation, shape=len(problem.budgets)))
        credit = coverage_credit(found.rates, problem.strength)
        reply = _reply_to_log_escape(_sum_groups(credit, federation))
    else:
        found = _iterate(problem, rule, federation)
        reply = found.reply
    return PatrolPlan(found.rates, reply.mixes.ravel(), Objective(np.max(reply.objectives)))


def plan_alone(profile: CellRates, budget: BudgetShare) -> CellRates:
    problem = PatrolProblem(
        profiles=profile[None, :],
        budgets=np.array([budget], dtype=np.float64),
        strength=study_config().patrol.strength_alone,
        overclaiming=np.zeros((1, len(profile)), dtype=np.bool_),
    )
    return best_response(np.full((1, len(profile)), 1 / len(profile)), problem).ravel()


def exact_quota(weights: ScoreVector, quota: Quota, floor: Share) -> InclusionVector:
    flows = len(weights)
    if quota == 0 or flows == 0:
        return np.zeros(flows, dtype=np.float64)
    if quota >= flows:
        return np.ones(flows, dtype=np.float64)
    smallest = study_config().patrol.smallest_share
    lowest = min(max(floor, smallest), quota / flows)
    positive = np.maximum(weights, smallest)
    ordered = np.sort(positive)
    running = np.concatenate([[0], np.cumsum(ordered)])
    scales = np.sort(np.concatenate([lowest / ordered, 1 / ordered]))
    at_floor = np.searchsorted(ordered, lowest / scales, side="right")
    below_one = np.maximum(np.searchsorted(ordered, 1 / scales), at_floor)
    totals = (
        lowest * at_floor + flows - below_one + scales * (running[below_one] - running[at_floor])
    )
    return np.clip(np.interp(quota, totals, scales) * positive, lowest, 1)


def _settle_pairs(rates: InclusionVector, draws: InclusionVector) -> SelectionMask:
    has_won = [False] * len(rates)
    carried = 0
    held, *others = array("d", rates.tobytes())
    for challenger, (rate, draw) in enumerate(
        zip(others, array("d", draws.tobytes()), strict=True), start=1
    ):
        combined = held + rate
        is_full = combined >= 1
        carried_wins = draw * (2 - combined) < 1 - rate if is_full else draw * combined < held
        winner, loser = (carried, challenger) if carried_wins else (challenger, carried)
        if is_full:
            has_won[winner] = True
        carried = loser if is_full else winner
        held = combined - is_full
    has_won[carried] = 2 * held > 1
    return np.array(has_won, dtype=np.bool_)


def draw_exact(inclusion: InclusionVector, generator: np.random.Generator) -> SelectionMask:
    total = np.sum(inclusion)
    if abs(total - round(total)) > study_config().patrol.largest_quota_error:
        raise InvalidValueError(f"Inclusion rates add up to {total}, not to a whole quota")
    selected = inclusion >= 1
    undecided = generator.permutation(np.flatnonzero((inclusion > 0) & ~selected))[::-1]
    if len(undecided):
        draws = generator.random(len(undecided) - 1)
        selected[undecided] = _settle_pairs(inclusion[undecided], draws)
    return selected


def estimate_missed(
    inspected: SelectionMask,
    inclusion: InclusionVector,
    malicious: LabelVector,
    alerted: SelectionMask,
) -> MissedShareEstimate:
    if not len(inspected):
        return MissedShareEstimate(0)
    missed = inspected & malicious & ~alerted
    return MissedShareEstimate((1 / inclusion[missed]).sum() / len(inspected))


@dataclass(frozen=True, slots=True)
class PursuitView:
    scores: ScoreVector
    threshold: DetectionThreshold
    cells: CellVector
    hot: CellMask
    novelty: ScoreVector
    second_opinion: FlowScores | None
    spread_share: Share
    rule: PursuitRule
    patrol_quota: Quota
    affinity: ScoreVector | None


def verdict_affinity(flows: FlowMatrix, history: Verdicts) -> ScoreVector | None:
    from scipy.spatial.distance import cdist

    if not history.labels.any() or history.labels.all():
        return None
    settings = study_config().pursuit
    benign = cdist(flows, history.flows[~history.labels]).min(axis=1)
    malicious = cdist(flows, history.flows[history.labels]).min(axis=1)
    floor = settings.deviation_floor
    evidence = np.log((benign + floor) / (malicious + floor))
    return np.clip(evidence, 0, settings.largest_standing)


def passes_benign_reference(
    flows: FlowMatrix, history: Verdicts, bootstrap: FlowMatrix, calibration: FlowMatrix
) -> SelectionMask:
    from scipy.spatial.distance import cdist

    if not history.labels.any():
        return np.zeros(len(flows), dtype=np.bool_)
    settings = study_config().pursuit
    floor = settings.deviation_floor
    malicious = cdist(flows, history.flows[history.labels]).min(axis=1) + floor
    benign = (
        np.minimum(
            cdist(flows, bootstrap).min(axis=1, initial=np.inf),
            cdist(flows, calibration).min(axis=1, initial=np.inf),
        )
        + floor
    )
    return benign > settings.benign_distance_ratio * malicious


def robust_standing(values: ScoreVector) -> ScoreVector:
    if not len(values):
        return values
    settings = study_config().pursuit
    offsets = values - np.median(values)
    spread = np.median(np.abs(offsets), keepdims=True)
    standing = offsets / (settings.normal_consistency * spread + settings.deviation_floor)
    return np.clip(standing, -settings.largest_standing, settings.largest_standing)


def cluster_order(clusters: CellVector, ranking: ScoreVector, quota: Quota) -> RowIndices:
    by_cluster = np.lexsort((ranking, clusters))
    sorted_clusters = clusters[by_cluster]
    cuts = np.flatnonzero(np.diff(sorted_clusters)) + 1
    first_places = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(sorted_clusters)]])
    sizes = ends - first_places
    turns = np.empty(len(clusters), dtype=np.int64)
    turns[by_cluster] = np.arange(len(clusters)) - np.repeat(first_places, sizes)
    return np.lexsort((ranking, turns))[:quota]


def cluster_points(
    points: FeatureMatrix, wanted: Quota, generator: np.random.Generator
) -> CellVector:
    from sklearn.cluster import KMeans

    if wanted <= 1:
        return np.zeros(len(points), dtype=np.int64)
    count = min(wanted, len(points))
    if points.shape[1] == 0 or len(np.unique(points[:count, 0])) < count:
        count = min(count, len(np.unique(points, axis=0)))
    if count <= 1:
        return np.zeros(len(points), dtype=np.int64)
    return (
        KMeans(
            n_clusters=ClusterCount(count),
            n_init=study_config().pursuit.cluster_restarts,
            random_state=generator.integers(np.iinfo(np.int32).max).item(),
        )
        .fit_predict(points)
        .astype(np.int64)
    )


def _doubt_clusters(
    opinion: FlowScores, quota: Quota, generator: np.random.Generator
) -> CellVector:
    doubt = np.exp(-np.logaddexp(0, np.abs(opinion.logits)))
    return cluster_points(opinion.embeddings.astype(np.float64) * doubt[:, None], quota, generator)


def spread_over_doubt(
    opinion: FlowScores, scores: ScoreVector, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    clusters = _doubt_clusters(opinion, quota, generator)
    return cluster_order(clusters, np.abs(scores), quota)


def _opinion_strength(opinion: ScoreVector, scores: ScoreVector, rule: PursuitRule) -> ScoreVector:
    match rule:
        case PursuitRule.SITE_SCORE:
            return opinion
        case PursuitRule.UNSIGNED:
            return np.abs(opinion - scores)
        case _:
            return opinion - scores


def _priority_scores(view: PursuitView, rows: RowIndices) -> ScoreVector:
    settings = study_config().pursuit
    scores = view.scores[rows]
    priority = settings.boundary_weight * robust_standing(
        -np.abs(scores - view.threshold)
    ) + settings.novelty_weight * robust_standing(view.novelty[rows])
    if view.second_opinion is not None:
        strength = _opinion_strength(view.second_opinion.logits[rows], scores, view.rule)
        priority = priority + settings.opinion_weight * robust_standing(strength)
    if view.patrol_quota > 0:
        if view.rule is not PursuitRule.WITHOUT_DISCOUNT:
            priority = priority - np.logaddexp(0, scores - view.threshold)
        if view.affinity is not None:
            priority = priority + view.affinity[rows]
    return priority


def _hottest(view: PursuitView, quota: Quota) -> RowIndices:
    limit = round(study_config().pursuit.hot_share * quota)
    quiet = np.flatnonzero((view.scores < view.threshold) & view.hot[view.cells])
    if not limit or len(quiet) <= limit:
        return quiet[:limit]
    scores = view.scores
    if view.rule in {
        PursuitRule.PRIORITY_CLUSTERED,
        PursuitRule.WITHOUT_MEMORY,
        PursuitRule.WITHOUT_DISCOUNT,
    }:
        scores = _priority_scores(view, np.arange(len(scores), dtype=np.int64))
    ranked = np.argsort(-scores[quiet], kind="stable")
    return quiet[ranked[:limit]]


def _spread_pick(
    view: PursuitView, left: RowIndices, spread: Quota, generator: np.random.Generator
) -> RowIndices:
    opinion = view.second_opinion
    if opinion is None:
        return np.empty(0, dtype=np.int64)
    doubted = FlowScores(opinion.logits[left], opinion.embeddings[left])
    if view.rule in {
        PursuitRule.PRIORITY_CLUSTERED,
        PursuitRule.WITHOUT_MEMORY,
        PursuitRule.WITHOUT_DISCOUNT,
    }:
        clusters = _doubt_clusters(doubted, spread, generator)
        ranking = -_priority_scores(view, left)
        return left[cluster_order(clusters, ranking, spread)]
    return left[spread_over_doubt(doubted, view.scores[left], spread, generator)]


def select_pursuit(
    view: PursuitView, quota: Quota, generator: np.random.Generator
) -> SelectionMask:
    flows = len(view.scores)
    if quota >= flows:
        return np.ones(flows, dtype=np.bool_)
    selected = np.zeros(flows, dtype=np.bool_)
    if quota == 0:
        return selected
    selected[_hottest(view, quota)] = True
    remaining = Quota(quota - np.count_nonzero(selected).item())
    opinion = view.second_opinion
    spread = Quota(0 if opinion is None else round(view.spread_share * remaining))
    if greedy := remaining - spread:
        available = np.flatnonzero(~selected)
        priority = _priority_scores(view, available)
        selected[available[np.argsort(-priority, kind="stable")[:greedy]]] = True
    if opinion is not None and spread:
        selected[_spread_pick(view, np.flatnonzero(~selected), spread, generator)] = True
    return selected
