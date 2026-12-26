import math
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import (
    dataclass,
)

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core.cells import cell_profile
from fedpatrol.core.patrol import (
    PursuitView,
    cluster_order,
    cluster_points,
    draw_exact,
    exact_quota,
    plan_alone,
    robust_standing,
    select_pursuit,
    spread_over_doubt,
)
from fedpatrol.learning import (
    FlowScores,
    TrainingJob,
    TrainingPlan,
    Verdicts,
    initial_weights,
    score_batch,
    train_batch,
)
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BudgetShare,
    CellCount,
    CellCounts,
    CellMask,
    CellRates,
    CellVector,
    DetectionThreshold,
    EmbeddingMatrix,
    FeatureCount,
    FlowCount,
    FlowMatrix,
    InclusionVector,
    InvalidValueError,
    Method,
    Proximity,
    PursuitRule,
    Quota,
    RowIndices,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
)


def fit_anomaly_scorer(observed: FlowMatrix, seed: Seed) -> Callable[[FlowMatrix], ScoreVector]:
    from sklearn.ensemble import IsolationForest

    settings = study_config().baselines.celest
    forest = IsolationForest(
        n_estimators=settings.trees,
        max_samples=min(settings.sample_limit, len(observed)),
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(observed)

    def score(flows: FlowMatrix) -> ScoreVector:
        return -forest.score_samples(flows)

    return score


@dataclass(frozen=True, slots=True)
class LabelSources:
    bootstrap: Verdicts
    benign_by_site: tuple[FlowMatrix, ...]
    known_by_family: tuple[FlowMatrix, ...]
    novel_by_family: tuple[FlowMatrix, ...]


def pool_labels(
    sources: LabelSources, budget: FlowCount, generator: np.random.Generator
) -> Verdicts:
    settings = study_config().baselines.centralized
    novel = _draw_malicious(sources.novel_by_family, settings.novel_share, budget, generator)
    known = _draw_malicious(sources.known_by_family, settings.known_share, budget, generator)
    malicious = len(novel) + len(known)
    benign = _draw_evenly(sources.benign_by_site, FlowCount(budget - malicious), generator)
    return sources.bootstrap.followed_by(
        Verdicts(
            flows=np.concatenate([benign, known, novel]),
            labels=np.arange(budget) >= len(benign),
            inclusion=np.ones(budget),
        )
    )


def _draw_malicious(
    families: Sequence[FlowMatrix], share: Share, budget: FlowCount, generator: np.random.Generator
) -> FlowMatrix:
    available = sum(len(flows) for flows in families)
    return _draw_evenly(families, FlowCount(min(round(share.of(budget)), available)), generator)


def _draw_evenly(
    groups: Sequence[FlowMatrix], count: FlowCount, generator: np.random.Generator
) -> FlowMatrix:
    pooled = np.concatenate(groups)
    turns = np.concatenate([generator.permutation(len(flows)) for flows in groups])
    order = np.lexsort((generator.random(len(turns)), turns))
    return pooled[np.resize(order, count)]


@step
def centralized_network(
    rows: Verdicts, queries: Sequence[FlowMatrix], seed: Seed
) -> tuple[ScoreVector, ...]:
    settings = study_config().baselines.centralized
    features = FeatureCount(np.size(rows.flows, axis=1))
    trained = train_batch(
        initial_weights(features, seed)[np.newaxis],
        [TrainingJob(verdicts=rows, seed=seed)],
        TrainingPlan(
            epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            proximity=Proximity(0),
            inclusion_power=Share(0),
        ),
    )
    scored = score_batch(np.repeat(trained, len(queries), axis=0), queries)
    return tuple(scores.logits for scores in scored)


@step
def centralized_trees(
    rows: Verdicts, queries: Sequence[FlowMatrix], seed: Seed
) -> tuple[ScoreVector, ...]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    settings = study_config().baselines.centralized
    trees = HistGradientBoostingClassifier(
        max_iter=settings.trees,
        learning_rate=settings.tree_learning_rate,
        early_stopping=False,
        random_state=seed,
    ).fit(rows.flows, rows.labels)
    return tuple(trees.decision_function(flows) for flows in queries)


@dataclass(frozen=True, slots=True)
class WindowView:
    scores: ScoreVector
    cells: CellVector
    hot: CellMask
    threshold: DetectionThreshold
    novelty: ScoreVector
    visits: CellCounts
    local: FlowScores | None
    shared_embeddings: EmbeddingMatrix
    anomaly: ScoreVector | None
    affinity: ScoreVector | None


@dataclass(frozen=True, slots=True)
class Selection:
    mask: SelectionMask
    inclusion: InclusionVector
    cell_rates: CellRates


@dataclass(frozen=True, slots=True)
class BudgetSplit:
    patrol: Share
    spread: Share
    rule: PursuitRule


@dataclass(frozen=True, slots=True)
class WindowSplit:
    pursued: SelectionMask
    patrolled_cells: CellVector
    exchange: Share
    quota: Quota
    budget: BudgetShare
    profile: CellRates


@step
def select_flows(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    if method is Method.STATIC_MODEL or quota == 0:
        return _treat_all_alike(view, Share(0))
    if method is Method.FULL_INSPECTION or quota >= len(view.scores):
        return _treat_all_alike(view, Share(1))
    samplers = {
        Method.NOVELTY_SAMPLING: _sample_novelty,
        Method.CONFORMAL_DEFERRAL: _defer_conformally,
        Method.SCORE_AND_RANDOM: _take_top_and_random,
    }
    if method in samplers:
        return samplers[method](view, quota, generator)
    if method in {Method.LOCAL_PATROL, Method.RANDOM_PATROL, Method.CELL_COVERAGE}:
        return _pursue_and_patrol(method, view, quota, generator)
    return _inspect_exactly(view, _ranked_rows(method, view, quota, generator))


def _ranked_rows(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> RowIndices:
    match method:
        case Method.LOGO:
            return spread_over_doubt(_local_view(method, view), view.scores, quota, generator)
        case Method.KAFAL:
            return _highest(_disagreement(view), quota)
        case Method.CELEST:
            return _celest_rows(view, quota)
        case Method.FEDMADS:
            return _fedmads_rows(view, quota)
        case Method.IFAL:
            return _ifal_rows(view, quota, generator)
        case Method.SCORE_RANKING:
            return _highest(view.scores, quota)
        case _:
            raise InvalidValueError(f"{method} has no rule for a single window")


def _treat_all_alike(view: WindowView, rate: Share) -> Selection:
    return Selection(
        mask=np.full(len(view.scores), rate == 1),
        inclusion=np.full(len(view.scores), rate, dtype=np.float64),
        cell_rates=np.full(len(view.hot), rate, dtype=np.float64),
    )


def _highest(priorities: ScoreVector, quota: Quota) -> RowIndices:
    return np.argsort(-priorities, kind="stable")[:quota]


def _mean_by_cell(view: WindowView, inclusion: InclusionVector, unseen_rate: Share) -> CellRates:
    flows = np.bincount(view.cells, minlength=len(view.hot))
    inspected = np.bincount(view.cells, weights=inclusion, minlength=len(view.hot))
    return np.where(flows > 0, inspected / np.maximum(flows, 1), unseen_rate)


def _inspect_exactly(view: WindowView, rows: RowIndices) -> Selection:
    mask = np.zeros(len(view.scores), dtype=np.bool_)
    mask[rows] = True
    inclusion = mask.astype(np.float64)
    return Selection(
        mask=mask, inclusion=inclusion, cell_rates=_mean_by_cell(view, inclusion, Share(0))
    )


def split_window(
    view: WindowView, quota: Quota, shares: BudgetSplit, generator: np.random.Generator
) -> WindowSplit:
    patrol_quota = Quota(round(shares.patrol * quota))
    pursued = select_pursuit(
        PursuitView(
            scores=view.scores,
            threshold=view.threshold,
            cells=view.cells,
            hot=view.hot,
            novelty=view.novelty,
            second_opinion=view.local,
            spread_share=shares.spread,
            rule=shares.rule,
            patrol_quota=patrol_quota,
            affinity=view.affinity,
        ),
        Quota(quota - patrol_quota),
        generator,
    )
    remaining = view.cells[~pursued]
    return WindowSplit(
        pursued=pursued,
        patrolled_cells=remaining,
        exchange=Share(shares.patrol * quota if not patrol_quota and len(remaining) else 0),
        quota=patrol_quota,
        budget=BudgetShare(patrol_quota / max(len(remaining), 1)),
        profile=cell_profile(remaining, CellCount(len(view.hot))),
    )


def _exchange_slot(split: WindowSplit, generator: np.random.Generator) -> Selection:
    candidates = np.flatnonzero(split.pursued)
    remaining = np.flatnonzero(~split.pursued)
    rate = split.exchange / len(remaining)
    inclusion = np.where(split.pursued, 1 - split.exchange / len(candidates), rate)
    chosen = split.pursued.copy()
    if generator.random() < split.exchange:
        chosen[generator.choice(candidates)] = False
        chosen[generator.choice(remaining)] = True
    return Selection(chosen, inclusion, np.full_like(split.profile, rate))


def patrol_window(
    split: WindowSplit, rates: CellRates, floor_share: Share, generator: np.random.Generator
) -> Selection:
    if split.exchange:
        return _exchange_slot(split, generator)
    inclusion = split.pursued.astype(np.float64)
    inclusion[~split.pursued] = exact_quota(
        rates[split.patrolled_cells], split.quota, Share(floor_share * split.budget)
    )
    return Selection(mask=draw_exact(inclusion, generator), inclusion=inclusion, cell_rates=rates)


def _pursue_and_patrol(
    method: Method, view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    settings = study_config()
    split = split_window(
        view,
        quota,
        BudgetSplit(settings.baselines.patrol_share, Share(0), PursuitRule.SHARED_MODEL),
        generator,
    )
    if method is Method.LOCAL_PATROL:
        rates = plan_alone(split.profile, split.budget)
        return patrol_window(split, rates, settings.patrol.floor_share, generator)
    weights = 1 / (1 + view.visits) if method is Method.CELL_COVERAGE else np.ones(len(view.hot))
    chosen = patrol_window(split, weights, settings.baselines.coverage_floor_share, generator)
    seen, first_flow = np.unique(weights[split.patrolled_cells], return_index=True)
    applied = chosen.inclusion[~split.pursued][first_flow]
    return Selection(chosen.mask, chosen.inclusion, np.interp(weights, seen, applied))


def _local_view(method: Method, view: WindowView) -> FlowScores:
    if view.local is None:
        raise InvalidValueError(f"{method} needs scores from the model trained at the site")
    return view.local


def _probability(scores: ScoreVector, floor: Share) -> ScoreVector:
    return np.clip(np.exp(-np.logaddexp(0, -scores)), floor, 1 - floor)


def _binary_entropy(probabilities: ScoreVector) -> ScoreVector:
    return -probabilities * np.log(probabilities) - (1 - probabilities) * np.log(1 - probabilities)


def _disagreement(view: WindowView) -> ScoreVector:
    settings = study_config().baselines.disagreement
    local = _probability(_local_view(Method.KAFAL, view).logits, settings.probability_floor)
    shared = _probability(view.scores, settings.probability_floor)
    divergence = local * np.log(local / shared) + (1 - local) * np.log((1 - local) / (1 - shared))
    return divergence + settings.entropy_weight * _binary_entropy(shared)


def _celest_rows(view: WindowView, quota: Quota) -> RowIndices:
    top_count = Quota(round(study_config().baselines.celest.global_share * quota))
    top_global = _highest(view.scores, top_count)
    selected = np.zeros(len(view.scores), dtype=np.bool_)
    selected[top_global] = True
    remaining = Quota(quota - np.count_nonzero(selected).item())
    if not remaining:
        return np.flatnonzero(selected)
    anomaly = view.novelty if view.anomaly is None else view.anomaly
    available = np.flatnonzero(~selected)
    selected[available[_highest(anomaly[available], remaining)]] = True
    return np.flatnonzero(selected)


def _softmax(matrix: ScoreVector) -> ScoreVector:
    settings = study_config().baselines.fedmads
    shifted = matrix - matrix.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    total = np.maximum(exps.sum(axis=1, keepdims=True), settings.sum_floor)
    return np.clip(exps / total, settings.embedding_floor, 1)


def _fedmads_rows(view: WindowView, quota: Quota) -> RowIndices:
    settings = study_config().baselines.fedmads
    local_view = _local_view(Method.FEDMADS, view)
    local_prob = _probability(local_view.logits, settings.probability_floor)
    shared_prob = _probability(view.scores, settings.probability_floor)
    cross_entropy = -local_prob * np.log(shared_prob) - (1 - local_prob) * np.log(1 - shared_prob)
    local_dist = _softmax(local_view.embeddings.astype(np.float64))
    shared_dist = _softmax(view.shared_embeddings.astype(np.float64))
    latent_kl = np.sum(local_dist * (np.log(local_dist) - np.log(shared_dist)), axis=1)
    return _highest(latent_kl + cross_entropy, quota)


def _ifal_rows(view: WindowView, quota: Quota, generator: np.random.Generator) -> RowIndices:
    settings = study_config().baselines.ifal
    local_view = _local_view(Method.IFAL, view)
    local_prob = _probability(local_view.logits, settings.probability_floor)
    shared_prob = _probability(view.scores, settings.probability_floor)
    midpoint = (local_prob + shared_prob) / 2
    js_divergence = (
        local_prob * np.log(local_prob / midpoint)
        + (1 - local_prob) * np.log((1 - local_prob) / (1 - midpoint))
        + shared_prob * np.log(shared_prob / midpoint)
        + (1 - shared_prob) * np.log((1 - shared_prob) / (1 - midpoint))
    ) / 2
    local_ent = _binary_entropy(local_prob)
    shared_ent = _binary_entropy(shared_prob)
    unit_ent = math.log(2)
    inter = js_divergence * (1 - settings.entropy_weight * (local_ent + shared_ent) / unit_ent)
    priority = robust_standing(inter) + robust_standing(shared_ent / unit_ent)
    clusters = cluster_points(local_view.embeddings.astype(np.float64), quota, generator)
    return cluster_order(clusters, -priority, quota)


def _sample_novelty(view: WindowView, quota: Quota, generator: np.random.Generator) -> Selection:
    settings = study_config().baselines.novelty
    suspicion = (
        settings.boundary_weight * robust_standing(-np.abs(view.scores - view.threshold))
        + settings.distance_weight * robust_standing(view.novelty)
        + settings.score_weight * robust_standing(view.scores)
    )
    floor = Share(study_config().patrol.floor_share * quota / len(view.scores))
    inclusion = exact_quota(1 / (1 + np.exp(-settings.steepness * suspicion)), quota, floor)
    return Selection(
        mask=draw_exact(inclusion, generator),
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, floor),
    )


def _deferral_rates(scores: ScoreVector, cutoffs: ScoreVector, floor: Share) -> InclusionVector:
    steepness = study_config().baselines.conformal_deferral.steepness
    return floor + (1 - floor) * np.exp(-np.logaddexp(0, steepness * (cutoffs - scores)))


def _defer_conformally(view: WindowView, quota: Quota, generator: np.random.Generator) -> Selection:
    settings = study_config().baselines.conformal_deferral
    budget = BudgetShare(quota / len(view.scores))
    floor = Share(study_config().patrol.floor_share * budget)
    seen = view.scores[: settings.calibration_flows]
    lowest, highest = seen.min() - settings.margin_below, seen.max() + settings.margin_above
    cutoffs = np.linspace(lowest, highest, settings.steps)
    expected = _deferral_rates(seen[:, None], cutoffs, floor).sum(axis=0)
    is_affordable = (expected + 1) / (len(seen) + 1) <= budget
    cutoff = np.append(cutoffs[is_affordable], highest)[:1]
    inclusion = _deferral_rates(view.scores, cutoff, floor)
    return Selection(
        mask=generator.random(len(inclusion)) < inclusion,
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, floor),
    )


def _take_top_and_random(
    view: WindowView, quota: Quota, generator: np.random.Generator
) -> Selection:
    top_quota = Quota(round(study_config().baselines.top_score_share * quota))
    random_rate = Share((quota - top_quota) / (len(view.scores) - top_quota))
    inclusion = np.full(len(view.scores), random_rate, dtype=np.float64)
    inclusion[_highest(view.scores, top_quota)] = 1
    return Selection(
        mask=draw_exact(inclusion, generator),
        inclusion=inclusion,
        cell_rates=_mean_by_cell(view, inclusion, random_rate),
    )
