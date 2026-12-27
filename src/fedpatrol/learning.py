from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import dataclass
from functools import cache
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import (
    runtime_settings,
    study_config,
)
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BatchSize,
    CalibrationRule,
    DesignMatrix,
    DetectionThreshold,
    DropoutScales,
    EmbeddingMatrix,
    EpochCount,
    FalsePositiveRate,
    FeatureCount,
    FlowCount,
    FlowCounts,
    FlowMatrix,
    FrozenRecord,
    InclusionVector,
    InvalidValueError,
    ItemCount,
    LabelVector,
    LayerShape,
    LayerWidth,
    LearnerRule,
    LearningRate,
    ModelBatch,
    ModelWeights,
    Proximity,
    RowIndices,
    RowSchedule,
    RowWeights,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
    SiteCount,
    SiteIndex,
    SiteVector,
    StepIndex,
    WeightSchedule,
)

if TYPE_CHECKING:
    from torch import Tensor


def average_models(models: Sequence[ModelWeights], sizes: Sequence[FlowCount]) -> ModelWeights:
    if not sum(sizes):
        raise InvalidValueError("Averaging models needs at least one flow")
    stacked = np.stack(models).astype(np.float64)
    return np.average(stacked, axis=0, weights=sizes).astype(np.float32)


def _clipped(changes: ModelBatch) -> ModelBatch:
    settings = study_config().learning.aggregation
    if len(changes) < settings.fewest_to_clip:
        return changes
    norms = np.linalg.norm(changes.astype(np.float64), axis=1)
    limit = max(settings.clip_multiplier * np.median(norms), settings.smallest_norm_limit)
    scale = limit / np.maximum(norms, limit)
    return (changes * scale[:, np.newaxis]).astype(np.float32)


def aggregate(
    current: ModelWeights,
    updates: Sequence[ModelWeights],
    sizes: Sequence[FlowCount],
    trim: Share,
) -> ModelWeights:
    if not updates:
        return current.copy()
    count = len(updates)
    changes = _clipped(np.stack(updates) - current)
    dropped = min(math.floor(trim * count), (count - 1) // 2)
    if not dropped or count < study_config().learning.aggregation.fewest_to_trim:
        return current + average_models(tuple(changes), sizes)
    middle = np.sort(changes, axis=0)[dropped : count - dropped]
    return current + middle.mean(axis=0, dtype=np.float64).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Verdicts:
    flows: FlowMatrix
    labels: LabelVector
    inclusion: InclusionVector

    def __len__(self) -> FlowCount:
        return FlowCount(len(self.labels))

    def rows(self, chosen: RowIndices | SelectionMask) -> Verdicts:
        return Verdicts(self.flows[chosen], self.labels[chosen], self.inclusion[chosen])

    def followed_by(self, later: Verdicts) -> Verdicts:
        if not len(self):
            return later
        return Verdicts(
            np.concatenate([self.flows, later.flows]),
            np.concatenate([self.labels, later.labels]),
            np.concatenate([self.inclusion, later.inclusion]),
        )


class VerdictBuffer:
    def __init__(self, seed: Seed) -> None:
        empty = Verdicts(np.empty((0, 0), np.float32), np.empty(0, np.bool_), np.empty(0))
        self._generator: np.random.Generator = np.random.default_rng(seed)
        self._malicious: Verdicts = empty
        self._benign: Verdicts = empty

    def add(self, verdicts: Verdicts) -> None:
        if not len(verdicts):
            return
        capacity = study_config().learning.verdicts.capacity
        malicious = self._malicious.followed_by(verdicts.rows(verdicts.labels))
        self._malicious = malicious.rows(np.arange(len(malicious))[-(capacity // 2) :])
        self._benign = self._thinned(self._benign.followed_by(verdicts.rows(~verdicts.labels)))

    def _thinned(self, benign: Verdicts) -> Verdicts:
        capacity = study_config().learning.verdicts.capacity
        allowed = capacity - capacity // 2
        if len(benign) <= allowed:
            return benign
        recent = allowed // 2
        older = len(benign) - recent
        sampled = self._generator.choice(older, size=allowed - recent, replace=False)
        return benign.rows(np.concatenate([sampled, np.arange(older, len(benign))]))

    def contents(self) -> Verdicts:
        return self._benign.followed_by(self._malicious)

    def __len__(self) -> FlowCount:
        return FlowCount(len(self._benign) + len(self._malicious))


@dataclass(frozen=True, slots=True)
class FlowScores:
    logits: ScoreVector
    embeddings: EmbeddingMatrix


@dataclass(frozen=True, slots=True)
class Activations:
    logits: Tensor
    embeddings: Tensor


@cache
def _layer_layout(
    features: FeatureCount, hidden: LayerWidth, embedding: LayerWidth
) -> tuple[tuple[LayerShape, ...], tuple[LayerWidth, ...]]:
    single = LayerWidth(1)
    shapes: tuple[LayerShape, ...] = (
        (hidden, LayerWidth(features)),
        *[(single, hidden)] * (1 + 2),
        (embedding, hidden),
        *[(single, embedding)] * (1 + 2),
        (single, embedding),
        (single, single),
    )
    sizes = tuple(LayerWidth(math.prod(shape)) for shape in shapes)
    return shapes, sizes


def initial_weights(features: FeatureCount, seed: Seed) -> ModelWeights:
    import torch

    generator = torch.Generator().manual_seed(seed)

    def linear(inputs: LayerWidth, outputs: LayerWidth) -> tuple[Tensor, Tensor]:
        bound = 1 / math.sqrt(inputs)
        weights = torch.empty(outputs, inputs).uniform_(-bound, bound, generator=generator)
        bias = torch.empty(outputs).uniform_(-bound, bound, generator=generator)
        return weights.flatten(), bias

    network = study_config().learning.network
    hidden, embedding = network.hidden_width, network.embedding_width
    parts = (
        *linear(LayerWidth(features), hidden),
        *(torch.ones(hidden), torch.zeros(hidden)),
        *linear(hidden, embedding),
        *(torch.ones(embedding), torch.zeros(embedding)),
        *linear(embedding, LayerWidth(1)),
    )
    return torch.cat(parts).numpy()


def activate(models: Tensor, flows: Tensor, dropout_scales: Tensor | None) -> Activations:
    import torch
    from torch.nn import functional

    network = study_config().learning.network
    shapes, sizes = _layer_layout(
        FeatureCount(flows.shape[-1]), network.hidden_width, network.embedding_width
    )
    pieces = models.split_with_sizes(list(sizes), dim=1)
    (
        first_weights,
        first_bias,
        first_gain,
        first_shift,
        second_weights,
        second_bias,
        second_gain,
        second_shift,
        output_weights,
        output_bias,
    ) = (piece.view(-1, *shape) for piece, shape in zip(pieces, shapes, strict=True))
    hidden = torch.baddbmm(first_bias, flows, first_weights.mT)
    hidden = functional.layer_norm(hidden, (network.hidden_width,)) * first_gain + first_shift
    hidden = functional.silu(hidden)
    if dropout_scales is not None:
        hidden = hidden * dropout_scales
    embedded = torch.baddbmm(second_bias, hidden, second_weights.mT)
    embedded = functional.layer_norm(embedded, (network.embedding_width,))
    embedded = functional.silu(embedded * second_gain + second_shift)
    logits = torch.baddbmm(output_bias, embedded, output_weights.mT).squeeze(-1)
    return Activations(logits, embedded)


def _empty_scores() -> FlowScores:
    width = study_config().learning.network.embedding_width
    return FlowScores(
        logits=np.empty(0, dtype=np.float64),
        embeddings=np.empty((0, width), dtype=np.float32),
    )


def _score_equal_length(models: ModelBatch, flows: Sequence[FlowMatrix]) -> tuple[FlowScores, ...]:
    import torch

    with torch.inference_mode():
        result = activate(torch.as_tensor(models), torch.as_tensor(np.stack(flows)), None)
        return tuple(
            FlowScores(
                logits=result.logits[row].numpy().astype(np.float64),
                embeddings=result.embeddings[row].numpy(),
            )
            for row in range(len(flows))
        )


@step
def score_batch(models: ModelBatch, flows: Sequence[FlowMatrix]) -> tuple[FlowScores, ...]:
    if len(models) != len(flows):
        raise InvalidValueError(f"{len(models)} models cannot score {len(flows)} sets of flows")
    if not flows:
        return ()
    import torch

    torch.set_num_threads(1)
    groups: dict[FlowCount, list[RowIndices]] = defaultdict(list)
    for index, matrix in enumerate(flows):
        groups[FlowCount(len(matrix))].append(np.array([index], dtype=np.int64))
    results: list[FlowScores] = [_empty_scores()] * len(flows)
    for length, indices in groups.items():
        positions = [item.item() for item in indices]
        if length == 0:
            continue
        scored = _score_equal_length(models[positions], [flows[pos] for pos in positions])
        for pos, entry in zip(positions, scored, strict=True):
            results[pos] = entry
    return tuple(results)


@dataclass(frozen=True, slots=True)
class RoundFeedback:
    alerted: SelectionMask
    inspected: SelectionMask
    inclusion: InclusionVector
    reported: LabelVector


def just_above(threshold: DetectionThreshold) -> DetectionThreshold:
    return DetectionThreshold(math.nextafter(threshold, math.inf))


def conformal_threshold(scores: ScoreVector, rate: FalsePositiveRate) -> DetectionThreshold:
    count = len(scores)
    if not count:
        raise InvalidValueError("A detection threshold needs benign calibration scores")
    level = min(math.ceil((1 - rate) * (count + 1)) / count, 1)
    return just_above(DetectionThreshold(np.quantile(scores, level)))


def novelty_distance(embeddings: EmbeddingMatrix, reference: EmbeddingMatrix) -> ScoreVector:
    settings = study_config().learning.novelty
    if len(reference) < settings.fewest_reference_flows:
        return np.zeros(len(embeddings))
    known = reference.astype(np.float64)
    spread = known.var(axis=0)
    floor = max(settings.variance_floor_share * np.median(spread), settings.variance_floor)
    squared = np.square(embeddings - known.mean(axis=0)) / (spread + floor)
    return np.sqrt(squared.mean(axis=1))


class DeploymentCalibration:
    def __init__(self, rule: CalibrationRule, sites: SiteCount) -> None:
        self._rule: CalibrationRule = (
            CalibrationRule.CURVED if rule is CalibrationRule.ONLINE_CURVED else rule
        )
        self._numerator: SiteVector = np.zeros(sites, dtype=np.float64)
        self._denominator: SiteVector = np.zeros(sites, dtype=np.float64)
        self._rounds: FlowCounts = np.zeros(sites, dtype=np.int64)

    def update(self, site: SiteIndex, feedback: RoundFeedback) -> None:
        flows = len(feedback.alerted)
        if self._rule is CalibrationRule.FIXED or not flows:
            return
        settings = study_config().detection
        positives = feedback.inspected & feedback.reported
        weights = 1 / np.maximum(feedback.inclusion[positives], settings.propensity_floor)
        alerted_positives = np.sum(weights * feedback.alerted[positives])
        self._numerator[site] += (np.count_nonzero(feedback.alerted) - alerted_positives) / flows
        self._denominator[site] += 1 - np.sum(weights) / flows
        self._rounds[site] += 1

    def target_rates(self) -> tuple[FalsePositiveRate, ...]:
        return self.rates_for(self._rule)

    def rates_for(self, rule: CalibrationRule) -> tuple[FalsePositiveRate, ...]:
        settings = study_config().detection
        target = settings.false_positive_rate
        if rule is CalibrationRule.FIXED:
            return tuple(target for _ in range(len(self._rounds)))
        counts = np.maximum(self._rounds, 1)
        observed = self._numerator / counts
        benign = np.maximum(self._denominator / counts, settings.denominator_floor)
        estimated = np.clip(observed / benign, 0, 1)
        error = estimated - target
        curved = rule in {CalibrationRule.CURVED, CalibrationRule.ONLINE_CURVED}
        if curved or rule is CalibrationRule.ASYMMETRIC:
            error = error + np.maximum(error, 0)
        adjusted = target - settings.calibration_step * error
        clamped = np.clip(adjusted, settings.smallest_target_rate, settings.largest_target_rate)
        if curved and target > 0:
            correction = settings.curvature * np.square(np.maximum(target - clamped, 0)) / target
            clamped = np.maximum(settings.smallest_target_rate, clamped - correction)
        rates: SiteVector = np.where(self._rounds > 0, clamped, np.float64(target))
        return tuple(FalsePositiveRate(np.mean(rates[[site]])) for site in range(len(self._rounds)))


class TrainingPlan(FrozenRecord):
    epochs: EpochCount
    learning_rate: LearningRate
    proximity: Proximity
    inclusion_power: Share


@dataclass(frozen=True, slots=True)
class TrainingJob:
    verdicts: Verdicts
    seed: Seed


@dataclass(frozen=True, slots=True)
class TrainingRows:
    flows: FlowMatrix
    targets: RowWeights
    anchors: RowWeights
    anchor_strengths: RowWeights


@dataclass(frozen=True, slots=True)
class Workload:
    rows: TrainingRows
    schedule: RowSchedule
    weights: WeightSchedule
    seed: Seed


@dataclass(frozen=True, slots=True)
class _JoinedWork:
    flows: Tensor
    targets: Tensor
    anchors: Tensor
    anchor_strengths: Tensor
    schedule: Tensor
    weights: Tensor
    dropout_scales: Tensor
    active: tuple[ItemCount, ...]
    softplus: Callable[[Tensor], Tensor]
    autograd_grad: Callable[[Tensor, Tensor], tuple[Tensor, ...]]


@dataclass(frozen=True, slots=True)
class _OptimizerState:
    models: Tensor
    gradient_mean: Tensor
    gradient_variance: Tensor


def shuffled_schedule(
    count: FlowCount, size: BatchSize, epochs: EpochCount, generator: np.random.Generator
) -> RowSchedule:
    orders = np.full((epochs, math.ceil(count / size) * size), -1)
    for order in orders:
        order[:count] = generator.permutation(count)
    return orders.reshape(-1, size)


def schedule_weights(schedule: RowSchedule, weights: RowWeights) -> WeightSchedule:
    present = schedule >= 0
    chosen = np.where(present, weights[schedule], 0)
    return (chosen / np.maximum(present.sum(axis=1, keepdims=True), 1)).astype(np.float32)


def class_weights(labels: LabelVector) -> RowWeights:
    malicious = np.count_nonzero(labels)
    ratio = max(len(labels) - malicious, 1) / max(malicious, 1)
    largest = study_config().learning.verdicts.largest_class_weight
    return np.where(labels, min(math.sqrt(ratio), largest), 1).astype(np.float32)


def _inclusion_weights(inclusion: InclusionVector, power: Share) -> RowWeights:
    settings = study_config().learning.verdicts
    raw = np.maximum(inclusion, settings.smallest_inclusion) ** -power
    limited = np.clip(raw, settings.smallest_inclusion_weight, settings.largest_inclusion_weight)
    return (limited / limited.mean()).astype(np.float32)


def _dropout_scales(load: Workload) -> DropoutScales:
    network = study_config().learning.network
    (generator,) = np.random.default_rng(load.seed).spawn(1)
    draws = generator.random((*load.schedule.shape, network.hidden_width), dtype=np.float32)
    kept = draws >= network.dropout
    return kept.astype(np.float32) / np.float32(1 - network.dropout)


def _joined(loads: Sequence[Workload]) -> _JoinedWork:
    import torch
    from torch.nn.functional import softplus

    steps = [len(load.schedule) for load in loads]
    longest = next(iter(loads)).schedule
    schedule = np.zeros((len(loads), *longest.shape), dtype=np.int64)
    weights = np.zeros(schedule.shape, dtype=np.float32)
    hidden_width = study_config().learning.network.hidden_width
    scales = np.zeros((*schedule.shape, hidden_width), dtype=np.float32)
    offset = 0
    for index, load in enumerate(loads):
        used = slice(len(load.schedule))
        schedule[index, used] = np.maximum(load.schedule, 0) + offset
        weights[index, used] = load.weights
        scales[index, used] = _dropout_scales(load)
        offset += len(load.rows.flows)
    rows = [load.rows for load in loads]
    return _JoinedWork(
        flows=torch.as_tensor(np.concatenate([each.flows for each in rows])),
        targets=torch.as_tensor(np.concatenate([each.targets for each in rows])),
        anchors=torch.as_tensor(np.concatenate([each.anchors for each in rows])),
        anchor_strengths=torch.as_tensor(np.concatenate([each.anchor_strengths for each in rows])),
        schedule=torch.as_tensor(schedule),
        weights=torch.as_tensor(weights),
        dropout_scales=torch.as_tensor(scales),
        active=tuple(
            ItemCount(sum(count > taken for count in steps)) for taken in range(len(longest))
        ),
        softplus=softplus,
        autograd_grad=torch.autograd.grad,
    )


def _loss_gradient(models: Tensor, batch: _JoinedWork, index: StepIndex) -> Tensor:
    active = len(models)
    rows = batch.schedule[:active, index]
    leaves = models.detach().requires_grad_()
    logits = activate(leaves, batch.flows[rows], batch.dropout_scales[:active, index]).logits
    pull = batch.anchor_strengths[rows] * (logits - batch.anchors[rows]).square() / 2
    losses = batch.softplus(logits) - batch.targets[rows] * logits + pull
    (gradient,) = batch.autograd_grad((batch.weights[:active, index] * losses).sum(), leaves)
    return gradient


def _descend(
    state: _OptimizerState, gradient: Tensor, rate: LearningRate, index: StepIndex
) -> None:
    settings = study_config().learning.optimizer
    norms = gradient.square().sum(dim=1, keepdim=True).sqrt()
    gradient = gradient * (settings.largest_gradient_norm / norms).clamp(max=1)
    active, taken = len(gradient), index + 1
    models = state.models[:active]
    mean = state.gradient_mean[:active]
    variance = state.gradient_variance[:active]
    mean.lerp_(gradient, 1 - settings.gradient_memory)
    variance.mul_(settings.variance_memory)
    variance.addcmul_(gradient, gradient, value=1 - settings.variance_memory)
    spread = variance.sqrt() / math.sqrt(1 - settings.variance_memory**taken)
    models.mul_(1 - rate * settings.weight_decay)
    correction = 1 - settings.gradient_memory**taken
    models.addcdiv_(mean, spread.add_(settings.stability), value=-rate / correction)


def _fit_together(models: ModelBatch, loads: Sequence[Workload], plan: TrainingPlan) -> ModelBatch:
    import torch

    torch.set_num_threads(1)
    batch = _joined(loads)
    start = torch.as_tensor(models)
    state = _OptimizerState(start.clone(), torch.zeros_like(start), torch.zeros_like(start))
    for index, active in enumerate(batch.active):
        current = state.models[:active]
        gradient = _loss_gradient(current, batch, StepIndex(index))
        if plan.proximity:
            gradient = gradient + plan.proximity * (current - start[:active])
        _descend(state, gradient, plan.learning_rate, StepIndex(index))
    return state.models.numpy()


def fit_batch(models: ModelBatch, loads: Sequence[Workload], plan: TrainingPlan) -> ModelBatch:
    fitted = models.copy()
    longest_first = sorted(range(len(loads)), key=lambda row: -len(loads[row].schedule))
    for chosen in batched(longest_first, runtime_settings().models_per_batch):
        rows = list(chosen)
        fitted[rows] = _fit_together(models[rows], [loads[row] for row in rows], plan)
    return fitted


def _verdict_workload(job: TrainingJob, plan: TrainingPlan) -> Workload:
    verdicts = job.verdicts
    unanchored = np.zeros(len(verdicts), dtype=np.float32)
    rows = TrainingRows(verdicts.flows, verdicts.labels.astype(np.float32), unanchored, unanchored)
    schedule = shuffled_schedule(
        FlowCount(len(verdicts)),
        study_config().learning.verdicts.batch_size,
        plan.epochs,
        np.random.default_rng(job.seed),
    )
    weights = class_weights(verdicts.labels)
    if plan.inclusion_power:
        weights = weights * _inclusion_weights(verdicts.inclusion, plan.inclusion_power)
    return Workload(rows, schedule, schedule_weights(schedule, weights), job.seed)


@step
def train_batch(models: ModelBatch, jobs: Sequence[TrainingJob], plan: TrainingPlan) -> ModelBatch:
    if len(models) != len(jobs):
        raise InvalidValueError(f"{len(models)} models cannot take {len(jobs)} training jobs")
    fewest = study_config().learning.verdicts.fewest_to_train
    ready = [index for index, job in enumerate(jobs) if len(job.verdicts) >= fewest]
    trained = models.copy()
    if ready:
        loads = [_verdict_workload(jobs[index], plan) for index in ready]
        trained[ready] = fit_batch(models[ready], loads, plan)
    return trained


@dataclass(frozen=True, slots=True)
class ProximalJob:
    window: FlowMatrix
    inspected: SelectionMask
    verdicts: Verdicts
    memory: Verdicts
    imputer_weight: Share
    seed: Seed


@dataclass(frozen=True, slots=True)
class ProximalUpdate:
    models: ModelBatch
    imputer_weights: tuple[Share, ...]


@dataclass(frozen=True, slots=True)
class _WindowView:
    scores: FlowScores
    expected: ScoreVector


def impute_labels(window: FlowScores, memory: FlowScores, verdicts: Verdicts) -> ScoreVector:
    from scipy.special import expit

    settings = study_config().learning.proximal.imputer
    malicious = np.count_nonzero(verdicts.labels)
    rarest = min(malicious, len(verdicts) - malicious)
    if len(verdicts) < settings.fewest_verdicts or rarest < settings.fewest_per_class:
        return expit(window.logits)
    design = _score_design if len(verdicts) < settings.fewest_for_embeddings else _embedding_design
    correction = _fit_correction(design(memory), memory, verdicts)
    return expit(window.logits + design(window) @ correction)


def _score_design(scores: FlowScores) -> DesignMatrix:
    return np.column_stack([scores.logits, np.ones(len(scores.logits))])


def _embedding_design(scores: FlowScores) -> DesignMatrix:
    embeddings = scores.embeddings.astype(np.float64)
    return np.column_stack([embeddings, np.ones(len(embeddings))])


def _fit_correction(design: DesignMatrix, memory: FlowScores, verdicts: Verdicts) -> ScoreVector:
    from scipy.special import expit

    settings = study_config().learning.proximal.imputer
    inverse = 1 / np.maximum(verdicts.inclusion, settings.smallest_inclusion)
    limited: InclusionVector = np.minimum(inverse, settings.largest_weight)
    weights = limited / limited.sum()
    penalty = settings.penalty * np.eye(len(design.T))
    correction: ScoreVector = np.zeros(len(penalty))
    for _ in range(settings.steps):
        expected = expit(memory.logits + design @ correction)
        slope: ScoreVector = (
            design.T @ (weights * (expected - verdicts.labels)) + penalty @ correction
        )
        curvature: DesignMatrix = (
            design.T * (weights * expected * (1 - expected))
        ) @ design + penalty
        change: ScoreVector = np.linalg.solve(curvature, slope)
        correction = correction - change
        if np.linalg.norm(change) < settings.tolerance:
            break
    return correction


def pseudo_labels(job: ProximalJob, expected: ScoreVector) -> ScoreVector:
    smallest = study_config().learning.verdicts.smallest_inclusion
    labels = job.imputer_weight * expected
    residuals = job.verdicts.labels - labels[job.inspected]
    labels[job.inspected] += residuals / np.maximum(job.verdicts.inclusion, smallest)
    return labels


def updated_imputer_weight(
    job: ProximalJob, embeddings: EmbeddingMatrix, expected: ScoreVector
) -> Share:
    settings = study_config().learning.proximal.imputer
    count = len(job.verdicts)
    if count < settings.fewest_inspected:
        return job.imputer_weight
    smallest = study_config().learning.verdicts.smallest_inclusion
    inclusion = np.maximum(job.verdicts.inclusion, smallest)
    seen = expected[job.inspected]
    gradient_size = np.square(embeddings[job.inspected]).sum(axis=1, dtype=np.float64) + 1
    variance = (1 - inclusion) / np.square(inclusion) * gradient_size
    total = np.sum(variance * np.square(seen))
    if not total:
        best = Share(0)
    else:
        prior = settings.prior_flows * total / count
        agreement = np.sum(variance * job.verdicts.labels * seen)
        best = Share(np.clip((agreement + prior) / (total + prior), 0, 1))
    kept = (1 - settings.update_share) * job.imputer_weight
    return Share(kept + settings.update_share * best)


def _replay_schedule(
    count: FlowCount, steps: ItemCount, generator: np.random.Generator
) -> RowSchedule:
    settings = study_config().learning.proximal
    schedule = np.full((steps, settings.replay_batch_size), -1)
    if count >= settings.fewest_to_replay:
        drawn = min(count, settings.replay_batch_size)
        schedule[:, :drawn] = generator.integers(count, size=(steps, drawn))
    return schedule


def _window_rows(job: ProximalJob, view: _WindowView) -> TrainingRows:
    strength = study_config().learning.proximal.anchor_strength
    return TrainingRows(
        flows=job.window,
        targets=pseudo_labels(job, view.expected).astype(np.float32),
        anchors=view.scores.logits.astype(np.float32),
        anchor_strengths=np.full(len(job.window), strength, dtype=np.float32),
    )


def _with_replay(load: Workload, memory: Verdicts, generator: np.random.Generator) -> Workload:
    count = FlowCount(len(memory))
    replayed = _replay_schedule(count, ItemCount(len(load.schedule)), generator)
    if not np.any(replayed >= 0):
        padding = np.zeros(replayed.shape, dtype=np.float32)
        schedule = np.hstack([load.schedule, replayed])
        return Workload(load.rows, schedule, np.hstack([load.weights, padding]), load.seed)
    share = study_config().learning.proximal.replay_share
    unanchored = np.zeros(count, dtype=np.float32)
    rows = TrainingRows(
        flows=np.concatenate([load.rows.flows, memory.flows]),
        targets=np.concatenate([load.rows.targets, memory.labels.astype(np.float32)]),
        anchors=np.concatenate([load.rows.anchors, unanchored]),
        anchor_strengths=np.concatenate([load.rows.anchor_strengths, unanchored]),
    )
    replay_weights = schedule_weights(replayed, class_weights(memory.labels))
    shifted = np.where(replayed >= 0, replayed + len(load.rows.flows), -1)
    weights = np.hstack([(1 - share) * load.weights, share * replay_weights])
    schedule = np.hstack([load.schedule, shifted])
    return Workload(rows, schedule, weights.astype(np.float32), load.seed)


def _window_views(models: ModelBatch, jobs: Sequence[ProximalJob]) -> list[_WindowView]:
    windows = score_batch(models, [job.window for job in jobs])
    memories = score_batch(models, [job.memory.flows for job in jobs])
    return [
        _WindowView(window, impute_labels(window, memory, job.memory))
        for window, memory, job in zip(windows, memories, jobs, strict=True)
    ]


@step
def train_proximal(
    models: ModelBatch, jobs: Sequence[ProximalJob], plan: TrainingPlan, rule: LearnerRule
) -> ProximalUpdate:
    size = study_config().learning.proximal.batch_size
    views = _window_views(models, jobs)
    loads: list[Workload] = []
    for job, view in zip(jobs, views, strict=True):
        generator = np.random.default_rng(job.seed)
        schedule = shuffled_schedule(FlowCount(len(job.window)), size, plan.epochs, generator)
        weights = schedule_weights(schedule, np.ones(len(job.window), dtype=np.float32))
        load = Workload(_window_rows(job, view), schedule, weights, job.seed)
        if rule is LearnerRule.PROXIMAL_REPLAY:
            load = _with_replay(load, job.memory, generator)
        loads.append(load)
    return ProximalUpdate(
        models=fit_batch(models, loads, plan),
        imputer_weights=tuple(
            updated_imputer_weight(job, view.scores.embeddings, view.expected)
            for job, view in zip(jobs, views, strict=True)
        ),
    )
