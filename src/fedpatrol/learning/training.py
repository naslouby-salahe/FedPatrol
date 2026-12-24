import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import runtime_settings, study_config
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import activate
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BatchSize,
    DropoutScales,
    EpochCount,
    FlowCount,
    FlowMatrix,
    FrozenRecord,
    InclusionVector,
    InvalidValueError,
    ItemCount,
    LabelVector,
    LearningRate,
    ModelBatch,
    ModelWeights,
    Proximity,
    RowSchedule,
    RowWeights,
    Seed,
    Share,
    StepIndex,
    WeightSchedule,
)

if TYPE_CHECKING:
    from torch import Tensor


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
    flows: "Tensor"
    targets: "Tensor"
    anchors: "Tensor"
    anchor_strengths: "Tensor"
    schedule: "Tensor"
    weights: "Tensor"
    dropout_scales: "Tensor"
    active: tuple[ItemCount, ...]


@dataclass(frozen=True, slots=True)
class _OptimizerState:
    models: "Tensor"
    gradient_mean: "Tensor"
    gradient_variance: "Tensor"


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
    )


def _loss_gradient(models: "Tensor", batch: _JoinedWork, index: StepIndex) -> "Tensor":
    import torch
    from torch.nn.functional import softplus

    active = len(models)
    rows = batch.schedule[:active, index]
    leaves = models.detach().requires_grad_()
    logits = activate(leaves, batch.flows[rows], batch.dropout_scales[:active, index]).logits
    pull = batch.anchor_strengths[rows] * (logits - batch.anchors[rows]).square() / 2
    losses = softplus(logits) - batch.targets[rows] * logits + pull
    (gradient,) = torch.autograd.grad((batch.weights[:active, index] * losses).sum(), leaves)
    return gradient


def _descend(
    state: _OptimizerState, gradient: "Tensor", rate: LearningRate, index: StepIndex
) -> None:
    import torch

    settings = study_config().learning.optimizer
    norms = gradient.square().sum(dim=1, keepdim=True).sqrt()
    gradient = gradient * torch.clamp(settings.largest_gradient_norm / norms, max=1)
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


def train_on_verdicts(
    weights: ModelWeights, verdicts: Verdicts, plan: TrainingPlan, seed: Seed
) -> ModelWeights:
    return train_batch(weights[np.newaxis], [TrainingJob(verdicts, seed)], plan).reshape(-1)
