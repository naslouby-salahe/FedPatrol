from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import FlowScores, score_batch
from fedpatrol.learning.training import (
    TrainingPlan,
    TrainingRows,
    Workload,
    class_weights,
    fit_batch,
    schedule_weights,
    shuffled_schedule,
)
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    DesignMatrix,
    EmbeddingMatrix,
    FlowCount,
    FlowMatrix,
    InclusionVector,
    ItemCount,
    LearnerRule,
    ModelBatch,
    RowSchedule,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
)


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
