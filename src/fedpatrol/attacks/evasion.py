from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning.network import score_batch
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BlendVector,
    DetectionThreshold,
    FlowMatrix,
    ModelBatch,
    RowIndices,
    ScoreVector,
    SelectionMask,
)


@dataclass(frozen=True, slots=True)
class BlendingJob:
    flows: FlowMatrix
    benign: FlowMatrix
    threshold: DetectionThreshold
    generator: np.random.Generator
    local_threshold: DetectionThreshold | None


@dataclass(frozen=True, slots=True)
class BlendedFlows:
    flows: FlowMatrix
    evading: SelectionMask


@dataclass(frozen=True, slots=True)
class _Search:
    rows: RowIndices
    malicious: FlowMatrix
    partners: FlowMatrix
    too_little: BlendVector
    enough: BlendVector


def _targets(job: BlendingJob) -> tuple[DetectionThreshold, DetectionThreshold]:
    margin = study_config().attacks.boundary.margin
    shared = DetectionThreshold(job.threshold - margin)
    if job.local_threshold is None:
        return shared, shared
    return shared, DetectionThreshold(job.local_threshold - margin)


def _begin(job: BlendingJob, margins: ScoreVector) -> _Search:
    partners = job.benign[job.generator.integers(len(job.benign), size=len(job.flows))]
    rows = np.flatnonzero(margins >= 0)
    return _Search(
        rows=rows,
        malicious=job.flows[rows],
        partners=partners[rows],
        too_little=np.zeros(len(rows), dtype=np.float32),
        enough=np.full(len(rows), study_config().attacks.boundary.largest_blend, dtype=np.float32),
    )


def _middle(search: _Search) -> BlendVector:
    return ((search.too_little + search.enough) / 2).astype(np.float32)


def _blend(search: _Search, amount: BlendVector) -> FlowMatrix:
    share = amount[:, None]
    return ((1 - share) * search.malicious + share * search.partners).astype(np.float32)


def _narrow(search: _Search, margins: ScoreVector, middle: BlendVector) -> _Search:
    if not len(search.rows):
        return search
    detected = margins >= 0
    return replace(
        search,
        too_little=np.where(detected, middle, search.too_little),
        enough=np.where(detected, search.enough, middle),
    )


def _finish(job: BlendingJob, search: _Search, margins: ScoreVector) -> BlendedFlows:
    flows = job.flows.copy()
    if len(search.rows):
        flows[search.rows] = _blend(search, search.enough)
    evading = np.ones(len(flows), dtype=np.bool_)
    if len(search.rows):
        evading[search.rows] = margins < 0
    return BlendedFlows(flows=flows, evading=evading)


def _score_active(
    models: Sequence[ModelBatch],
    flows: Sequence[FlowMatrix],
    targets: Sequence[tuple[DetectionThreshold, DetectionThreshold]],
) -> list[ScoreVector]:
    active = [index for index, matrix in enumerate(flows) if len(matrix)]
    margins: list[ScoreVector] = [np.empty(0, dtype=np.float64)] * len(flows)
    if not active:
        return margins
    sub_models = [batch[active] for batch in models]
    sub_flows = [flows[index] for index in active]
    by_model = [[scores.logits for scores in score_batch(batch, sub_flows)] for batch in sub_models]
    for offset, index in enumerate(active):
        pair = targets[index]
        shifted = [by_model[slot][offset] - pair[min(slot, 1)] for slot in range(len(models))]
        margins[index] = np.maximum.reduce(shifted)
    return margins


def _refine(
    models: Sequence[ModelBatch],
    searches: list[_Search],
    targets: Sequence[tuple[DetectionThreshold, DetectionThreshold]],
) -> list[_Search]:
    if not any(len(search.rows) for search in searches):
        return searches
    for _ in range(study_config().attacks.boundary.search_steps):
        middles = [_middle(search) for search in searches]
        blends = [_blend(search, middle) for search, middle in zip(searches, middles, strict=True)]
        current = _score_active(models, blends, targets)
        searches = [
            _narrow(search, margins, middle)
            for search, margins, middle in zip(searches, current, middles, strict=True)
        ]
    return searches


@step
def hug_boundary(
    models: Sequence[ModelBatch], jobs: Sequence[BlendingJob]
) -> tuple[BlendedFlows, ...]:
    targets = [_targets(job) for job in jobs]
    starting = _score_active(models, [job.flows for job in jobs], targets)
    searches = _refine(
        models,
        [_begin(job, margins) for job, margins in zip(jobs, starting, strict=True)],
        targets,
    )
    final = _score_active(models, [_blend(search, search.enough) for search in searches], targets)
    return tuple(
        _finish(job, search, margins)
        for job, search, margins in zip(jobs, searches, final, strict=True)
    )
