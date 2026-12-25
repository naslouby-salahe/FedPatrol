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


def _target(job: BlendingJob) -> DetectionThreshold:
    return DetectionThreshold(job.threshold - study_config().attacks.boundary.margin)


def _begin(job: BlendingJob, logits: ScoreVector) -> _Search:
    partners = job.benign[job.generator.integers(len(job.benign), size=len(job.flows))]
    rows = np.flatnonzero(logits >= _target(job))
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


def _narrow(search: _Search, logits: ScoreVector, target: DetectionThreshold) -> _Search:
    middle = _middle(search)
    detected = logits >= target
    return replace(
        search,
        too_little=np.where(detected, middle, search.too_little),
        enough=np.where(detected, search.enough, middle),
    )


def _finish(job: BlendingJob, search: _Search, logits: ScoreVector) -> BlendedFlows:
    flows = job.flows.copy()
    flows[search.rows] = _blend(search, search.enough)
    evading = np.ones(len(flows), dtype=np.bool_)
    evading[search.rows] = logits < _target(job)
    return BlendedFlows(flows=flows, evading=evading)


def _most_suspicious_scores(
    models: Sequence[ModelBatch], flows: Sequence[FlowMatrix]
) -> list[ScoreVector]:
    by_model = [[scores.logits for scores in score_batch(batch, flows)] for batch in models]
    return [np.maximum.reduce(logits) for logits in zip(*by_model, strict=True)]


@step
def hug_boundary(
    models: Sequence[ModelBatch], jobs: Sequence[BlendingJob]
) -> tuple[BlendedFlows, ...]:
    starting = _most_suspicious_scores(models, [job.flows for job in jobs])
    searches = [_begin(job, logits) for job, logits in zip(jobs, starting, strict=True)]
    for _ in range(study_config().attacks.boundary.search_steps):
        middle = _most_suspicious_scores(
            models, [_blend(search, _middle(search)) for search in searches]
        )
        searches = [
            _narrow(search, logits, _target(job))
            for job, search, logits in zip(jobs, searches, middle, strict=True)
        ]
    final = _most_suspicious_scores(models, [_blend(search, search.enough) for search in searches])
    return tuple(
        _finish(job, search, logits)
        for job, search, logits in zip(jobs, searches, final, strict=True)
    )
