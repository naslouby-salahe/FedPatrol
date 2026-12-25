from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    EmbeddingMatrix,
    FeatureCount,
    FlowCount,
    FlowMatrix,
    InvalidValueError,
    LayerShape,
    LayerWidth,
    ModelBatch,
    ModelWeights,
    RowIndices,
    ScoreVector,
    Seed,
)

if TYPE_CHECKING:
    from torch import Tensor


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
