import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    EmbeddingMatrix,
    FeatureCount,
    FlowMatrix,
    InvalidValueError,
    ItemCount,
    LayerShape,
    LayerWidth,
    ModelBatch,
    ModelWeights,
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
    logits: "Tensor"
    embeddings: "Tensor"


def _layer_shapes(features: FeatureCount) -> tuple[LayerShape, ...]:
    network = study_config().learning.network
    hidden, embedding, single = network.hidden_width, network.embedding_width, LayerWidth(1)
    return (
        (hidden, LayerWidth(features)),
        *[(single, hidden)] * (1 + 2),
        (embedding, hidden),
        *[(single, embedding)] * (1 + 2),
        (single, embedding),
        (single, single),
    )


def parameter_count(features: FeatureCount) -> ItemCount:
    return ItemCount(sum(math.prod(shape) for shape in _layer_shapes(features)))


def initial_weights(features: FeatureCount, seed: Seed) -> ModelWeights:
    import torch

    generator = torch.Generator().manual_seed(seed)

    def linear(inputs: LayerWidth, outputs: LayerWidth) -> tuple["Tensor", "Tensor"]:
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


def activate(models: "Tensor", flows: "Tensor", dropout_scales: "Tensor | None") -> Activations:
    import torch
    from torch.nn import functional

    network = study_config().learning.network
    shapes = _layer_shapes(FeatureCount(flows.shape[-1]))
    pieces = models.split_with_sizes([math.prod(shape) for shape in shapes], dim=1)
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


@step
def score_batch(models: ModelBatch, flows: Sequence[FlowMatrix]) -> tuple[FlowScores, ...]:
    if len(models) != len(flows):
        raise InvalidValueError(f"{len(models)} models cannot score {len(flows)} sets of flows")
    return tuple(map(score_flows, models, flows))


def score_flows(weights: ModelWeights, flows: FlowMatrix) -> FlowScores:
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode():
        result = activate(torch.as_tensor(weights)[None], torch.as_tensor(flows)[None], None)
        return FlowScores(
            logits=result.logits[0].numpy().astype(np.float64),
            embeddings=result.embeddings[0].numpy(),
        )
