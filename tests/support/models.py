from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np

from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import FlowScores, initial_weights, score_batch
from fedpatrol.learning.training import TrainingJob, TrainingPlan, train_batch
from fedpatrol.types import (
    EpochCount,
    FeatureCount,
    FlowMatrix,
    LearningRate,
    ModelBatch,
    ModelWeights,
    Proximity,
    Seed,
    Share,
)
from tests.support.workspace import REPOSITORY_STUDY

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Sequential

FEATURES = FeatureCount(6)
WITHOUT_DROPOUT = REPOSITORY_STUDY.replace("dropout: 0.1", "dropout: 0")


class Optimizer(Protocol):
    def step(self) -> None: ...


def labelled_flows(count: int, seed: int) -> Verdicts:
    generator = np.random.default_rng(seed)
    flows = generator.normal(size=(count, FEATURES)).astype(np.float32)
    return Verdicts(flows, flows[:, 0] > 0.5, generator.uniform(0.05, 1, count))


def fresh_model(seed: int = 0) -> ModelWeights:
    return initial_weights(FEATURES, Seed(seed))


def fresh_models(count: int) -> ModelBatch:
    return np.stack([fresh_model(seed) for seed in range(count)])


def reference_network(weights: ModelWeights | None = None) -> "Sequential":
    import torch
    from torch import nn

    network = nn.Sequential(
        nn.Linear(FEATURES, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 32),
        nn.LayerNorm(32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    if weights is not None:
        nn.utils.vector_to_parameters(torch.tensor(weights), network.parameters())
    return network


def training_plan(
    epochs: int = 2, rate: float = 1e-3, proximity: float = 0, inclusion_power: float = 0
) -> TrainingPlan:
    return TrainingPlan(
        epochs=EpochCount(epochs),
        learning_rate=LearningRate(rate),
        proximity=Proximity(proximity),
        inclusion_power=Share(inclusion_power),
    )


def forward(network: "Callable[[Tensor], Tensor]", flows: "Tensor") -> "Tensor":
    return network(flows)


def advance(optimizer: Optimizer) -> None:
    optimizer.step()


def train_alone(
    weights: ModelWeights, verdicts: Verdicts, plan: TrainingPlan, seed: Seed
) -> ModelWeights:
    return train_batch(weights[np.newaxis], [TrainingJob(verdicts, seed)], plan).reshape(-1)


def score_flows(weights: ModelWeights, flows: FlowMatrix) -> FlowScores:
    return score_batch(weights[np.newaxis], [flows])[0]
