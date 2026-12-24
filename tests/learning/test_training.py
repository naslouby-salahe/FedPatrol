import math

import numpy as np
import pytest

from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import score_flows
from fedpatrol.learning.training import (
    TrainingJob,
    TrainingPlan,
    class_weights,
    schedule_weights,
    shuffled_schedule,
    train_batch,
    train_on_verdicts,
)
from fedpatrol.types import BatchSize, EpochCount, FlowCount, InvalidValueError, ModelWeights, Seed
from tests.support.models import (
    WITHOUT_DROPOUT,
    advance,
    forward,
    fresh_model,
    fresh_models,
    labelled_flows,
    reference_network,
    training_plan,
)
from tests.support.workspace import write_study_config

SIZES = (40, 300, 3, 129, 700, 128, 256, 90, 310, 5)


def jobs_of(sizes: tuple[int, ...]) -> list[TrainingJob]:
    return [TrainingJob(labelled_flows(size, seed), Seed(seed)) for seed, size in enumerate(sizes)]


def loss_of(weights: ModelWeights, verdicts: Verdicts) -> float:
    logits = score_flows(weights, verdicts.flows).logits
    return float(np.mean(np.logaddexp(0, logits) - verdicts.labels * logits))


def train_with_the_library(
    weights: ModelWeights, verdicts: Verdicts, plan: TrainingPlan, seed: int
) -> ModelWeights:
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from torch.nn.utils import clip_grad_norm_, parameters_to_vector

    network, start = reference_network(weights), torch.tensor(weights)
    optimizer = torch.optim.AdamW(network.parameters(), lr=plan.learning_rate, weight_decay=1e-4)
    generator = np.random.default_rng(seed)
    labels = torch.tensor(verdicts.labels, dtype=torch.float32)
    rarity = math.sqrt(np.sum(~verdicts.labels) / np.sum(verdicts.labels))
    weight = np.where(verdicts.labels, min(rarity, 2), 1)
    if plan.inclusion_power:
        inverse = np.clip(verdicts.inclusion**-plan.inclusion_power, 0.1, 50)
        weight = weight * inverse / inverse.mean()
    for _ in range(plan.epochs):
        order = torch.tensor(generator.permutation(len(labels)))
        for first in range(0, len(labels), 128):
            rows = order[first : first + 128]
            logits = forward(network, torch.tensor(verdicts.flows)[rows])
            losses = binary_cross_entropy_with_logits(
                logits.squeeze(-1), labels[rows], reduction="none"
            )
            loss = (losses * torch.tensor(weight, dtype=torch.float32)[rows]).mean()
            moved = parameters_to_vector(network.parameters()) - start
            optimizer.zero_grad()
            torch.autograd.backward(loss + plan.proximity / 2 * moved.square().sum())
            clip_grad_norm_(network.parameters(), 5)
            advance(optimizer)
    return parameters_to_vector(network.parameters()).detach().numpy()


@pytest.mark.parametrize(("proximity", "power"), [(0, 0), (0.1, 0), (0, 0.5)])
def test_training_matches_an_ordinary_training_loop(proximity: float, power: float) -> None:
    write_study_config(WITHOUT_DROPOUT)
    plan = training_plan(epochs=3, proximity=proximity, inclusion_power=power)
    start, verdicts = fresh_model(), labelled_flows(300, 1)
    expected = train_with_the_library(start, verdicts, plan, 5)
    trained = train_on_verdicts(start, verdicts, plan, Seed(5))
    np.testing.assert_allclose(trained, expected, atol=2e-5)
    assert not np.allclose(expected, start, atol=1e-3)


def test_training_together_matches_training_alone() -> None:
    models, jobs, plan = fresh_models(len(SIZES)), jobs_of(SIZES), training_plan()
    together = train_batch(models, jobs, plan)
    alone = [
        train_on_verdicts(fresh_model(index), job.verdicts, plan, job.seed)
        for index, job in enumerate(jobs)
    ]
    np.testing.assert_allclose(together, np.stack(alone), atol=5e-5)


def test_repeated_training_is_identical_whatever_the_global_random_state() -> None:
    import torch

    models, jobs, plan = fresh_models(4), jobs_of(SIZES[:4]), training_plan()
    first = train_batch(models, jobs, plan)
    torch.default_generator.manual_seed(12345)
    np.testing.assert_array_equal(first, train_batch(models, jobs, plan))


def test_the_seed_changes_the_result() -> None:
    weights, verdicts, plan = fresh_model(), labelled_flows(100, 0), training_plan()
    first = train_on_verdicts(weights, verdicts, plan, Seed(0))
    assert not np.array_equal(first, train_on_verdicts(weights, verdicts, plan, Seed(1)))


def test_dropout_is_active_in_training() -> None:
    weights, verdicts, plan = fresh_model(), labelled_flows(100, 0), training_plan()
    dropped = train_on_verdicts(weights, verdicts, plan, Seed(0))
    write_study_config(WITHOUT_DROPOUT)
    assert not np.array_equal(dropped, train_on_verdicts(weights, verdicts, plan, Seed(0)))


def test_training_lowers_the_loss_and_learns_the_rule() -> None:
    weights, verdicts = fresh_model(), labelled_flows(600, 0)
    trained = train_on_verdicts(weights, verdicts, training_plan(epochs=10, rate=5e-3), Seed(0))
    assert loss_of(trained, verdicts) < loss_of(weights, verdicts) / 3
    held_out = labelled_flows(500, 1)
    alerts = score_flows(trained, held_out.flows).logits > 0
    assert np.count_nonzero(np.logical_xor(alerts, held_out.labels)) < 50


def test_too_few_verdicts_leave_the_model_unchanged() -> None:
    models = fresh_models(2)
    trained = train_batch(models, jobs_of((3, 0)), training_plan())
    np.testing.assert_array_equal(trained, models)
    assert trained is not models


def test_every_model_needs_its_own_job() -> None:
    with pytest.raises(InvalidValueError, match="2 models cannot take 1"):
        train_batch(fresh_models(2), jobs_of((10,)), training_plan())


def test_a_stronger_pull_keeps_the_model_closer_to_its_start() -> None:
    weights, verdicts = fresh_model(), labelled_flows(500, 0)

    def distance(proximity: float) -> float:
        plan = training_plan(epochs=5, proximity=proximity)
        moved = train_on_verdicts(weights, verdicts, plan, Seed(0)) - weights
        return float(np.linalg.norm(moved))

    assert distance(10) < distance(0) / 2


def test_rare_malicious_verdicts_weigh_more_up_to_a_cap() -> None:
    np.testing.assert_allclose(
        class_weights(np.array([True, False, False])), [math.sqrt(2), 1, 1], rtol=1e-6
    )
    np.testing.assert_allclose(
        class_weights(np.eye(1, 100, dtype=np.bool_).reshape(-1))[:2], [2, 1]
    )
    np.testing.assert_allclose(class_weights(np.zeros(5, np.bool_)), np.ones(5))
    np.testing.assert_allclose(class_weights(np.ones(4, np.bool_)), np.full(4, 0.5))


def test_schedules_visit_every_row_once_per_epoch() -> None:
    schedule = shuffled_schedule(
        FlowCount(10), BatchSize(4), EpochCount(3), np.random.default_rng(0)
    )
    assert schedule.shape == (9, 4)
    for epoch in schedule.reshape(3, -1):
        np.testing.assert_array_equal(np.sort(epoch), [-1, -1, *range(10)])
    weights = schedule_weights(schedule, np.ones(10, np.float32))
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=1e-6)
    assert not weights[schedule < 0].any()
