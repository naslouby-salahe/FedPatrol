import dataclasses

import numpy as np
import pytest

from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import FlowScores
from fedpatrol.learning.proximal import (
    ProximalJob,
    impute_labels,
    pseudo_labels,
    train_proximal,
    updated_imputer_weight,
)
from fedpatrol.types import LearnerRule, ScoreVector, Seed, Share
from tests.support.models import (
    fresh_model,
    fresh_models,
    labelled_flows,
    score_flows,
    training_plan,
)

RULES = [LearnerRule.PROXIMAL, LearnerRule.PROXIMAL_REPLAY]


def job_of(seed: int, window: int = 300, memory: int = 220) -> ProximalJob:
    arrived = labelled_flows(window, seed)
    inspected = np.random.default_rng(seed).random(window) < arrived.inclusion
    return ProximalJob(
        window=arrived.flows,
        inspected=inspected,
        verdicts=arrived.rows(inspected),
        memory=labelled_flows(memory, seed + 100),
        imputer_weight=Share(0.7),
        seed=Seed(seed),
    )


def scores_of(logits: ScoreVector) -> FlowScores:
    return FlowScores(logits, np.zeros((len(logits), 32), dtype=np.float32))


def test_pseudo_labels_are_unbiased_over_random_inspection() -> None:
    generator = np.random.default_rng(0)
    truth = np.array([True, False, True, False])
    inclusion = np.array([0.2, 0.5, 0.9, 0.3])
    expected = np.array([0.1, 0.8, 0.5, 0.4])
    flows = np.zeros((4, 1), dtype=np.float32)
    base = job_of(0)
    draws: list[ScoreVector] = []
    for _ in range(40000):
        inspected = generator.random(4) < inclusion
        verdicts = Verdicts(flows, truth, inclusion).rows(inspected)
        job = dataclasses.replace(base, window=flows, inspected=inspected, verdicts=verdicts)
        draws.append(pseudo_labels(job, expected))
    np.testing.assert_allclose(np.mean(draws, axis=0), truth, atol=0.04)


def test_pseudo_labels_use_the_verdicts_given() -> None:
    job = job_of(1)
    flipped = dataclasses.replace(job.verdicts, labels=~job.verdicts.labels)
    expected = np.full(len(job.window), 0.5)
    given = pseudo_labels(job, expected)
    wrong = pseudo_labels(dataclasses.replace(job, verdicts=flipped), expected)
    np.testing.assert_allclose(
        np.abs(given - wrong)[job.inspected], 1 / job.verdicts.inclusion, rtol=1e-9
    )
    np.testing.assert_allclose(given[~job.inspected], 0.35)


@pytest.mark.parametrize("memory", [0, 40])
def test_little_memory_leaves_the_model_probability(memory: int) -> None:
    logits = np.array([-1.0, 0.0, 2.0])
    held = labelled_flows(memory, 0)
    imputed = impute_labels(scores_of(logits), scores_of(np.zeros(memory)), held)
    np.testing.assert_allclose(imputed, 1 / (1 + np.exp(-logits)))


@pytest.mark.parametrize("memory", [100, 400])
def test_memory_corrects_a_miscalibrated_model(memory: int) -> None:
    held = labelled_flows(memory, 0)
    held = dataclasses.replace(held, labels=np.arange(memory) % 10 == 0, inclusion=np.ones(memory))
    imputed = impute_labels(scores_of(np.zeros(2)), scores_of(np.zeros(memory)), held)
    assert np.all(imputed < 0.5)
    assert np.all(imputed > 0.1)


def test_the_imputer_weight_moves_toward_agreement() -> None:
    job = job_of(2)
    embeddings = np.ones((len(job.window), 32), dtype=np.float32)
    right = np.zeros(len(job.window))
    right[job.inspected] = np.where(job.verdicts.labels, 0.99, 0.01)
    wrong = 1 - right
    assert updated_imputer_weight(job, embeddings, right) > 0.7
    assert updated_imputer_weight(job, embeddings, wrong) < 0.7


def test_the_imputer_weight_waits_for_enough_verdicts() -> None:
    job = job_of(2)
    inspected = np.arange(len(job.window)) < 4
    few = dataclasses.replace(
        job, inspected=inspected, verdicts=labelled_flows(len(job.window), 2).rows(inspected)
    )
    embeddings = np.ones((len(job.window), 32), dtype=np.float32)
    assert updated_imputer_weight(few, embeddings, np.ones(len(job.window))) == 0.7


def test_certain_inspection_lowers_the_imputer_weight() -> None:
    job = job_of(2)
    sure = dataclasses.replace(job.verdicts, inclusion=np.ones(len(job.verdicts)))
    embeddings = np.ones((len(job.window), 32), dtype=np.float32)
    updated = updated_imputer_weight(
        dataclasses.replace(job, verdicts=sure), embeddings, np.ones(len(job.window))
    )
    assert updated == pytest.approx(0.6 * 0.7)


@pytest.mark.parametrize("rule", RULES)
def test_proximal_training_together_matches_training_alone(rule: LearnerRule) -> None:
    models, plan = fresh_models(4), training_plan()
    jobs = [job_of(0), job_of(1, window=520, memory=60), job_of(2, memory=9), job_of(3, memory=0)]
    together = train_proximal(models, jobs, plan, rule)
    for index, job in enumerate(jobs):
        alone = train_proximal(models[[index]], [job], plan, rule)
        np.testing.assert_allclose(together.models[[index]], alone.models, atol=5e-5)
        assert together.imputer_weights[index] == pytest.approx(alone.imputer_weights[0], abs=1e-6)


def test_replay_changes_training_only_with_enough_memory() -> None:
    models, plan = fresh_models(2), training_plan()
    jobs = [job_of(0), job_of(1, memory=9)]
    current, replayed = (train_proximal(models, jobs, plan, rule).models for rule in RULES)
    assert not np.allclose(current[:1], replayed[:1], atol=1e-5)
    np.testing.assert_allclose(current[1:], replayed[1:], atol=0.02)


def test_the_proximity_term_applies_only_when_asked_for() -> None:
    models, jobs = fresh_models(1), [job_of(0)]

    def distance(proximity: float) -> float:
        plan = training_plan(epochs=8, proximity=proximity)
        update = train_proximal(models, jobs, plan, LearnerRule.PROXIMAL)
        return float(np.linalg.norm(update.models - models))

    assert distance(100) < distance(0.01) < distance(0)


def test_proximal_training_learns_from_partial_verdicts() -> None:
    models, jobs = fresh_models(1), [job_of(0)]
    update = train_proximal(models, jobs, training_plan(epochs=30, rate=3e-3), RULES[1])
    held_out = labelled_flows(500, 77)
    before = score_flows(fresh_model(), held_out.flows).logits
    after = score_flows(update.models.reshape(-1), held_out.flows).logits

    def gap(logits: ScoreVector) -> float:
        return float(logits[held_out.labels].mean() - logits[~held_out.labels].mean())

    assert gap(after) > gap(before) + 1
