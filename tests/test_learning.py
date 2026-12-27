import dataclasses
import math

import numpy as np
import pytest

from fedpatrol.learning import (
    DeploymentCalibration,
    FlowScores,
    ProximalJob,
    RoundFeedback,
    TrainingJob,
    TrainingPlan,
    VerdictBuffer,
    Verdicts,
    aggregate,
    average_models,
    class_weights,
    conformal_threshold,
    impute_labels,
    initial_weights,
    novelty_distance,
    pseudo_labels,
    schedule_weights,
    score_batch,
    shuffled_schedule,
    train_batch,
    train_proximal,
    updated_imputer_weight,
)
from fedpatrol.types import (
    BatchSize,
    CalibrationRule,
    EpochCount,
    FalsePositiveRate,
    FeatureCount,
    FlowCount,
    FlowMatrix,
    InvalidValueError,
    LearnerRule,
    ModelWeights,
    ScoreVector,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
)
from tests.support import (
    FEATURES,
    REPOSITORY_STUDY,
    WITHOUT_DROPOUT,
    advance,
    forward,
    fresh_model,
    fresh_models,
    labelled_flows,
    reference_network,
    score_flows,
    train_alone,
    training_plan,
    write_study_config,
)


def moved(*distances: float) -> list[ModelWeights]:
    return [np.array([1 + distance, 2], dtype=np.float32) for distance in distances]


CURRENT = moved(0)[0]


def sizes_of(*counts: int) -> list[FlowCount]:
    return [FlowCount(count) for count in counts]


def test_two_updates_give_the_weighted_mean() -> None:
    result = aggregate(CURRENT, moved(1, 5), sizes_of(300, 100), Share(0))
    np.testing.assert_allclose(result, [3, 2])
    assert result.dtype == np.float32


def test_similar_updates_are_not_clipped() -> None:
    updates, sizes = moved(-1, 1.2, 0.8, -1.9), sizes_of(1, 2, 3, 4)
    result = aggregate(CURRENT, updates, sizes, Share(0))
    np.testing.assert_allclose(result, average_models(updates, sizes), rtol=1e-6)


def test_a_large_update_is_clipped_to_twice_the_median_norm() -> None:
    result = aggregate(CURRENT, moved(1, 1, 100), sizes_of(1, 1, 1), Share(0))
    np.testing.assert_allclose(result, [1 + 4 / 3, 2], rtol=1e-6)


def test_the_first_average_is_not_clipped() -> None:
    result = average_models(moved(1, 1, 100), sizes_of(1, 1, 1))
    np.testing.assert_allclose(result, [1 + 34, 2], rtol=1e-6)


def test_trimming_drops_the_extremes_of_each_parameter() -> None:
    result = aggregate(CURRENT, moved(-1.5, 1, 1.1, 1.2, 1.9), sizes_of(9, 1, 1, 1, 9), Share(0.2))
    np.testing.assert_allclose(result, [2.1, 2], rtol=1e-6)


def test_few_updates_are_not_trimmed() -> None:
    result = aggregate(CURRENT, moved(1, 1, 1, 2), sizes_of(1, 1, 1, 1), Share(0.4))
    np.testing.assert_allclose(result, [2.25, 2], rtol=1e-6)


def test_the_largest_trim_leaves_the_median() -> None:
    result = aggregate(CURRENT, moved(1, 1.1, 1.3, 1.4, 1.5), sizes_of(1, 1, 1, 1, 1), Share(1))
    np.testing.assert_allclose(result, [2.3, 2], rtol=1e-6)


def test_no_updates_keep_the_current_model() -> None:
    result = aggregate(CURRENT, [], [], Share(0))
    np.testing.assert_array_equal(result, CURRENT)
    assert result is not CURRENT


def test_unchanged_updates_keep_the_current_model() -> None:
    result = aggregate(CURRENT, moved(0, 0, 0), sizes_of(1, 1, 1), Share(0))
    np.testing.assert_array_equal(result, CURRENT)


def test_averaging_needs_flows() -> None:
    models, sizes = moved(1), sizes_of(0)
    with pytest.raises(InvalidValueError, match="at least one flow"):
        average_models(models, sizes)


def numbered(start: int, labels: list[bool]) -> Verdicts:
    rows = np.arange(start, start + len(labels), dtype=np.float32)
    return Verdicts(rows[:, np.newaxis], np.array(labels, np.bool_), (rows % 7 + 1) / 8)


def test_an_empty_buffer_holds_nothing() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, []))
    assert len(buffer) == 0
    assert len(buffer.contents()) == 0


def test_rows_keep_their_labels_and_inclusion() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, [True, False]))
    buffer.add(numbered(2, [False, True, True]))
    held = buffer.contents()
    numbers = held.flows[:, 0]
    assert set(numbers[held.labels]) == {0, 3, 4}
    assert set(numbers[~held.labels]) == {1, 2}
    np.testing.assert_array_equal(held.inclusion, (numbers % 7 + 1) / 8)
    assert len(buffer) == 5


def test_a_full_buffer_keeps_the_newest_malicious_verdicts() -> None:
    buffer = VerdictBuffer(Seed(0))
    for start in range(0, 3000, 600):
        buffer.add(numbered(start, [True] * 600))
    np.testing.assert_array_equal(buffer.contents().flows[:, 0], np.arange(500, 3000))


def test_a_full_buffer_keeps_recent_benign_verdicts_and_samples_older_ones() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, [False] * 4000))
    numbers = buffer.contents().flows[:, 0]
    assert len(numbers) == 2500
    assert len(set(numbers)) == 2500
    np.testing.assert_array_equal(numbers[-1250:], np.arange(2750, 4000))
    older = numbers[:1250]
    assert older.max() < 2750
    assert abs(older.mean() - 1375) < 80


def test_the_capacity_holds_for_mixed_verdicts() -> None:
    buffer = VerdictBuffer(Seed(1))
    for start in range(0, 9000, 3000):
        buffer.add(numbered(start, [False, True] * 1500))
    held = buffer.contents()
    assert len(held) == len(buffer) == 5000
    assert np.count_nonzero(held.labels) == 2500


def test_sampling_depends_only_on_the_seed() -> None:
    def kept(seed: int) -> set[float]:
        buffer = VerdictBuffer(Seed(seed))
        buffer.add(numbered(0, [False] * 4000))
        return {float(number) for number in buffer.contents().flows.flat}

    first = kept(0)
    assert kept(0) == first
    assert kept(1) != first


def flows_of(count: int) -> FlowMatrix:
    return labelled_flows(count, seed=count).flows


def test_a_model_has_the_specified_number_of_parameters() -> None:
    assert len(initial_weights(FeatureCount(43), Seed(0))) == 128 * 43 + 4609


def test_initial_weights_follow_the_library_defaults() -> None:
    import torch
    from torch.nn.utils import parameters_to_vector

    torch.default_generator.manual_seed(7)
    expected = parameters_to_vector(reference_network().parameters())
    np.testing.assert_allclose(
        initial_weights(FEATURES, Seed(7)), expected.detach().numpy(), atol=1e-7
    )


def test_initial_weights_ignore_and_preserve_global_random_state() -> None:
    import torch

    state = torch.random.get_rng_state()
    first = initial_weights(FEATURES, Seed(1))
    assert torch.equal(state, torch.random.get_rng_state())
    torch.default_generator.manual_seed(99)
    np.testing.assert_array_equal(first, initial_weights(FEATURES, Seed(1)))
    assert not np.array_equal(first, initial_weights(FEATURES, Seed(2)))


def test_scores_match_an_ordinary_network() -> None:
    import torch

    weights, flows = fresh_model(3), flows_of(700)
    network = reference_network(weights)
    embeddings = forward(network[:-1], torch.tensor(flows))
    logits = forward(network[-1:], embeddings)
    scores = score_flows(weights, flows)
    np.testing.assert_allclose(scores.logits, logits.detach().numpy()[:, 0], atol=5e-6)
    np.testing.assert_allclose(scores.embeddings, embeddings.detach().numpy(), atol=5e-6)


@pytest.mark.parametrize("counts", [(20, 173, 0, 50, 101), (32, 32, 0, 32), (32, 7, 32, 7, 0)])
def test_batched_scores_match_scoring_alone(counts: tuple[int, ...]) -> None:
    flows = [labelled_flows(count, seed=index).flows for index, count in enumerate(counts)]
    models = fresh_models(len(flows))
    together = score_batch(models, flows)
    repeated = score_batch(models, flows)
    for seed, (rows, scores, replay) in enumerate(zip(flows, together, repeated, strict=True)):
        np.testing.assert_array_equal(scores.logits, replay.logits)
        np.testing.assert_array_equal(scores.embeddings, replay.embeddings)
        alone = score_flows(fresh_model(seed), rows)
        assert scores.logits.shape == (len(rows),)
        assert scores.embeddings.shape == (len(rows), 32)
        np.testing.assert_allclose(scores.logits, alone.logits, atol=2e-6)
        np.testing.assert_allclose(scores.embeddings, alone.embeddings, atol=5e-6)


def test_every_model_needs_its_own_flows() -> None:
    models, flows = fresh_models(2), [flows_of(4)]
    with pytest.raises(InvalidValueError, match="2 models cannot score 1"):
        score_batch(models, flows)


def test_empty_model_batch_returns_no_scores() -> None:
    assert score_batch(np.empty((0, len(fresh_model())), dtype=np.float32), []) == ()


def test_logits_are_finite_for_extreme_inputs() -> None:
    flows = np.full((3, FEATURES), 10, dtype=np.float32)
    scores = score_flows(fresh_model(), flows)
    assert np.isfinite(scores.logits).all()


@pytest.mark.parametrize("rate", [0.05, 0.01, 0.2])
@pytest.mark.parametrize("count", [100, 157, 400])
def test_false_positives_stay_within_the_rate_on_exchangeable_scores(
    rate: float, count: int
) -> None:
    generator = np.random.default_rng(0)
    shares = [
        np.mean(
            generator.normal(size=200)
            >= conformal_threshold(generator.normal(size=count), FalsePositiveRate(rate))
        )
        for _ in range(4000)
    ]
    assert rate - 2 / count < np.mean(shares) < rate + 3 * np.std(shares) / np.sqrt(4000)


def test_the_threshold_is_at_least_the_finite_sample_order_statistic() -> None:
    scores = np.random.default_rng(0).permutation(np.arange(1, 201, dtype=np.float64))
    threshold = conformal_threshold(scores, FalsePositiveRate(0.05))
    assert 191 <= threshold <= 192


def test_few_scores_use_the_largest_one() -> None:
    threshold = conformal_threshold(np.array([1.0, 3.0, 2.0]), FalsePositiveRate(0.05))
    assert threshold == math.nextafter(3, math.inf)


def test_benign_flows_that_share_one_score_do_not_all_raise_alerts() -> None:
    scores = np.concatenate([np.zeros(980), np.ones(20)])
    threshold = conformal_threshold(scores, FalsePositiveRate(0.05))
    assert np.mean(scores >= threshold) == pytest.approx(0.02)


def test_a_threshold_needs_scores() -> None:
    with pytest.raises(InvalidValueError, match="benign calibration scores"):
        conformal_threshold(np.empty(0), FalsePositiveRate(0.05))


def test_novelty_is_the_standardised_distance_from_known_benign_flows() -> None:
    reference = np.array([[-1, 8], [1, 12]] * 5, dtype=np.float32)
    distances = novelty_distance(np.array([[0, 10], [2, 10]], dtype=np.float32), reference)
    floor = 0.05 * 2.5
    np.testing.assert_allclose(distances, [0, np.sqrt(4 / (1 + floor) / 2)])


def test_novelty_is_silent_without_enough_reference_flows() -> None:
    embeddings = np.ones((3, 2), dtype=np.float32)
    np.testing.assert_array_equal(novelty_distance(embeddings, embeddings[:2]), np.zeros(3))


def test_constant_embeddings_still_give_finite_distances() -> None:
    constant = np.ones((6, 2), dtype=np.float32)
    assert np.isfinite(novelty_distance(constant + 1, constant)).all()


def test_deployment_calibration_adjusts_pooled_fpr_and_clamps_bounds() -> None:
    fixed = DeploymentCalibration(CalibrationRule.FIXED, SiteCount(2))
    many_alerts = RoundFeedback(
        alerted=np.ones(10, dtype=np.bool_),
        inspected=np.zeros(10, dtype=np.bool_),
        inclusion=np.ones(10),
        reported=np.zeros(10, dtype=np.bool_),
    )
    fixed.update(SiteIndex(0), many_alerts)
    assert fixed.target_rates() == (0.05, 0.05)

    adaptive = DeploymentCalibration(CalibrationRule.COMPLEMENTARY_HT, SiteCount(2))
    assert adaptive.target_rates() == (0.05, 0.05)
    adaptive.update(SiteIndex(0), many_alerts)
    no_alerts = RoundFeedback(
        alerted=np.zeros(10, dtype=np.bool_),
        inspected=np.zeros(10, dtype=np.bool_),
        inclusion=np.ones(10),
        reported=np.zeros(10, dtype=np.bool_),
    )
    adaptive.update(SiteIndex(1), no_alerts)
    first, second = adaptive.target_rates()
    assert first == pytest.approx(0.005)
    assert second == pytest.approx(0.10)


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
    trained = train_alone(start, verdicts, plan, Seed(5))
    np.testing.assert_allclose(trained, expected, atol=2e-5)
    assert not np.allclose(expected, start, atol=1e-3)


def test_training_together_matches_training_alone() -> None:
    models, jobs, plan = fresh_models(len(SIZES)), jobs_of(SIZES), training_plan()
    together = train_batch(models, jobs, plan)
    alone = [
        train_alone(fresh_model(index), job.verdicts, plan, job.seed)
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
    first = train_alone(weights, verdicts, plan, Seed(0))
    assert not np.array_equal(first, train_alone(weights, verdicts, plan, Seed(1)))


def test_dropout_is_active_in_training() -> None:
    weights, verdicts, plan = fresh_model(), labelled_flows(100, 0), training_plan()
    dropped = train_alone(weights, verdicts, plan, Seed(0))
    write_study_config(WITHOUT_DROPOUT)
    assert not np.array_equal(dropped, train_alone(weights, verdicts, plan, Seed(0)))


def test_training_lowers_the_loss_and_learns_the_rule() -> None:
    weights, verdicts = fresh_model(), labelled_flows(600, 0)
    trained = train_alone(weights, verdicts, training_plan(epochs=10, rate=5e-3), Seed(0))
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
    models, jobs, plan = fresh_models(2), jobs_of((10,)), training_plan()
    with pytest.raises(InvalidValueError, match="2 models cannot take 1"):
        train_batch(models, jobs, plan)


def test_a_stronger_pull_keeps_the_model_closer_to_its_start() -> None:
    weights, verdicts = fresh_model(), labelled_flows(500, 0)

    def distance(proximity: float) -> float:
        plan = training_plan(epochs=5, proximity=proximity)
        moved = train_alone(weights, verdicts, plan, Seed(0)) - weights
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


@pytest.mark.parametrize(
    ("rule", "overshoot"),
    [
        (CalibrationRule.ASYMMETRIC, 0.03),
        (CalibrationRule.CURVED, 0.026),
        (CalibrationRule.ONLINE_CURVED, 0.026),
    ],
)
def test_feedback_adjusts_only_overshoot_after_clamping(
    rule: CalibrationRule, overshoot: float
) -> None:
    calibration = DeploymentCalibration(rule, SiteCount(5))
    for site, count in enumerate((6, 4, 5, 10)):
        calibration.update(
            SiteIndex(site),
            RoundFeedback(
                alerted=np.arange(100) < count,
                inspected=np.ones(100, dtype=np.bool_),
                inclusion=np.ones(100),
                reported=np.zeros(100, dtype=np.bool_),
            ),
        )
    assert calibration.target_rates() == pytest.approx((overshoot, 0.06, 0.05, 0.005, 0.05))


def test_curved_feedback_handles_a_zero_nominal_rate() -> None:
    write_study_config(
        REPOSITORY_STUDY.replace("false_positive_rate: 0.05", "false_positive_rate: 0")
    )
    calibration = DeploymentCalibration(CalibrationRule.CURVED, SiteCount(2))
    calibration.update(
        SiteIndex(0),
        RoundFeedback(
            alerted=np.ones(10, dtype=np.bool_),
            inspected=np.zeros(10, dtype=np.bool_),
            inclusion=np.ones(10),
            reported=np.zeros(10, dtype=np.bool_),
        ),
    )
    with np.errstate(divide="raise", invalid="raise"):
        assert calibration.target_rates() == pytest.approx((0.005, 0))
