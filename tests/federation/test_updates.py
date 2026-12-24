import numpy as np
import pytest

from fedpatrol.federation.updates import (
    RunLessons,
    SiteLearners,
    SiteLesson,
    train_sites,
    training_plan,
)
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.types import LearnerRule, Seed, SiteIndex
from tests.support.federation import SITES, run_options, small_setup


def _learners() -> SiteLearners:
    return SiteLearners(small_setup(), np.random.default_rng(0))


def _lesson(learners: SiteLearners, site: int, *, is_wrong: bool = False) -> SiteLesson:
    flows = small_setup().benign[site].flows[:40]
    inspected = np.arange(40) < 10
    labels = np.full(10, is_wrong)
    return SiteLesson(
        site=SiteIndex(site),
        window=flows,
        inspected=inspected,
        verdicts=Verdicts(flows[inspected], labels, np.full(10, 0.5)),
        memory=learners.buffers[site].contents(),
        seed=Seed(site),
    )


def test_buffers_start_with_the_known_labels_of_each_site() -> None:
    learners = _learners()
    for buffer, start in zip(learners.buffers, small_setup().buffer_starts, strict=True):
        assert len(buffer) == len(start)


def test_only_present_sites_receive_the_shared_model() -> None:
    learners = _learners()
    first = learners.weights
    learners.weights = first + 1
    learners.distribute(np.arange(SITES) < 2)
    np.testing.assert_array_equal(learners.held[:2], np.stack([first + 1] * 2))
    np.testing.assert_array_equal(learners.held[2:], np.stack([first] * 2))


@pytest.mark.parametrize("learner", list(LearnerRule))
def test_present_sites_train_and_the_shared_model_moves(learner: LearnerRule) -> None:
    learners = _learners()
    first = learners.weights.copy()
    lessons = tuple(_lesson(learners, site) for site in (0, 2))
    train_sites([RunLessons(learners, lessons)], run_options(learner=learner))
    for site in range(SITES):
        is_same = np.array_equal(learners.latest[[site]].ravel(), first)
        assert is_same == (site not in {0, 2})
    assert not np.array_equal(learners.weights, first)
    assert np.all(np.isfinite(learners.weights))


def test_runs_trained_together_equal_runs_trained_alone() -> None:
    together = [_learners(), _learners()]
    train_sites(
        [RunLessons(run, tuple(_lesson(run, site) for site in range(2))) for run in together],
        run_options(),
    )
    np.testing.assert_allclose(together[0].weights, together[1].weights, atol=1e-6)
    alone = _learners()
    train_sites(
        [RunLessons(alone, tuple(_lesson(alone, site) for site in range(2)))], run_options()
    )
    np.testing.assert_allclose(together[0].weights, alone.weights, atol=5e-5)


def test_nothing_to_train_changes_nothing() -> None:
    train_sites([], run_options())


def test_proximal_training_uses_the_verdicts_of_the_window() -> None:
    options = run_options(learner=LearnerRule.PROXIMAL)
    honest, misled = _learners(), _learners()
    train_sites([RunLessons(honest, (_lesson(honest, 0),))], options)
    train_sites([RunLessons(misled, (_lesson(misled, 0, is_wrong=True),))], options)
    assert not np.array_equal(honest.weights, misled.weights)


def test_the_plan_follows_the_learner() -> None:
    buffered = training_plan(run_options())
    assert (buffered.epochs, buffered.proximity, buffered.inclusion_power) == (2, 0, 0)
    weighted = training_plan(run_options(learner=LearnerRule.WEIGHTED_BUFFER))
    assert (weighted.epochs, weighted.inclusion_power) == (2, 0.5)
    proximal = training_plan(run_options(learner=LearnerRule.PROXIMAL))
    assert (proximal.epochs, proximal.proximity) == (3, 0.01)
    assert training_plan(run_options(proximity=0.02)).proximity == 0.02
