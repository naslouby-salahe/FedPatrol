import numpy as np

from fedpatrol.baselines.centralized import (
    LabelSources,
    centralized_network,
    centralized_trees,
    pool_labels,
)
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.types import FlowCount, FlowMatrix, LabelVector, ScoreVector, Seed


def _rows(start: int, count: int) -> FlowMatrix:
    return np.repeat(np.arange(start, start + count, dtype=np.float32)[:, np.newaxis], 3, axis=1)


def _sources() -> LabelSources:
    return LabelSources(
        bootstrap=Verdicts(
            flows=_rows(90000, 30), labels=np.zeros(30, dtype=np.bool_), inclusion=np.ones(30)
        ),
        benign_by_site=(_rows(0, 600), _rows(1000, 900)),
        known_by_family=(_rows(10000, 500), _rows(11000, 20)),
        novel_by_family=(_rows(20000, 100), _rows(21000, 100)),
    )


def _count_between(flows: FlowMatrix, start: int, stop: int) -> int:
    names = flows[:, 0]
    return int(np.count_nonzero((names >= start) & (names < stop)))


def test_pooled_labels_match_the_federated_budget_without_repeats() -> None:
    pooled = pool_labels(_sources(), FlowCount(1000), np.random.default_rng(0))
    names = pooled.flows[:, 0]
    assert len(pooled) == 30 + 1000
    assert len(np.unique(names)) == len(names)
    np.testing.assert_array_equal(pooled.labels, (names >= 10000) & (names < 90000))
    assert _count_between(pooled.flows, 20000, 21000) == 40
    assert _count_between(pooled.flows, 21000, 22000) == 40
    assert _count_between(pooled.flows, 11000, 12000) == 20
    assert _count_between(pooled.flows, 10000, 11000) == 100
    assert _count_between(pooled.flows, 0, 1000) == 400
    assert _count_between(pooled.flows, 1000, 2000) == 400


def test_pooled_labels_come_only_from_the_given_sources() -> None:
    sources = _sources()
    groups = (*sources.benign_by_site, *sources.known_by_family, *sources.novel_by_family)
    allowed = np.concatenate([sources.bootstrap.flows, *groups])
    pooled = pool_labels(sources, FlowCount(2400), np.random.default_rng(1))
    assert np.all(np.isin(pooled.flows[:, 0], allowed[:, 0]))
    assert len(pooled) == 30 + 2400


def test_the_label_draw_depends_only_on_its_generator() -> None:
    first, again, other = (
        pool_labels(_sources(), FlowCount(500), np.random.default_rng(seed)).flows
        for seed in (1, 1, 2)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def _labelled(count: int, seed: int) -> Verdicts:
    generator = np.random.default_rng(seed)
    labels = generator.random(count) < 0.3
    flows = generator.normal(size=(count, 4)) + 3 * labels[:, np.newaxis]
    return Verdicts(flows=flows.astype(np.float32), labels=labels, inclusion=np.ones(count))


def _separation(scores: ScoreVector, labels: LabelVector) -> float:
    return float(np.mean(scores[labels][:, np.newaxis] > scores[~labels]))


def test_the_centralized_network_separates_malware_and_repeats() -> None:
    rows, unseen = _labelled(400, 0), _labelled(200, 1)
    scores, few = centralized_network(rows, [unseen.flows, unseen.flows[:7]], Seed(0))
    (again,) = centralized_network(rows, [unseen.flows], Seed(0))
    assert _separation(scores, unseen.labels) > 0.95
    np.testing.assert_allclose(few, scores[:7], atol=1e-4)
    np.testing.assert_allclose(scores, again, atol=1e-4)


def test_the_centralized_trees_separate_malware_and_repeat_exactly() -> None:
    rows, unseen = _labelled(400, 0), _labelled(200, 1)
    scores, few = centralized_trees(rows, [unseen.flows, unseen.flows[:7]], Seed(0))
    (again,) = centralized_trees(rows, [unseen.flows], Seed(0))
    assert _separation(scores, unseen.labels) > 0.95
    np.testing.assert_array_equal(few, scores[:7])
    np.testing.assert_array_equal(scores, again)
