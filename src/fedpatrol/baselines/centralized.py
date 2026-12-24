from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.learning.buffer import Verdicts
from fedpatrol.learning.network import initial_weights, score_batch
from fedpatrol.learning.training import TrainingJob, TrainingPlan, train_batch
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    FeatureCount,
    FlowCount,
    FlowMatrix,
    Proximity,
    ScoreVector,
    Seed,
    Share,
)


@dataclass(frozen=True, slots=True)
class LabelSources:
    bootstrap: Verdicts
    benign_by_site: tuple[FlowMatrix, ...]
    known_by_family: tuple[FlowMatrix, ...]
    novel_by_family: tuple[FlowMatrix, ...]


def pool_labels(
    sources: LabelSources, budget: FlowCount, generator: np.random.Generator
) -> Verdicts:
    settings = study_config().baselines.centralized
    novel = _draw_malicious(sources.novel_by_family, settings.novel_share, budget, generator)
    known = _draw_malicious(sources.known_by_family, settings.known_share, budget, generator)
    malicious = len(novel) + len(known)
    benign = _draw_evenly(sources.benign_by_site, FlowCount(budget - malicious), generator)
    return sources.bootstrap.followed_by(
        Verdicts(
            flows=np.concatenate([benign, known, novel]),
            labels=np.arange(budget) >= len(benign),
            inclusion=np.ones(budget),
        )
    )


def _draw_malicious(
    families: Sequence[FlowMatrix], share: Share, budget: FlowCount, generator: np.random.Generator
) -> FlowMatrix:
    available = sum(len(flows) for flows in families)
    return _draw_evenly(families, FlowCount(min(round(share * budget), available)), generator)


def _draw_evenly(
    groups: Sequence[FlowMatrix], count: FlowCount, generator: np.random.Generator
) -> FlowMatrix:
    pooled = np.concatenate(groups)
    turns = np.concatenate([generator.permutation(len(flows)) for flows in groups])
    order = np.lexsort((generator.random(len(turns)), turns))
    return pooled[np.resize(order, count)]


@step
def centralized_network(
    rows: Verdicts, queries: Sequence[FlowMatrix], seed: Seed
) -> tuple[ScoreVector, ...]:
    settings = study_config().baselines.centralized
    features = FeatureCount(np.size(rows.flows, axis=1))
    trained = train_batch(
        initial_weights(features, seed)[np.newaxis],
        [TrainingJob(verdicts=rows, seed=seed)],
        TrainingPlan(
            epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            proximity=Proximity(0),
            inclusion_power=Share(0),
        ),
    )
    scored = score_batch(np.repeat(trained, len(queries), axis=0), queries)
    return tuple(scores.logits for scores in scored)


@step
def centralized_trees(
    rows: Verdicts, queries: Sequence[FlowMatrix], seed: Seed
) -> tuple[ScoreVector, ...]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    settings = study_config().baselines.centralized
    trees = HistGradientBoostingClassifier(
        max_iter=settings.trees,
        learning_rate=settings.tree_learning_rate,
        early_stopping=False,
        random_state=seed,
    ).fit(rows.flows, rows.labels)
    return tuple(trees.decision_function(flows) for flows in queries)
