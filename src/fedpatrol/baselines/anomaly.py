from collections.abc import Callable

from fedpatrol.config import study_config
from fedpatrol.types import FlowMatrix, ScoreVector, Seed


def fit_anomaly_scorer(observed: FlowMatrix, seed: Seed) -> Callable[[FlowMatrix], ScoreVector]:
    from sklearn.ensemble import IsolationForest

    settings = study_config().baselines.celest
    forest = IsolationForest(
        n_estimators=settings.trees,
        max_samples=min(settings.sample_limit, len(observed)),
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(observed)

    def score(flows: FlowMatrix) -> ScoreVector:
        return -forest.score_samples(flows)

    return score
