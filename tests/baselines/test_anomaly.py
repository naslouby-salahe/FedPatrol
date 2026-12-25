import numpy as np

from fedpatrol.baselines.anomaly import fit_anomaly_scorer
from fedpatrol.types import Seed


def test_anomaly_scorer_is_deterministic_and_flags_outliers() -> None:
    generator = np.random.default_rng(7)
    observed = generator.normal(0, 1, size=(120, 4)).astype(np.float32)
    outliers = np.full((5, 4), 10.0, dtype=np.float32)
    first = fit_anomaly_scorer(observed, Seed(3))
    second = fit_anomaly_scorer(observed, Seed(3))
    inlier_scores = first(observed[:20])
    outlier_scores = first(outliers)
    assert inlier_scores.shape == (20,)
    assert outlier_scores.shape == (5,)
    assert np.isfinite(inlier_scores).all()
    assert np.isfinite(outlier_scores).all()
    np.testing.assert_array_equal(inlier_scores, second(observed[:20]))
    assert outlier_scores.min() > inlier_scores.max()
