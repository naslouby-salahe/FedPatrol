import numpy as np
import pytest

from fedpatrol.core.scaling import fit_scaler
from fedpatrol.types import DataIntegrityError, FlowMatrix


def site(center: float, flows: int, seed: int) -> FlowMatrix:
    noise = np.random.default_rng(seed).normal(size=(flows, 3))
    return (center + noise).astype(np.float32)


def test_centre_and_spread_are_flow_weighted_means_of_site_statistics() -> None:
    pools = [site(0, 30, 1), site(50, 90, 2)]
    scaler = fit_scaler(pools)
    medians = [np.median(pool, axis=0) for pool in pools]
    ranges = [np.quantile(pool, 0.75, axis=0) - np.quantile(pool, 0.25, axis=0) for pool in pools]
    np.testing.assert_allclose(scaler.centre, 0.25 * medians[0] + 0.75 * medians[1], rtol=1e-5)
    np.testing.assert_allclose(scaler.spread, 0.25 * ranges[0] + 0.75 * ranges[1], rtol=1e-5)


def test_scaler_does_not_use_the_statistics_of_pooled_rows() -> None:
    pools = [site(0, 30, 1), site(50, 90, 2)]
    pooled = np.concatenate(pools)
    pooled_range = np.quantile(pooled, 0.75, axis=0) - np.quantile(pooled, 0.25, axis=0)
    assert np.all(pooled_range > 10 * fit_scaler(pools).spread)


def test_constant_features_keep_their_scale_and_values_are_clipped() -> None:
    pool = np.tile(np.array([[7.0, 0.0]], dtype=np.float32), (5, 1))
    pool[:, 1] = np.arange(5)
    scaler = fit_scaler([pool])
    scaled = scaler.apply(np.array([[8, 1e9], [7, -1e9]], dtype=np.float32))
    np.testing.assert_array_equal(scaled, [[1, 10], [0, -10]])
    assert scaled.dtype == np.float32


def test_empty_sites_are_ignored_and_a_federation_without_flows_is_rejected() -> None:
    empty = np.zeros((0, 3), dtype=np.float32)
    pool = site(0, 20, 3)
    np.testing.assert_array_equal(fit_scaler([empty, pool]).centre, fit_scaler([pool]).centre)
    assert fit_scaler([pool]).apply(empty).shape == (0, 3)
    with pytest.raises(DataIntegrityError):
        fit_scaler([empty])
