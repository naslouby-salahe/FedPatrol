from functools import cache

import numpy as np
import pytest

from fedpatrol.core.cells import (
    Codebook,
    HotCells,
    cell_profile,
    fit_codebook,
    fit_scaler,
)
from fedpatrol.types import (
    CellCount,
    DataIntegrityError,
    FlowMatrix,
    Seed,
)


def benign_pools(sites: int = 3, flows: int = 100) -> list[FlowMatrix]:
    generator = np.random.default_rng(5)
    return [generator.normal(loc=site, size=(flows, 4)).astype(np.float32) for site in range(sites)]


@cache
def shared_codebook() -> Codebook:
    return fit_codebook(benign_pools(), Seed(1))


def test_codebook_marks_the_expected_share_of_benign_flows_as_outer() -> None:
    codebook = shared_codebook()
    cells = codebook.assign(np.concatenate(benign_pools()))
    assert codebook.cell_count == 64
    assert cells.min() >= 0
    assert cells.max() < 64
    assert np.mean(cells >= 32) == pytest.approx(0.05, abs=0.005)


def test_cells_follow_the_nearest_centroid_without_rescaling() -> None:
    codebook = shared_codebook()
    flows = np.random.default_rng(2).normal(scale=4, size=(150, 4)).astype(np.float32)
    distances = np.linalg.norm(
        flows[:, None].astype(np.float64) - codebook.centroids[None].astype(np.float64), axis=2
    )
    expected = distances.argmin(axis=1) + 32 * (distances.min(axis=1) > codebook.core_radius)
    np.testing.assert_array_equal(codebook.assign(flows), expected)
    np.testing.assert_array_equal(codebook.assign(codebook.centroids), np.arange(32))


def test_codebook_is_reproducible_and_skips_sites_with_too_few_flows() -> None:
    pools = [*benign_pools(), np.zeros((3, 4), dtype=np.float32)]
    repeated = fit_codebook(pools, Seed(1))
    np.testing.assert_array_equal(repeated.centroids, shared_codebook().centroids)
    with pytest.raises(DataIntegrityError):
        fit_codebook(pools[-1:], Seed(1))


def test_a_tiny_federation_gets_fewer_cells() -> None:
    codebook = fit_codebook(benign_pools(sites=1, flows=10), Seed(0))
    assert codebook.cell_count == 4
    assert codebook.assign(np.zeros((0, 4), dtype=np.float32)).shape == (0,)


def test_codebook_merges_duplicate_site_centroids() -> None:
    identical = benign_pools(sites=1, flows=40)[0]
    codebook = fit_codebook([identical, identical.copy()], Seed(0))
    assert codebook.cell_count > 0
    assert np.isfinite(codebook.centroids).all()


def test_profile_gives_empty_cells_a_positive_share() -> None:
    profile = cell_profile(np.array([0, 0, 2]), CellCount(4))
    np.testing.assert_allclose(profile, np.array([2.5, 0.5, 1.5, 0.5]) / 5)
    np.testing.assert_allclose(cell_profile(np.array([], dtype=np.int64), CellCount(4)), 0.25)


def test_hot_cells_fade_and_limit_the_votes_of_each_site() -> None:
    hot = HotCells(CellCount(3))
    nothing = np.zeros((1, 3))
    hot.update(np.array([[1000.0, 1.0, 0.0]]), nothing)
    np.testing.assert_array_equal(hot.mask(), [False, False, False])
    hot.update(np.array([[1000.0, 1000.0, 0.0]]), nothing)
    np.testing.assert_array_equal(hot.mask(), [False, False, False])
    hot.update(np.array([[1000.0, 1.0, 0.0]]), nothing)
    np.testing.assert_array_equal(hot.mask(), [True, True, False])
    hot.update(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]), np.zeros((2, 3)))
    np.testing.assert_array_equal(hot.mask(), [True, True, True])
    assert hot.mask()[2]
    hot.update(nothing, np.array([[9.0, 9.0, 9.0]]))
    rounds = 1
    while hot.mask()[0]:
        hot.update(nothing, nothing)
        rounds += 1
    assert rounds > 1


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
