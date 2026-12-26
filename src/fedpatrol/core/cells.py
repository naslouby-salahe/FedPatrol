from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    CellCount,
    CellCounts,
    CellMask,
    CellRadius,
    CellRates,
    CellVector,
    DataIntegrityError,
    FeatureVector,
    FlowMatrix,
    ScoreVector,
    Seed,
    SiteCellMatrix,
)


@dataclass(frozen=True, slots=True)
class _Nearest:
    centroids: CellVector
    distances: ScoreVector


@dataclass(frozen=True, slots=True)
class _SiteClusters:
    centroids: FlowMatrix
    flow_counts: CellCounts


def _find_nearest(flows: FlowMatrix, centroids: FlowMatrix) -> _Nearest:
    flow_norms = np.square(flows).sum(axis=1, keepdims=True)
    centroid_norms = np.square(centroids).sum(axis=1)
    squared = np.maximum(flow_norms + centroid_norms - 2 * (flows @ centroids.T), 0)
    nearest = squared.argmin(axis=1)
    distances = np.sqrt(squared[np.arange(len(flows)), nearest])
    return _Nearest(nearest, distances.astype(np.float64))


@dataclass(frozen=True, slots=True)
class Codebook:
    centroids: FlowMatrix
    core_radius: CellRadius

    @property
    def cell_count(self) -> CellCount:
        return CellCount(2 * len(self.centroids))

    def assign(self, flows: FlowMatrix) -> CellVector:
        nearest = _find_nearest(flows, self.centroids)
        is_outer = nearest.distances > self.core_radius
        return nearest.centroids + len(self.centroids) * is_outer


def _cluster_site(pool: FlowMatrix, seed: Seed) -> _SiteClusters:
    from sklearn.cluster import MiniBatchKMeans

    settings = study_config().cells
    clusters = min(settings.site_centroids, max(2, len(pool) // settings.flows_per_site_centroid))
    fitted = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=seed,
        n_init=settings.site_restarts,
        batch_size=min(settings.batch_size, len(pool)),
    ).fit(pool)
    counts = np.bincount(fitted.labels_, minlength=clusters).astype(np.float64)
    is_filled = counts > 0
    return _SiteClusters(fitted.cluster_centers_[is_filled], counts[is_filled])


def fit_codebook(pools: Sequence[FlowMatrix], seed: Seed) -> Codebook:
    from sklearn.cluster import KMeans

    settings = study_config().cells
    sites = [
        _cluster_site(pool, Seed(seed + index))
        for index, pool in enumerate(pools)
        if len(pool) >= settings.fewest_site_flows
    ]
    if not sites:
        raise DataIntegrityError("No site has enough benign flows to build the codebook")
    uploaded = np.concatenate([site.centroids for site in sites])
    weights = np.concatenate([site.flow_counts for site in sites])
    unique_rows, inverse = np.unique(uploaded + 0.0, axis=0, return_inverse=True)
    merged_weights = np.bincount(inverse, weights=weights).astype(np.float64)
    fitted = KMeans(
        n_clusters=min(settings.centroids, len(unique_rows)),
        random_state=seed,
        n_init=settings.server_restarts,
    ).fit(unique_rows, sample_weight=merged_weights)
    centroids = fitted.cluster_centers_.astype(np.float32)
    distances = np.concatenate([_find_nearest(pool, centroids).distances for pool in pools])
    return Codebook(centroids, CellRadius(np.quantile(distances, settings.core_share)))


def cell_profile(cells: CellVector, count: CellCount) -> CellRates:
    smoothed = np.bincount(cells, minlength=count) + study_config().cells.profile_smoothing
    return smoothed / smoothed.sum()


class HotCells:
    def __init__(self, count: CellCount) -> None:
        self._malicious: CellCounts = np.zeros(count, dtype=np.float64)
        self._benign: CellCounts = np.zeros(count, dtype=np.float64)

    def update(self, malicious: SiteCellMatrix, benign: SiteCellMatrix) -> None:
        settings = study_config().hot_cells
        limit = settings.largest_site_count
        self._malicious = settings.kept_share * self._malicious + np.clip(malicious, 0, limit).sum(
            axis=0
        )
        self._benign = settings.kept_share * self._benign + np.clip(benign, 0, limit).sum(axis=0)

    def mask(self) -> CellMask:
        settings = study_config().hot_cells
        verdicts = self._malicious + self._benign
        is_frequent = self._malicious >= settings.fewest_malicious
        return is_frequent & (self._malicious >= settings.least_malicious_share * verdicts)


@dataclass(frozen=True, slots=True)
class FlowScaler:
    centre: FeatureVector
    spread: FeatureVector

    def apply(self, flows: FlowMatrix) -> FlowMatrix:
        limit = study_config().scaling.largest_scaled_value
        scaled = (flows - self.centre) / self.spread
        return np.clip(scaled, -limit, limit).astype(np.float32)


def fit_scaler(pools: Sequence[FlowMatrix]) -> FlowScaler:
    filled = [pool for pool in pools if len(pool)]
    if not filled:
        raise DataIntegrityError("No site has benign flows to fit the scaler")
    settings = study_config().scaling
    sizes = np.array([len(pool) for pool in filled], dtype=np.float64)
    shares = sizes / sizes.sum(keepdims=True)
    lower = np.stack([np.quantile(pool, settings.lower_quartile, axis=0) for pool in filled])
    upper = np.stack([np.quantile(pool, settings.upper_quartile, axis=0) for pool in filled])
    medians = np.stack([np.median(pool, axis=0) for pool in filled])
    centre = shares @ medians
    spread = shares @ (upper - lower)
    return FlowScaler(
        centre=centre.astype(np.float32),
        spread=np.where(spread < settings.smallest_spread, 1, spread).astype(np.float32),
    )
