from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import DataIntegrityError, FeatureVector, FlowMatrix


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
