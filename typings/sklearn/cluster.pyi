from typing import Self

import numpy as np
from numpy.typing import NDArray

class KMeans:
    cluster_centers_: NDArray[np.float32]
    labels_: NDArray[np.int32]
    def __init__(self, *, n_clusters: int, n_init: int, random_state: int) -> None: ...
    def fit(self, samples: NDArray[np.float32], *, sample_weight: NDArray[np.float64]) -> Self: ...
    def fit_predict(self, samples: NDArray[np.float64]) -> NDArray[np.int32]: ...

class MiniBatchKMeans:
    cluster_centers_: NDArray[np.float32]
    labels_: NDArray[np.int32]
    def __init__(
        self, *, n_clusters: int, n_init: int, batch_size: int, random_state: int
    ) -> None: ...
    def fit(self, samples: NDArray[np.float32]) -> Self: ...
    def fit_predict(self, samples: NDArray[np.float32]) -> NDArray[np.int32]: ...
