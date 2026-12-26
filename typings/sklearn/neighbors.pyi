from typing import Self

import numpy as np
from numpy.typing import NDArray

class NearestNeighbors:
    def __init__(self, *, n_neighbors: int, algorithm: str, n_jobs: int) -> None: ...
    def fit(self, samples: NDArray[np.float64], /) -> Self: ...
    def kneighbors(
        self, samples: NDArray[np.float64], /
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]: ...
