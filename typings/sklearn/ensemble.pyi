from typing import Self

import numpy as np
from numpy.typing import NDArray

class HistGradientBoostingClassifier:
    def __init__(
        self,
        *,
        max_iter: int,
        learning_rate: float,
        early_stopping: bool,
        random_state: int,
    ) -> None: ...
    def fit(self, samples: NDArray[np.float32], targets: NDArray[np.bool_]) -> Self: ...
    def decision_function(self, samples: NDArray[np.float32]) -> NDArray[np.float64]: ...
