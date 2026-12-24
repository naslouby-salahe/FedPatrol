import numpy as np
from numpy.typing import NDArray

class csr_array:
    def __init__(
        self,
        entries: tuple[NDArray[np.float64], tuple[NDArray[np.int64], NDArray[np.int64]]],
        *,
        shape: tuple[int, int],
    ) -> None: ...
