from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .sparse import csr_array

class _Constraints:
    marginals: NDArray[np.float64]

class _Solution:
    success: bool
    message: str
    fun: float
    x: NDArray[np.float64]
    ineqlin: _Constraints

def linprog(
    costs: NDArray[np.float64],
    rows: csr_array,
    limits: NDArray[np.float64],
    /,
    *,
    bounds: NDArray[np.float64],
    method: str,
) -> _Solution: ...
def minimize(
    objective: Callable[[NDArray[np.float64]], float],
    start: NDArray[np.float64],
    /,
    *,
    jac: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    method: str,
    bounds: Sequence[tuple[float, float]],
    constraints: Mapping[str, str | Callable[[NDArray[np.float64]], NDArray[np.float64]]],
    options: Mapping[str, float],
) -> _Solution: ...
