import numpy as np
from numpy.typing import NDArray

class WilcoxonResult:
    pvalue: np.float64

def wilcoxon(x: NDArray[np.float64], *, alternative: str, method: str) -> WilcoxonResult: ...
