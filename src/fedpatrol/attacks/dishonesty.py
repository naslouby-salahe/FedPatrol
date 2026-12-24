from collections.abc import Sequence

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    CellCount,
    CellVector,
    DishonestCount,
    InvalidValueError,
    SiteCellMask,
    SiteCellMatrix,
    SiteCount,
    SiteMask,
)


def dishonest_sites(
    sites: SiteCount, count: DishonestCount, generator: np.random.Generator
) -> SiteMask:
    if count > sites:
        raise InvalidValueError(f"{count} dishonest sites do not fit in {sites} sites")
    return generator.permutation(sites) < count


def overclaimed_cells(
    dishonest: SiteMask, attacked: Sequence[CellVector], cells: CellCount
) -> SiteCellMask:
    is_attacked = np.bincount(np.concatenate(attacked), minlength=cells) > 0
    return dishonest[:, None] & is_attacked


def add_false_counts(
    malicious: SiteCellMatrix, dishonest: SiteMask, generator: np.random.Generator
) -> SiteCellMatrix:
    claimed = generator.integers(np.size(malicious, axis=1), size=len(malicious))
    reported = malicious.copy()
    reported[dishonest, claimed[dishonest]] += study_config().attacks.false_malicious_flows
    return reported
