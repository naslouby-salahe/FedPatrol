import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    DishonestCount,
    InvalidValueError,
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


def add_false_counts(
    malicious: SiteCellMatrix, dishonest: SiteMask, generator: np.random.Generator
) -> SiteCellMatrix:
    claimed = generator.integers(np.size(malicious, axis=1), size=len(malicious))
    reported = malicious.copy()
    reported[dishonest, claimed[dishonest]] += study_config().attacks.false_malicious_flows
    return reported
