import itertools
from collections.abc import Mapping

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.datasets.flows import (
    Capture,
    CaptureFlows,
    benign_counts,
    benign_flows,
    capture_flows,
    family_flows,
    flow_features,
)
from fedpatrol.datasets.sites import MeasuredTraffic, PreparedDataset, assemble
from fedpatrol.paths import raw_tables
from fedpatrol.types import DataIntegrityError, Dataset, Share, SiteCount, SiteName


def _read_devices() -> Mapping[SiteName, CaptureFlows]:
    most_benign = study_config().datasets.most_benign_flows[Dataset.GOTHAM]
    return {
        SiteName(path.stem): capture_flows(Capture(path, Dataset.GOTHAM, None, most_benign))
        for path in raw_tables(Dataset.GOTHAM)
    }


def _by_kind(
    devices: Mapping[SiteName, CaptureFlows],
) -> Mapping[SiteName, tuple[CaptureFlows, ...]]:
    kinds: dict[SiteName, tuple[CaptureFlows, ...]] = {}
    for name, found in devices.items():
        kind = SiteName(name.rpartition("-")[0])
        kinds[kind] = (*kinds.get(kind, ()), found)
    return kinds


def _assemble_sites(
    sites: Mapping[SiteName, tuple[CaptureFlows, ...]],
    sources: Mapping[SiteName, tuple[CaptureFlows, ...]],
) -> PreparedDataset:
    roles = study_config().datasets.families[Dataset.GOTHAM]
    counts = benign_counts([found for captures in sites.values() for found in captures])
    return assemble(
        MeasuredTraffic(
            dataset=Dataset.GOTHAM,
            features=flow_features(Dataset.GOTHAM),
            benign={name: benign_flows(captures) for name, captures in sites.items()},
            attacks={
                family: family_flows(sources, family)
                for family in (*roles.known, *roles.validation, *roles.test)
            },
            duplicate_share=Share(1 - counts.unique / counts.observed),
        )
    )


def load_gotham() -> PreparedDataset:
    kinds = _by_kind(_read_devices())
    return _assemble_sites(kinds, kinds)


def device_sites(count: SiteCount) -> PreparedDataset:
    settings = study_config().datasets
    devices = {name: (found,) for name, found in _read_devices().items()}
    usable = [
        name
        for name, captures in devices.items()
        if benign_counts(captures).unique >= settings.fewest_benign_flows
    ]
    if count > len(usable):
        raise DataIntegrityError(
            f"{count} sites were requested; {len(usable)} Gotham devices have enough benign flows"
        )
    ranks = np.random.default_rng(settings.partition_seed).permutation(len(usable))
    chosen = tuple(itertools.compress(usable, ranks < count))
    return _assemble_sites({name: devices[name] for name in chosen}, devices)
