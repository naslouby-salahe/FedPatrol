import numpy as np

from fedpatrol.config import study_config
from fedpatrol.datasets.flows import (
    Capture,
    benign_counts,
    benign_flows,
    capture_flows,
    flow_features,
)
from fedpatrol.datasets.sites import AttackPool, MeasuredTraffic, PreparedDataset, assemble
from fedpatrol.paths import edge_attack_tables, edge_sensor_tables
from fedpatrol.types import Dataset, FamilyName, Share, SiteName


def load_edge_iiot() -> PreparedDataset:
    settings = study_config().datasets
    dataset = Dataset.EDGE_IIOT
    most_benign = settings.most_benign_flows[dataset]
    sensors = {
        SiteName(path.stem): capture_flows(Capture(path, dataset, None, most_benign))
        for path in edge_sensor_tables()
    }
    roles = settings.families[dataset]
    listed = (*roles.known, *roles.validation, *roles.test)
    captures = {
        FamilyName(path.stem.removesuffix("_attack")): path for path in edge_attack_tables()
    }
    attacks = {
        family: capture_flows(Capture(captures[family], dataset, family, most_benign))
        for family in listed
        if family in captures
    }
    counts = benign_counts(tuple(sensors.values()))
    nowhere = np.empty(0, dtype=np.str_)
    return assemble(
        MeasuredTraffic(
            dataset=dataset,
            features=flow_features(dataset),
            benign={name: benign_flows((found,)) for name, found in sensors.items()},
            attacks={family: AttackPool(found.rows, nowhere) for family, found in attacks.items()},
            duplicate_share=Share(1 - counts.unique / counts.observed),
        )
    )
