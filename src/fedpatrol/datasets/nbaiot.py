from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.datasets.sites import (
    AttackPool,
    MeasuredTraffic,
    PreparedDataset,
    assemble,
    configure_query_db,
    first_occurrences,
    without_gaps,
)
from fedpatrol.paths import raw_tables
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    ArtifactName,
    DataIntegrityError,
    Dataset,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    FlowCount,
    LabelTexts,
    Share,
    SiteName,
)


@dataclass(frozen=True, slots=True)
class DeviceTable:
    features: tuple[FeatureName, ...]
    rows: FeatureMatrix


@step
def _read_table(path: Path, most_flows: FlowCount) -> DeviceTable:
    import duckdb

    limit = FlowCount(most_flows * study_config().datasets.devices.rows_read_per_kept_flow)
    with duckdb.connect() as db:
        configure_query_db(db)
        db.execute("set variable source = ?", [path.as_posix()])
        db.execute("set variable most_rows = ?", [limit])
        table = db.sql("""
            select * from read_csv(getvariable('source'), header = true)
            limit getvariable('most_rows')
        """).fetchnumpy()
    columns = [np.asarray(column, dtype=np.float64) for column in table.values()]
    return DeviceTable(
        features=tuple(FeatureName(name) for name in table),
        rows=without_gaps(np.column_stack(columns)),
    )


def _attack_pools(paths: tuple[Path, ...]) -> Mapping[FamilyName, AttackPool]:
    most_flows = study_config().datasets.devices.most_attacks_per_file
    grouped_rows: dict[FamilyName, list[FeatureMatrix]] = {}
    grouped_origins: dict[FamilyName, list[LabelTexts]] = {}
    for path in paths:
        botnet, _, _ = path.parent.name.partition("_")
        family = FamilyName(f"{botnet}_{path.stem}")
        rows = _read_table(path, most_flows).rows
        unique = rows[first_occurrences(rows)][:most_flows]
        origins = np.repeat(np.array([path.parent.parent.name], dtype=np.str_), len(unique))
        grouped_rows.setdefault(family, []).append(unique)
        grouped_origins.setdefault(family, []).append(origins)
    return {
        family: AttackPool(np.concatenate(parts), np.concatenate(grouped_origins[family]))
        for family, parts in grouped_rows.items()
    }


def load_nbaiot() -> PreparedDataset:
    tables = raw_tables(Dataset.NBAIOT)
    normal = [path for path in tables if path.name == ArtifactName.BENIGN_TRAFFIC]
    folders = {path.parent for path in normal}
    most_benign = study_config().datasets.most_benign_flows[Dataset.NBAIOT]
    devices = {SiteName(path.parent.name): _read_table(path, most_benign) for path in normal}
    layouts = {table.features for table in devices.values()}
    if len(layouts) != 1:
        raise DataIntegrityError(f"N-BaIoT devices have {len(layouts)} different column layouts")
    observed = sum(len(table.rows) for table in devices.values())
    unique = sum(len(first_occurrences(table.rows)) for table in devices.values())
    return assemble(
        MeasuredTraffic(
            dataset=Dataset.NBAIOT,
            features=layouts.pop(),
            benign={name: table.rows for name, table in devices.items()},
            attacks=_attack_pools(tuple(path for path in tables if path.parent.parent in folders)),
            duplicate_share=Share(1 - unique / observed),
        )
    )
