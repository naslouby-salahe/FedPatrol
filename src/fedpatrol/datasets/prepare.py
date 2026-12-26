import itertools
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from fedpatrol.config import (
    DatasetSettings,
    ScalingSettings,
    study_config,
)
from fedpatrol.core.cells import fit_scaler
from fedpatrol.datasets.flows import (
    AttackPool,
    Capture,
    CaptureFlows,
    MeasuredTraffic,
    PreparedDataset,
    SiteFlows,
    SourceStamp,
    assemble,
    benign_counts,
    benign_flows,
    capture_flows,
    compress,
    configure_query_db,
    family_flows,
    first_occurrences,
    flow_features,
    source_stamp,
    without_gaps,
)
from fedpatrol.paths import (
    dataset_source_files,
    edge_attack_tables,
    edge_sensor_tables,
    prepared_arrays_path,
    prepared_manifest_path,
    raw_source,
    raw_tables,
)
from fedpatrol.runtime.execution import (
    file_digest,
    fingerprint,
    reuse_arrays,
    sources_fingerprint,
    write_arrays,
    write_record,
)
from fedpatrol.runtime.logs import (
    emit,
    stage,
    step,
)
from fedpatrol.types import (
    ArrayName,
    ArtifactName,
    CachedStage,
    CategoryName,
    CellVector,
    Concentration,
    DataIntegrityError,
    Dataset,
    FailureDetail,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    FileDigest,
    FlowCount,
    FlowMatrix,
    FlowPart,
    FrozenRecord,
    HostField,
    LabelTexts,
    LogEvent,
    LogField,
    LogLevel,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
    SiteName,
    StoredArray,
    TrafficLabel,
)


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


def _gotham_sites(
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
    return _gotham_sites(kinds, kinds)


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
    return _gotham_sites({name: devices[name] for name in chosen}, devices)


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


def _nbaiot_attack_pools(paths: tuple[Path, ...]) -> Mapping[FamilyName, AttackPool]:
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
            attacks=_nbaiot_attack_pools(
                tuple(path for path in tables if path.parent.parent in folders)
            ),
            duplicate_share=Share(1 - unique / observed),
        )
    )


@dataclass(frozen=True, slots=True)
class HostTraffic:
    rows: FeatureMatrix
    hosts: LabelTexts
    families: LabelTexts


def host_features() -> tuple[FeatureName, ...]:
    settings = study_config().datasets.hosts
    return (
        *settings.measures,
        *(FeatureName(f"protocol_{name}") for name in settings.protocols),
        *(FeatureName(f"service_{name}") for name in settings.services),
        *(FeatureName(f"state_{name}") for name in settings.connection_states),
    )


def _indicators(values: LabelTexts, categories: tuple[CategoryName, ...]) -> FeatureMatrix:
    present = [np.char.find(values, f";{category};") >= 0 for category in categories]
    return np.column_stack(present).astype(np.float64)


@step
def read_host_traffic() -> HostTraffic:
    import duckdb

    settings = study_config().datasets.hosts
    with duckdb.connect() as db:
        configure_query_db(db)
        db.execute("set variable source = ?", [raw_source(Dataset.TON_IOT).as_posix()])
        db.execute("set variable measures = ?", [list(settings.measures)])
        db.execute("""
            create temp view traffic as
            select
                src_ip as host,
                if(label = '0', 'benign', type) as family,
                concat(';', proto, ';') as protocol,
                concat(';', service, ';') as service,
                concat(';', conn_state, ';') as state,
                coalesce(try_cast(columns(
                    name -> list_contains(getvariable('measures'), name)
                ) as double), 0)
            from read_csv(getvariable('source'), all_varchar = true, header = true)
        """)
        table = db.table("traffic").fetchnumpy()
    measures = np.column_stack(
        [np.asarray(table[name], dtype=np.float64) for name in settings.measures]
    )
    categories = [
        _indicators(np.asarray(table[HostField.PROTOCOL], np.str_), settings.protocols),
        _indicators(np.asarray(table[HostField.SERVICE], np.str_), settings.services),
        _indicators(np.asarray(table[HostField.STATE], np.str_), settings.connection_states),
    ]
    return HostTraffic(
        rows=np.column_stack([without_gaps(measures), *categories]),
        hosts=np.asarray(table[HostField.HOST], dtype=np.str_),
        families=np.asarray(table[HostField.FAMILY], dtype=np.str_),
    )


def _shuffled(rows: FeatureMatrix, seed: Seed, position: SiteIndex) -> FeatureMatrix:
    return np.random.default_rng([seed, position]).permutation(rows)


def _ton_iot_attack_pools(traffic: HostTraffic) -> dict[FamilyName, AttackPool]:
    settings = study_config().datasets
    roles = settings.families[Dataset.TON_IOT]
    pools: dict[FamilyName, AttackPool] = {}
    for position, family in enumerate((*roles.known, *roles.validation, *roles.test)):
        rows = traffic.rows[np.char.equal(traffic.families, family)]
        unique = rows[first_occurrences(rows)]
        order = SiteIndex(settings.hosts.hosts + position)
        shuffled = _shuffled(unique, settings.partition_seed, order)
        kept = shuffled[: settings.hosts.most_attacks_per_family]
        pools[family] = AttackPool(kept, np.empty(0, dtype=np.str_))
    return pools


def _ton_iot_sites(
    traffic: HostTraffic, sites: Mapping[SiteName, FeatureMatrix], duplicate_share: Share
) -> PreparedDataset:
    settings = study_config().datasets
    most_benign = settings.most_benign_flows[Dataset.TON_IOT]
    benign = {
        name: _shuffled(rows[:most_benign], settings.partition_seed, SiteIndex(position))
        for position, (name, rows) in enumerate(sites.items())
    }
    return assemble(
        MeasuredTraffic(
            dataset=Dataset.TON_IOT,
            features=host_features(),
            benign=benign,
            attacks=_ton_iot_attack_pools(traffic),
            duplicate_share=duplicate_share,
        )
    )


def load_ton_iot() -> PreparedDataset:
    traffic = read_host_traffic()
    is_benign = np.char.equal(traffic.families, TrafficLabel.BENIGN)
    benign_rows = traffic.rows[is_benign]
    hosts, inverse = np.unique(traffic.hosts[is_benign], return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    cuts = np.flatnonzero(np.diff(inverse[order])) + 1
    groups = np.split(order, cuts) if len(order) else []
    unique: dict[SiteName, FeatureMatrix] = {}
    for index, group in zip(range(len(hosts)), groups, strict=True):
        host = SiteName(f"{hosts[index]}")
        rows = benign_rows[group]
        unique[host] = rows[first_occurrences(rows)]
    largest = sorted(unique, key=lambda name: (-len(unique[name]), name))
    chosen = {name: unique[name] for name in largest[: study_config().datasets.hosts.hosts]}
    kept = sum(len(rows) for rows in unique.values())
    return _ton_iot_sites(traffic, chosen, Share(1 - kept / np.count_nonzero(is_benign)))


def _behaviour_modes(rows: FeatureMatrix, seed: Seed) -> CellVector:
    from sklearn.cluster import MiniBatchKMeans

    settings = study_config().datasets.mixture
    flows = compress(rows)
    clusters = MiniBatchKMeans(
        n_clusters=settings.modes,
        random_state=seed,
        n_init=settings.restarts,
        batch_size=settings.batch_size,
    )
    return np.asarray(clusters.fit_predict(fit_scaler([flows]).apply(flows)), dtype=np.int64)


def _deal_flows(
    modes: CellVector, concentration: Concentration, seed: Seed, count: SiteCount
) -> CellVector:
    generator = np.random.default_rng(seed)
    owners = np.zeros(len(modes), dtype=np.int64)
    for mode in range(study_config().datasets.mixture.modes):
        members = generator.permutation(np.flatnonzero(np.equal(modes, mode)))
        shares = generator.dirichlet(np.full(count, concentration))
        owners[members] = np.repeat(np.arange(count), generator.multinomial(len(members), shares))
    return owners


class MixtureInputs(FrozenRecord):
    source: SourceStamp
    concentration: Concentration
    seed: Seed
    site_count: SiteCount
    datasets: DatasetSettings
    scaling: ScalingSettings


def _mixture_arrays(
    traffic: HostTraffic, concentration: Concentration, seed: Seed, count: SiteCount
) -> dict[ArrayName, StoredArray]:
    benign = traffic.rows[np.char.equal(traffic.families, TrafficLabel.BENIGN)]
    unique = benign[first_occurrences(benign)]
    owners = _deal_flows(_behaviour_modes(unique, seed), concentration, seed, count)
    return {
        ArrayName(HostField.STATE): owners,
        ArrayName(HostField.HOST): unique,
        ArrayName(HostField.FAMILY): np.array([len(benign)], dtype=np.int64),
    }


def mixed_sites(concentration: Concentration, seed: Seed, count: SiteCount) -> PreparedDataset:
    traffic = read_host_traffic()
    settings = study_config()
    inputs = MixtureInputs(
        source=source_stamp(raw_source(Dataset.TON_IOT)),
        concentration=concentration,
        seed=seed,
        site_count=count,
        datasets=settings.datasets,
        scaling=settings.scaling,
    )
    cached = reuse_arrays(
        CachedStage.MIXTURES,
        inputs,
        lambda: _mixture_arrays(traffic, concentration, seed, count),
    )
    owners = np.asarray(cached[ArrayName(HostField.STATE)], dtype=np.int64)
    unique = np.asarray(cached[ArrayName(HostField.HOST)], dtype=np.float64)
    total = np.asarray(cached[ArrayName(HostField.FAMILY)], dtype=np.int64).item()
    generator = np.random.default_rng([seed, count])
    sites = {
        SiteName(f"mixture_{index}"): generator.permutation(unique[owners == index])
        for index in range(count)
    }
    return _ton_iot_sites(traffic, sites, Share(1 - len(unique) / total))


class PreparationInputs(FrozenRecord):
    dataset: Dataset
    sources: tuple[SourceStamp, ...]
    settings: FileDigest
    code: FileDigest


class PreparedManifest(FrozenRecord):
    inputs: FileDigest
    arrays: FileDigest
    features: tuple[FeatureName, ...]
    sites: tuple[SiteName, ...]
    families: tuple[FamilyName, ...]
    traced_families: tuple[FamilyName, ...]
    known_families: tuple[FamilyName, ...]
    validation_families: tuple[FamilyName, ...]
    test_families: tuple[FamilyName, ...]
    duplicate_share: Share


@stage
def require_raw_sources() -> tuple[Dataset, ...]:
    missing = [f"{raw_source(dataset)}" for dataset in Dataset if not raw_source(dataset).exists()]
    if missing:
        raise DataIntegrityError(f"Raw data is missing: {missing}")
    for dataset in Dataset:
        emit(LogLevel.INFO, LogEvent.DATASET_FOUND, {LogField.DATASET: dataset})
    return tuple(Dataset)


def _current_inputs(dataset: Dataset) -> FileDigest:
    tables = raw_tables(dataset)
    if not tables:
        raise DataIntegrityError(f"Raw data is missing: {raw_source(dataset)}")
    return fingerprint(
        PreparationInputs(
            dataset=dataset,
            sources=tuple(source_stamp(path) for path in tables),
            settings=fingerprint(study_config().datasets),
            code=sources_fingerprint(dataset_source_files()),
        )
    )


def _array_name(part: FlowPart, owner: SiteName | FamilyName) -> ArrayName:
    return ArrayName(f"{part}:{owner}")


def _named_arrays(prepared: PreparedDataset) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        _array_name(FlowPart.ATTACK, family): flows for family, flows in prepared.attacks.items()
    }
    for family, origins in prepared.attack_origins.items():
        arrays[_array_name(FlowPart.ORIGIN, family)] = origins
    for site in prepared.sites:
        arrays[_array_name(FlowPart.BOOTSTRAP, site.name)] = site.bootstrap
        arrays[_array_name(FlowPart.THRESHOLD, site.name)] = site.threshold
        arrays[_array_name(FlowPart.STREAM, site.name)] = site.stream
        arrays[_array_name(FlowPart.TEST, site.name)] = site.test
    return arrays


def _store(prepared: PreparedDataset, inputs: FileDigest) -> None:
    path = prepared_arrays_path(prepared.dataset)
    write_arrays(path, _named_arrays(prepared))
    manifest = PreparedManifest(
        inputs=inputs,
        arrays=file_digest(path),
        features=prepared.features,
        sites=tuple(site.name for site in prepared.sites),
        families=tuple(prepared.attacks),
        traced_families=tuple(prepared.attack_origins),
        known_families=prepared.known_families,
        validation_families=prepared.validation_families,
        test_families=prepared.test_families,
        duplicate_share=prepared.duplicate_share,
    )
    write_record(prepared_manifest_path(prepared.dataset), manifest)


def _flows(
    arrays: Mapping[ArrayName, StoredArray], part: FlowPart, owner: SiteName | FamilyName
) -> FlowMatrix:
    return np.asarray(arrays[_array_name(part, owner)], dtype=np.float32)


def _read_arrays(dataset: Dataset, manifest: PreparedManifest) -> PreparedDataset:
    path = prepared_arrays_path(dataset)
    if file_digest(path) != manifest.arrays:
        raise DataIntegrityError(f"{path} does not match its manifest")
    with path.open("rb") as handle, NpzFile(handle, allow_pickle=False) as archive:
        arrays = {ArrayName(name): archive[name] for name in archive.files}
    return PreparedDataset(
        dataset=dataset,
        features=manifest.features,
        sites=tuple(
            SiteFlows(
                name=name,
                bootstrap=_flows(arrays, FlowPart.BOOTSTRAP, name),
                threshold=_flows(arrays, FlowPart.THRESHOLD, name),
                stream=_flows(arrays, FlowPart.STREAM, name),
                test=_flows(arrays, FlowPart.TEST, name),
            )
            for name in manifest.sites
        ),
        attacks={family: _flows(arrays, FlowPart.ATTACK, family) for family in manifest.families},
        attack_origins={
            family: np.asarray(arrays[_array_name(FlowPart.ORIGIN, family)], dtype=np.str_)
            for family in manifest.traced_families
        },
        known_families=manifest.known_families,
        validation_families=manifest.validation_families,
        test_families=manifest.test_families,
        duplicate_share=manifest.duplicate_share,
    )


def _stored(dataset: Dataset, inputs: FileDigest) -> PreparedDataset | None:
    path = prepared_manifest_path(dataset)
    if not path.is_file():
        return None
    try:
        manifest = PreparedManifest.model_validate_json(path.read_bytes())
        return _read_arrays(dataset, manifest) if manifest.inputs == inputs else None
    except (
        EOFError,
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        DataIntegrityError,
    ) as error:
        fields = {
            LogField.DATASET: dataset,
            LogField.DETAIL: FailureDetail(f"{path}: {type(error).__name__}: {error}"),
        }
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, fields)
        return None


def _load(dataset: Dataset) -> PreparedDataset:
    match dataset:
        case Dataset.TON_IOT:
            return load_ton_iot()
        case Dataset.NBAIOT:
            return load_nbaiot()
        case Dataset.EDGE_IIOT:
            return load_edge_iiot()
        case Dataset.GOTHAM:
            return load_gotham()


@stage
def prepare_dataset(dataset: Dataset) -> PreparedDataset:
    inputs = _current_inputs(dataset)
    prepared = _stored(dataset, inputs)
    if prepared is None:
        prepared = _load(dataset)
        _store(prepared, inputs)
    fields = {
        LogField.DATASET: dataset,
        LogField.SITES: SiteCount(len(prepared.sites)),
    }
    emit(LogLevel.INFO, LogEvent.DATASET_PREPARED, fields)
    return prepared


@stage
def prepare_all(chosen: Sequence[Dataset]) -> None:
    for dataset in chosen:
        _ = prepare_dataset(dataset)
