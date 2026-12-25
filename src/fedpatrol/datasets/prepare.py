from collections.abc import Mapping, Sequence
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from fedpatrol.config import study_config
from fedpatrol.datasets.edge_iiot import load_edge_iiot
from fedpatrol.datasets.flows import SourceStamp, source_stamp
from fedpatrol.datasets.gotham import load_gotham
from fedpatrol.datasets.nbaiot import load_nbaiot
from fedpatrol.datasets.sites import PreparedDataset, SiteFlows
from fedpatrol.datasets.ton_iot import load_ton_iot
from fedpatrol.paths import (
    dataset_source_files,
    prepared_arrays_path,
    prepared_manifest_path,
    raw_source,
    raw_tables,
)
from fedpatrol.runtime.logs import emit, stage
from fedpatrol.runtime.storage import (
    file_digest,
    fingerprint,
    sources_fingerprint,
    write_arrays,
    write_record,
)
from fedpatrol.types import (
    ArrayName,
    DataIntegrityError,
    Dataset,
    FailureDetail,
    FamilyName,
    FeatureName,
    FileDigest,
    FlowMatrix,
    FlowPart,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
    Share,
    SiteCount,
    SiteName,
    StoredArray,
)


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
