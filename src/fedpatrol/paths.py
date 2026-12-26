import os
from datetime import datetime
from pathlib import Path

from fedpatrol.config import study_config
from fedpatrol.types import (
    ArtifactName,
    CachedStage,
    Dataset,
    DirectoryName,
    FamilySplit,
    FileDigest,
    FileName,
    GitRecord,
    LogFileFormat,
    PaperFile,
    PublicationArea,
    SourcePattern,
    Study,
)


def raw_source(dataset: Dataset) -> Path:
    return Path(DirectoryName.DATA) / DirectoryName.RAW / study_config().raw_sources[dataset]


def raw_tables(dataset: Dataset) -> tuple[Path, ...]:
    source = raw_source(dataset)
    if source.is_file():
        return (source,)
    return tuple(sorted(source.rglob(SourcePattern.TRAFFIC_TABLE)))


def edge_sensor_tables() -> tuple[Path, ...]:
    folder = raw_source(Dataset.EDGE_IIOT) / DirectoryName.EDGE_NORMAL_TRAFFIC
    return tuple(sorted(folder.rglob(SourcePattern.TRAFFIC_TABLE)))


def edge_attack_tables() -> tuple[Path, ...]:
    folder = raw_source(Dataset.EDGE_IIOT) / DirectoryName.EDGE_ATTACK_TRAFFIC
    return tuple(sorted(folder.glob(SourcePattern.TRAFFIC_TABLE)))


def prepared_arrays_path(dataset: Dataset) -> Path:
    name = f"{dataset}{ArtifactName.ARRAYS_SUFFIX}"
    return Path(DirectoryName.DATA) / DirectoryName.PREPARED / name


def prepared_manifest_path(dataset: Dataset) -> Path:
    return prepared_arrays_path(dataset).with_suffix(ArtifactName.RECORD_SUFFIX)


def query_spill_directory() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.SPILL


def doctor_report_path() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.REPORTS / ArtifactName.DOCTOR_REPORT


def gate_report_path() -> Path:
    return doctor_report_path().with_name(ArtifactName.GATE_REPORT)


def partial_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}{ArtifactName.PARTIAL_SUFFIX}")


def cached_record_path(stage: CachedStage, key: FileDigest) -> Path:
    directory = Path(DirectoryName.OUTPUTS) / DirectoryName.CACHE / stage
    return directory / f"{key}{ArtifactName.RECORD_SUFFIX}"


def cached_arrays_path(stage: CachedStage, key: FileDigest) -> Path:
    return cached_record_path(stage, key).with_suffix(ArtifactName.ARRAYS_SUFFIX)


def publication_file(name: PaperFile) -> Path:
    return Path(DirectoryName.CONFIGS) / DirectoryName.PUBLICATION / name


def study_report_path(families: FamilySplit, study: Study) -> Path:
    name = f"{study}{ArtifactName.RECORD_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.STUDIES / families / name


def published_root(families: FamilySplit) -> Path:
    return Path(DirectoryName.RESULTS) / families


def published_artifact(
    root: Path, kind: DirectoryName, area: PublicationArea, name: FileName
) -> Path:
    return root / kind / area / name


def reserved_copy(working: Path) -> Path:
    return working / DirectoryName.BACKUP


def run_log_directory() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.LOGS


def run_log_path(started: datetime) -> Path:
    return run_log_directory() / started.strftime(LogFileFormat.RUN_STAMP)


def git_file(name: FileName | GitRecord) -> Path:
    return Path(DirectoryName.GIT) / name


def every_source_file() -> dict[FileName, Path]:
    root = Path(__file__).parent
    return {
        FileName(module.relative_to(root).as_posix()): module
        for module in sorted(root.rglob(SourcePattern.PYTHON))
    }


def experiment_source_files() -> dict[FileName, Path]:
    return {
        name: path
        for name, path in every_source_file().items()
        if Path(name).parts[0] != DirectoryName.REPORTING
    }


def dataset_source_files() -> dict[FileName, Path]:
    folder = Path(__file__).parent / DirectoryName.DATASETS
    return {name: path for name, path in every_source_file().items() if path.parent == folder}


def published_index(root: Path) -> Path:
    return root / ArtifactName.INDEX
