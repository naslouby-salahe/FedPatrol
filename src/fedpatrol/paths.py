import os
from datetime import datetime
from pathlib import Path

from fedpatrol.config import study_config
from fedpatrol.types import (
    ArtifactName,
    Dataset,
    DirectoryName,
    FileName,
    GitRecord,
    LogFileFormat,
    SourcePattern,
)


def raw_source(dataset: Dataset) -> Path:
    return Path(DirectoryName.DATA) / DirectoryName.RAW / study_config().raw_sources[dataset]


def doctor_report_path() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.REPORTS / ArtifactName.DOCTOR_REPORT


def partial_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}{ArtifactName.PARTIAL_SUFFIX}")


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
