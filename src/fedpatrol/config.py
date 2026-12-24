from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Self

import yaml
from pydantic import ValidationError, model_validator

from fedpatrol.types import (
    ArtifactName,
    CallCount,
    ConfigurationError,
    Dataset,
    DirectoryName,
    FileName,
    FrozenRecord,
    IntervalSeconds,
    LogRetention,
    TextEncoding,
)


class RuntimeSettings(FrozenRecord):
    report_every_seconds: IntervalSeconds
    calls_logged_in_full: CallCount
    kept_run_logs: LogRetention


class StudyConfig(FrozenRecord):
    raw_sources: Mapping[Dataset, FileName]

    @model_validator(mode="after")
    def every_dataset_has_a_source(self) -> Self:
        missing = sorted(set(Dataset) - set(self.raw_sources))
        if missing:
            raise ValueError(f"raw_sources lacks {missing}")
        return self


def load_config[Record: FrozenRecord](path: Path, model: type[Record]) -> Record:
    try:
        text = path.read_text(encoding=TextEncoding.UTF8)
        return model.model_validate(yaml.safe_load(text))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigurationError(f"Invalid configuration {path}: {error}") from error


def study_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.STUDY_CONFIG


def runtime_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.RUNTIME_CONFIG


@cache
def runtime_settings() -> RuntimeSettings:
    return load_config(runtime_config_path(), RuntimeSettings)


@cache
def study_config() -> StudyConfig:
    return load_config(study_config_path(), StudyConfig)
