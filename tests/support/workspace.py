from collections.abc import Mapping
from pathlib import Path

import yaml

from fedpatrol.config import (
    runtime_config_path,
    runtime_settings,
    study_config,
    study_config_path,
)
from fedpatrol.paths import raw_source
from fedpatrol.types import Dataset

REPOSITORY_STUDY = (Path(__file__).parents[2] / "configs" / "study.yaml").read_text("utf-8")


def runtime_text(changes: Mapping[str, float | str] | None = None) -> str:
    settings = {
        "report_every_seconds": 3600,
        "calls_logged_in_full": 20,
        "kept_run_logs": 100,
        "workers": 2,
        "worker_memory_gib": 1,
        "models_per_batch": 4,
        "query_threads": 1,
        "query_memory_gib": 1,
    }
    return yaml.safe_dump({**settings, **(changes or {})}, sort_keys=False)


RUNTIME = runtime_text()


def reload_configuration() -> None:
    runtime_settings.cache_clear()
    study_config.cache_clear()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    reload_configuration()


def write_runtime_config(text: str = RUNTIME) -> None:
    _write(runtime_config_path(), text)


def write_study_config(text: str = REPOSITORY_STUDY) -> None:
    _write(study_config_path(), text)


def create_raw_sources() -> None:
    for dataset in Dataset:
        raw_source(dataset).mkdir(parents=True)
