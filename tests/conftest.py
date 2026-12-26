import os
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, cast

import pytest
import structlog

from fedpatrol.runtime.logs import close_logging, configure_logging
from tests.support import (
    create_raw_sources,
    write_publication_config,
    write_runtime_config,
    write_study_config,
)

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _ = os.environ.setdefault(_variable, "1")

ARCHITECTURE_ROOT = Path(__file__).resolve().parent / "architecture"


@pytest.fixture(autouse=True)
def isolated_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    write_runtime_config()
    write_study_config()
    write_publication_config()
    create_raw_sources()
    configure_logging()
    yield
    close_logging()
    structlog.reset_defaults()


class _CoveragePlugin(Protocol):
    options: Namespace


def architecture_only(paths: list[Path]) -> bool:
    if not paths:
        return False
    return all(path == ARCHITECTURE_ROOT or ARCHITECTURE_ROOT in path.parents for path in paths)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    collected = [Path(str(item.path)).resolve() for item in items]
    if not architecture_only(collected):
        return
    config.option.cov_fail_under = 0
    coverage = cast("_CoveragePlugin | None", config.pluginmanager.get_plugin("_cov"))
    if coverage is not None:
        coverage.options.cov_fail_under = 0
