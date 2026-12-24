import json
import sys

import pytest
from typer.testing import CliRunner

from fedpatrol.cli import app, main
from fedpatrol.config import study_config_path
from fedpatrol.paths import doctor_report_path, raw_source
from fedpatrol.types import ConfigurationError, DataIntegrityError, Dataset, LogEvent
from tests.support.workspace import (
    reload_configuration,
    write_runtime_config,
    write_study_config,
)

DEBUG_LINE = '"level": "debug"'


def test_doctor_checks_every_dataset_and_writes_its_report() -> None:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert LogEvent.RESOURCE_SUMMARY in result.output
    assert LogEvent.TIMING in result.output
    assert json.loads(doctor_report_path().read_text())["datasets"] == list(Dataset)


def test_debug_steps_reach_the_console_only_when_asked_for() -> None:
    assert DEBUG_LINE not in CliRunner().invoke(app, ["doctor"]).output
    assert DEBUG_LINE in CliRunner().invoke(app, ["--verbosity", "debug", "doctor"]).output


def test_doctor_names_a_missing_dataset_and_writes_no_report() -> None:
    raw_source(Dataset.GOTHAM).rmdir()
    result = CliRunner().invoke(app, ["doctor"])
    assert isinstance(result.exception, DataIntegrityError)
    assert "Gotham2025" in str(result.exception)
    assert not doctor_report_path().exists()


@pytest.mark.parametrize("text", ["raw_sources: {}\n", "raw_sources: [\n", "unknown: 1\n"])
def test_an_invalid_study_file_is_rejected(text: str) -> None:
    write_study_config(text)
    assert isinstance(CliRunner().invoke(app, ["doctor"]).exception, ConfigurationError)


def test_main_ends_a_failed_run_with_one_readable_line(monkeypatch: pytest.MonkeyPatch) -> None:
    study_config_path().unlink()
    reload_configuration()
    monkeypatch.setattr(sys, "argv", ["fedpatrol", "doctor"])
    with pytest.raises(SystemExit, match=r"ConfigurationError: Invalid configuration"):
        main()


def test_an_invalid_runtime_value_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    write_runtime_config("report_every_seconds: .nan\n")
    monkeypatch.setattr(sys, "argv", ["fedpatrol", "doctor"])
    with pytest.raises(SystemExit, match=r"report_every_seconds"):
        main()
