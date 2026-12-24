import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fedpatrol.cli import app
from fedpatrol.paths import run_log_directory
from fedpatrol.types import LogEvent
from tests.support.workspace import runtime_text, write_runtime_config

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _started() -> dict[str, str]:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    records: list[dict[str, str]] = [
        json.loads(line) for line in result.output.splitlines() if line.startswith("{")
    ]
    (started,) = [item for item in records if item["event"] == LogEvent.RUN_STARTED]
    return started


def _git(files: dict[str, str]) -> None:
    for name, text in files.items():
        target = Path(".git") / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = target.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "files",
    [
        {"HEAD": "ref: refs/heads/main\n", "refs/heads/main": f"{COMMIT}\n"},
        {"HEAD": "ref: refs/heads/main\n", "packed-refs": f"# x\n{COMMIT} refs/heads/main\n"},
        {"HEAD": f"{COMMIT}\n"},
    ],
)
def test_every_run_names_the_commit_it_ran_from(files: dict[str, str]) -> None:
    _git(files)
    assert _started()["commit"] == COMMIT


@pytest.mark.parametrize(
    "files",
    [{}, {"HEAD": "ref: refs/heads/gone\n"}, {"HEAD": "ref: refs/heads/gone\n", "packed-refs": ""}],
)
def test_a_run_outside_a_known_commit_still_identifies_code_and_settings(
    files: dict[str, str],
) -> None:
    _git(files)
    started = _started()
    assert "commit" not in started
    assert len({started["code"], started["study_config"], started["runtime_config"]}) == 3


def test_changing_a_setting_changes_the_digest_of_that_file_only() -> None:
    before = _started()
    write_runtime_config(runtime_text({"calls_logged_in_full": 2}))
    after = _started()
    assert after["runtime_config"] != before["runtime_config"]
    assert (after["study_config"], after["code"]) == (before["study_config"], before["code"])


def test_only_the_newest_run_logs_are_kept() -> None:
    write_runtime_config(runtime_text({"kept_run_logs": 3}))
    run_log_directory().mkdir(parents=True, exist_ok=True)
    for day in range(1, 6):
        _ = (run_log_directory() / f"2000010{day}T000000000000Z.jsonl").write_text("")
    _ = (run_log_directory() / "notes.txt").write_text("kept")
    assert CliRunner().invoke(app, ["doctor"]).exit_code == 0
    names = sorted(path.name for path in run_log_directory().iterdir())
    stale = [name for name in names if name.startswith("2000010")]
    assert stale == ["20000105T000000000000Z.jsonl"]
    assert len([name for name in names if name.endswith(".jsonl")]) == 3
    assert "notes.txt" in names
