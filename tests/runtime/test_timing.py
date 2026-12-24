import json

from typer.testing import CliRunner

from fedpatrol.cli import app
from fedpatrol.paths import raw_source
from fedpatrol.types import Dataset, LogEvent


def _events(output: str, event: LogEvent) -> list[dict[str, str]]:
    lines = [line for line in output.splitlines() if line.startswith("{")]
    records: list[dict[str, str]] = [json.loads(line) for line in lines]
    return [record for record in records if record["event"] == event]


def test_every_run_ends_with_the_time_spent_in_each_operation() -> None:
    result = CliRunner().invoke(app, ["doctor"])
    timings = {entry["operation"]: entry for entry in _events(result.output, LogEvent.TIMING)}
    assert timings["fedpatrol.experiment.checks.check_setup"]["calls"] == 1
    seconds = [float(entry["seconds"]) for entry in _events(result.output, LogEvent.TIMING)]
    assert seconds == sorted(seconds, reverse=True)
    (finished,) = _events(result.output, LogEvent.RUN_FINISHED)
    assert float(finished["seconds"]) > 0


def test_a_failed_run_is_timed_too() -> None:
    raw_source(Dataset.NBAIOT).rmdir()
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code != 0
    assert _events(result.output, LogEvent.TIMING)
    assert _events(result.output, LogEvent.RUN_FINISHED)
