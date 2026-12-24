import json

from fedpatrol.paths import run_log_directory
from fedpatrol.types import LogEvent


def logged(event: LogEvent) -> list[dict[str, str]]:
    log = max(run_log_directory().glob("*.jsonl"))
    records: list[dict[str, str]] = [
        json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
    ]
    return [record for record in records if record["event"] == event]
