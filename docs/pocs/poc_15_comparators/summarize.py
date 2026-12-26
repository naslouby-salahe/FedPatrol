"""Cross-check FedPatrol across two replays and show scenario-specific rates."""

import csv
import json
import sys
from contextlib import redirect_stdout
from statistics import mean

from docs.pocs.poc_14_operating_point.summarize import read_cases
from docs.pocs.poc_15_comparators.run import METHODS, OUTPUT, PRIMARY, SCENARIOS

from fedpatrol.types import Method

METRICS = (
    "missed_malware",
    "matched_detection",
    "novel_detection",
    "false_positive_rate",
    "stream_false_positive_rate",
    "fpr_audit_error",
    "projected_fpr_audit_error",
    "assisted_fpr_audit_error",
)


def load_comparisons() -> list[dict]:
    cases = []
    for previous in read_cases():
        path = OUTPUT / f"{previous['dataset']}-{previous['seed']}-{previous['attack']}.json"
        current = json.loads(path.read_bytes())
        for key in ("code", "config", "data", "dataset", "attack", "seed", "split"):
            if current[key] != previous[key]:
                raise ValueError(f"{path} has different {key}")
        if set(current["rows"]) != set(METHODS):
            raise ValueError(f"{path} has inconsistent methods")
        if current["rows"][Method.FEDPATROL] != previous["rows"]["combined"]:
            raise ValueError(f"{path} does not reproduce FedPatrol")
        cases.append(current)
    return cases


def rates(rows: list[dict]) -> list[float]:
    values = [100 * mean(row[key] for row in rows) for key in METRICS]
    sites = [site for row in rows for site in row["audits"]]
    flows = sum(s["eligible"] for s in sites)
    counts = ("active_alerts", "active_false_positives", "unsupported")
    values.extend(1000 * sum(s[count] for s in sites) / flows for count in counts)
    return values


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        cases = load_comparisons()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "attack",
            "method",
            "cases",
            *METRICS,
            "alerts_per_1000",
            "false_alarms_per_1000",
            "unsupported_per_1000",
        ]
    )
    for dataset in PRIMARY:
        for attack in SCENARIOS:
            group = [c for c in cases if c["dataset"] == dataset and c["attack"] == attack]
            for method in METHODS:
                rows = [c["rows"][method] for c in group]
                writer.writerow([dataset, attack, method, len(rows), *rates(rows)])
