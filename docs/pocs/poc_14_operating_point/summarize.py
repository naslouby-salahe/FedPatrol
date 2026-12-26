"""Summarize the complete development replay, rejecting stale or mixed runs."""

import json
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from statistics import mean

from docs.pocs.poc_14_operating_point.run import ALERT_COUNTS, PRIMARY, SCENARIOS, reconcile

from fedpatrol.config import study_config
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import fingerprint, sources_fingerprint

ROUNDS = 20
ROOT = Path("outputs/pocs/operating_point")
METRICS = (
    "missed_malware",
    "matched_detection",
    "novel_detection",
    "false_positive_rate",
    "stream_false_positive_rate",
    "fpr_audit_error",
    "projected_fpr_audit_error",
    "assisted_fpr_audit_error",
    "quiet_audit_error",
    "weakest_family_detection",
    "strict_matched_detection",
    "evader_detection",
    "known_detection",
)


def read_cases() -> list[dict]:
    code = sources_fingerprint(every_source_file())
    config = fingerprint(study_config())
    cases = []
    snapshots = {}
    for dataset, seed, attack in product(PRIMARY, range(7, 11), SCENARIOS):
        path = ROOT / f"{dataset}-{seed}-{attack}.json"
        case = json.loads(path.read_bytes())
        expected = {
            "dataset": dataset,
            "seed": seed,
            "attack": attack,
            "split": "validation",
            "baseline_revision": "74a35df",
            "anchor_share": 0.5,
            "code": code,
            "config": config,
            "data": snapshots.setdefault(dataset, case["data"]),
        }
        for key, value in expected.items():
            if case[key] != value:
                raise ValueError(f"{path} differs on {key}")
        arms = case["rows"]
        if reconcile(arms["baseline"], arms["combined"]) != case["differences"]:
            raise ValueError(f"{path} has inconsistent differences")
        rounds = arms["combined"]["rounds"]
        if len(rounds) != ROUNDS or any(row["quota"] != row["inspected"] for row in rounds):
            raise ValueError(f"{path} violates the replay protocol")
        cases.append(case)
    return cases


def summarize(cases: list[dict]) -> dict:
    report = {
        "pairs": len(cases),
        "inspections_per_arm": sum(
            row["inspected"] for case in cases for row in case["rows"]["combined"]["rounds"]
        ),
    }
    for name in (*ALERT_COUNTS, "net_novel_caught", "net_false_positives"):
        report[name] = sum(case["differences"][name] for case in cases)
    for arm in ("baseline", "combined"):
        rows = [case["rows"][arm] for case in cases]
        rates = {}
        for metric in METRICS:
            values = [row[metric] for row in rows if row[metric] is not None]
            if values:
                rates[metric] = 100 * mean(values)
        rates["absolute_fpr_gap_pp"] = 100 * mean(
            abs(row["false_positive_rate"] - 0.05) for row in rows
        )
        report[arm] = rates
    return report


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        cases = read_cases()
    groups = {"overall": summarize(cases)}
    for dataset in PRIMARY:
        subset = [case for case in cases if case["dataset"] == dataset]
        groups[dataset] = summarize(subset)
        for attack in SCENARIOS:
            groups[f"{dataset}/{attack}"] = summarize(
                [case for case in subset if case["attack"] == attack]
            )
    print(json.dumps(groups, indent=2, allow_nan=False))
