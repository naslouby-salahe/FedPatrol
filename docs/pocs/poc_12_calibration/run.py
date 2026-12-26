"""Replay evaluation-only calibration and compare audit estimates on validation snapshots."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, Cell, paired_runs

from fedpatrol.federation import rounds
from fedpatrol.learning import DeploymentCalibration
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, CalibrationRule, Dataset, FamilySplit, Method, Seed


def compare(runs: list[rounds.FederatedRun]) -> None:
    control, candidate = runs
    if candidate.request.options.calibration != CalibrationRule.ASYMMETRIC:
        raise ValueError("Expected asymmetric feedback in the standard configuration")
    control.desk.calibration = DeploymentCalibration(
        CalibrationRule.COMPLEMENTARY_HT, control.setup.site_count
    )
    rounds.complete_rounds(runs)


def replay(cell: Cell) -> None:
    code = sources_fingerprint(every_source_file())
    start = perf_counter()
    result = paired_runs(
        cell, code, dict.fromkeys(("symmetric", "asymmetric"), Method.FEDPATROL), compare
    )
    result.update(
        dataset=cell.dataset,
        seed=cell.seed,
        attack=cell.attack,
        split=FamilySplit.VALIDATION,
        paired_seconds=perf_counter() - start,
    )
    control, candidate = result["rows"]["symmetric"], result["rows"]["asymmetric"]
    for metric in (
        "missed_malware",
        "matched_detection",
        "fpr_audit_error",
        "projected_fpr_audit_error",
        "quiet_audit_error",
    ):
        if control[metric] != candidate[metric]:
            raise RuntimeError(f"Changing evaluation calibration changed {metric}")
    path = Path("outputs/pocs/calibration") / f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
