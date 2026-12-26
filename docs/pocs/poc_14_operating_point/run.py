"""Compare the combined operating point with the scientific settings of 74a35df."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, SEEDS, Cell, paired_runs

from fedpatrol.baselines import Selection
from fedpatrol.config import study_config
from fedpatrol.federation import rounds, setup
from fedpatrol.federation.inspection import InspectionRound
from fedpatrol.learning import DeploymentCalibration
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import (
    AlertRule,
    Attack,
    CalibrationRule,
    Dataset,
    FamilySplit,
    Method,
    Seed,
    Share,
)

ALERT_COUNTS = (
    "extra_alerts",
    "extra_false_positives",
    "extra_novel_caught",
    "swapped_alerts",
    "promoted_false_positives",
    "displaced_false_positives",
    "promoted_novel_caught",
    "displaced_novel_caught",
)


def compare(runs: list[rounds.FederatedRun]) -> None:
    control, candidate = runs
    options = control.request.options
    if options.alert is not AlertRule.VERDICT_MEMORY or not options.anchor_share:
        raise ValueError("Expected both verdict-memory alerts and checkpoint scoring")
    previous = options.model_copy(
        update={
            "alert": AlertRule.MODEL_ONLY,
            "anchor_share": Share(0),
            "distance_share": Share(0),
            "calibration": CalibrationRule.ASYMMETRIC,
        }
    )
    control.request = control.request.model_copy(update={"options": previous})
    control.desk.calibration = DeploymentCalibration(previous.calibration, control.setup.site_count)
    inspect = rounds.inspect_windows
    traces = {id(run.request): [] for run in runs}

    def trace(current: InspectionRound) -> tuple[Selection, ...]:
        selections = inspect(current)
        for quota, selected in zip(current.quotas, selections, strict=True):
            if np.count_nonzero(selected.mask) != quota:
                raise RuntimeError("Site inspection count differs from quota")
            traces[id(current.request)].append((quota, selected.mask.tobytes()))
        return selections

    with patch.object(rounds, "inspect_windows", trace):
        rounds.complete_rounds(runs)
    reference, combined = traces.values()
    if not reference or reference != combined:
        raise RuntimeError("Site inspection masks or quotas differ between arms")
    if not np.array_equal(control.learners.weights, candidate.learners.weights):
        raise RuntimeError("Final trained weights differ between arms")


def reconcile(control: dict, candidate: dict) -> dict:
    recovered = 0
    for before, after in zip(control["rounds"], candidate["rounds"], strict=True):
        for key in (
            "index",
            "eligible",
            "novel",
            "inspected_novel",
            "inspected",
            "quota",
            "absent",
        ):
            if before[key] != after[key]:
                raise RuntimeError(f"Paired trajectories differ on {key}")
        if any(before[key] for key in ALERT_COUNTS):
            raise RuntimeError("The model-only control changed the live alerts")
        recovered += (
            after["extra_novel_caught"]
            + after["promoted_novel_caught"]
            - after["displaced_novel_caught"]
        )
        if before["missed"] - after["missed"] != recovered:
            raise RuntimeError("Net novel detections do not reconcile cumulative misses")
    delta = control["missed_malware"] - candidate["missed_malware"]
    if not math.isclose(delta * candidate["novel_flows"], recovered, abs_tol=1e-10):
        raise RuntimeError("Missed malware fractions do not reconcile")
    costs = {key: sum(row[key] for row in candidate["rounds"]) for key in ALERT_COUNTS}
    costs["net_novel_caught"] = recovered
    costs["net_false_positives"] = (
        costs["extra_false_positives"]
        + costs["promoted_false_positives"]
        - costs["displaced_false_positives"]
    )
    for metric, expected in (
        ("active_alerts", costs["extra_alerts"]),
        ("active_false_positives", costs["net_false_positives"]),
    ):
        actual = sum(s[metric] for s in candidate["audits"]) - sum(
            s[metric] for s in control["audits"]
        )
        if actual != expected:
            raise RuntimeError(f"Site totals disagree on {metric}")
    for metric in (
        "stream_false_positive_rate",
        "false_positive_rate",
        "matched_detection",
        "missed_malware",
    ):
        costs[f"{metric}_delta_pp"] = 100 * (candidate[metric] - control[metric])
    return costs


def replay(cell: Cell) -> None:
    methods = dict.fromkeys(("baseline", "combined"), Method.FEDPATROL)
    code = sources_fingerprint(every_source_file())
    with patch.object(setup, "reuse_arrays", lambda _stage, _inputs, compute: compute()):
        result = paired_runs(cell, code, methods, compare)
    result.update(
        dataset=cell.dataset,
        seed=cell.seed,
        attack=cell.attack,
        split=FamilySplit.VALIDATION,
        baseline_revision="74a35df",
        anchor_share=study_config().detection.anchor_share,
        differences=reconcile(result["rows"]["baseline"], result["rows"]["combined"]),
    )
    path = Path("outputs/pocs/operating_point") / f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
