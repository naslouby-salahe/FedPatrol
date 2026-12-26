"""Measure two deployment changes independently on a single validation trajectory."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, SEEDS, Cell, measure, paired_runs

from fedpatrol.federation import rounds, setup
from fedpatrol.learning import DeploymentCalibration, RoundFeedback
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, CalibrationRule, Dataset, Method, Seed, Share, SiteIndex


def deployment_variants(run: rounds.FederatedRun) -> dict:
    previous = DeploymentCalibration(CalibrationRule.ASYMMETRIC, run.setup.site_count)
    calibration = run.desk.calibration
    update = calibration.update

    def both(site: SiteIndex, feedback: RoundFeedback) -> None:
        previous.update(site, feedback)
        update(site, feedback)

    with patch.object(calibration, "update", both):
        rounds.complete_rounds([run])
    current = measure(run)
    original = current.request.options.model_copy(update={"distance_share": Share(0)})
    no_distance = replace(current, request=current.request.model_copy(update={"options": original}))
    raw = original.model_copy(update={"anchor_share": Share(0)})
    linear = previous.target_rates()
    variants = {
        "raw_score": replace(current, request=current.request.model_copy(update={"options": raw})),
        "previous": replace(no_distance, target_rates=linear),
        "distance_only": replace(current, target_rates=linear),
        "curvature_only": no_distance,
    }
    models = [replace(model, evasion=deepcopy(model.evasion)) for model in variants.values()]
    assessments = rounds.assess_models(models)
    return {key: quality.model_dump() for key, quality in zip(variants, assessments, strict=True)}


def replay(cell: Cell) -> None:
    controls = {}

    def assess(runs: list[rounds.FederatedRun]) -> None:
        controls.update(deployment_variants(runs[0]))

    code = sources_fingerprint(every_source_file())
    with patch.object(setup, "reuse_arrays", lambda _stage, _inputs, compute: compute()):
        result = paired_runs(cell, code, {"combined": Method.FEDPATROL}, assess)
    combined = result["rows"]["combined"]
    result["rows"].update(controls)
    result.update(dataset=cell.dataset, seed=cell.seed, attack=cell.attack, split="validation")
    for first, second in [
        (controls["previous"], controls["curvature_only"]),
        (controls["distance_only"], combined),
    ]:
        for metric in (
            "matched_detection",
            "known_detection",
            "evader_detection",
            "pooled_matched_detection",
        ):
            if first[metric] != second[metric]:
                raise ValueError(f"Feedback changed ranking diagnostic {metric}")
    folder = Path("outputs/pocs/deployment")
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    (folder / filename).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
