"""Score one validation trajectory with and without the initial checkpoint adjustment."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, SEEDS, Cell, measure, paired_runs

from fedpatrol.config import study_config
from fedpatrol.federation import rounds, setup
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, Dataset, FamilySplit, Method, Seed, Share


def replay(cell: Cell) -> None:
    control = {}

    def compare(runs: list[rounds.FederatedRun]) -> None:
        (run,) = runs
        if not run.request.options.anchor_share:
            raise ValueError("The standard deployment must enable checkpoint anchoring")
        rounds.complete_rounds(runs)
        model = measure(run)
        options = model.request.options.model_copy(update={"anchor_share": Share(0)})
        request = model.request.model_copy(update={"options": options})
        final = replace(model, request=request, evasion=deepcopy(model.evasion))
        (quality,) = rounds.assess_models([final])
        control.update(run.finish().model_dump())
        control.update(quality.model_dump())

    start = perf_counter()
    code = sources_fingerprint(every_source_file())
    with patch.object(setup, "reuse_arrays", lambda _stage, _inputs, compute: compute()):
        result = paired_runs(cell, code, {"anchored": Method.FEDPATROL}, compare)
    anchored = result["rows"]["anchored"]
    for key in (
        "rounds",
        "missed_malware",
        "quiet_audit_error",
        "fpr_audit_error",
        "projected_fpr_audit_error",
    ):
        if anchored[key] != control[key]:
            raise RuntimeError(f"Deployment scoring changed {key}")
    result["rows"]["final"] = control
    settings = study_config().detection
    result.update(
        dataset=cell.dataset,
        attack=cell.attack,
        seed=cell.seed,
        split=FamilySplit.VALIDATION,
        anchor_share=settings.anchor_share,
        anchor_limit=settings.anchor_limit,
        elapsed_seconds=perf_counter() - start,
    )
    path = Path("outputs/pocs/checkpoint") / f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
