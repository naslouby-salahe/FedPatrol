"""Isolate verdict memory in pursuit ranking with model-only alerts on all arms."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
from docs.pocs.poc_10_alert_cost.run import (
    PRIMARY,
    SCENARIOS,
    SEEDS,
    Cell,
    paired_runs,
    use_model_alerts,
)

from fedpatrol.baselines import Selection
from fedpatrol.core import patrol
from fedpatrol.core.patrol import PursuitView, _priority_scores
from fedpatrol.federation import rounds
from fedpatrol.federation.inspection import InspectionRound, SiteReading
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, Dataset, Method, RowIndices, ScoreVector, Seed

OUTPUTS = {
    (dataset, seed, attack): Path("outputs/pocs/verdict_memory") / f"{dataset}-{seed}-{attack}.json"
    for dataset in PRIMARY
    for seed in SEEDS
    for attack in SCENARIOS
}


def compare(runs: list[rounds.FederatedRun]) -> None:
    use_model_alerts(runs)
    control, _, symmetric = runs
    prepare = rounds.FederatedRun.ask_for_inspections
    inspect = rounds.inspect_windows

    def observe(run: rounds.FederatedRun, readings: Sequence[SiteReading]) -> InspectionRound:
        if run is control:
            with patch.object(rounds, "verdict_affinity", return_value=None):
                return prepare(run, readings)
        return prepare(run, readings)

    def symmetric_priority(view: PursuitView, rows: RowIndices) -> ScoreVector:
        return _priority_scores(view, rows) + np.maximum(0, view.scores[rows] - view.threshold)

    def evaluate(current: InspectionRound) -> tuple[Selection, ...]:
        if current.request is symmetric.request:
            with patch.object(patrol, "_priority_scores", symmetric_priority):
                return inspect(current)
        return inspect(current)

    with (
        patch.object(rounds.FederatedRun, "ask_for_inspections", observe),
        patch.object(rounds, "inspect_windows", evaluate),
    ):
        rounds.complete_rounds(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    args = parser.parse_args()
    arms = dict.fromkeys(("base", "near", "echo"), Method.FEDPATROL)
    result = paired_runs(
        Cell(args.dataset, Seed(args.seed), args.attack),
        sources_fingerprint(every_source_file()),
        arms,
        compare,
    )
    path = OUTPUTS[args.dataset, args.seed, args.attack]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
