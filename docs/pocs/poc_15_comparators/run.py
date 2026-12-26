"""Development comparison using the same budget, starting setup and scenario."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, SEEDS, Cell, paired_runs

from fedpatrol.federation import rounds, setup
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, Dataset, Method, Seed

METHODS = (Method.FEDPATROL, Method.LOGO, Method.LOCAL_PATROL, Method.SCORE_RANKING)
OUTPUT = Path("outputs/pocs/comparators")


def replay(cell: Cell) -> None:
    code = sources_fingerprint(every_source_file())
    methods = {method.value: method for method in METHODS}
    with patch.object(setup, "reuse_arrays", lambda _stage, _inputs, compute: compute()):
        result = paired_runs(cell, code, methods, rounds.complete_rounds)
    workloads = set()
    for row in result["rows"].values():
        rounds_seen = row["rounds"]
        if any(record["inspected"] != record["quota"] for record in rounds_seen):
            raise ValueError("An inspection count differs from its round quota")
        workloads.add(tuple((r["novel"], r["quota"], r["eligible"]) for r in rounds_seen))
        sites = row["audits"]
        if sum(s["active_missed"] + s["absent_missed"] for s in sites) != rounds_seen[-1]["missed"]:
            raise ValueError("Misses do not reconcile")
    if len(workloads) != 1:
        raise ValueError("Unequal arrival counts or inspection opportunities")
    result.update(dataset=cell.dataset, seed=cell.seed, attack=cell.attack, split="validation")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
