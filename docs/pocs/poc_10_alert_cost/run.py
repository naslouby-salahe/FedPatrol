"""Compare pursuit priorities in paired development runs on prepared snapshots."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

from fedpatrol.baselines import Selection
from fedpatrol.config import study_config
from fedpatrol.core import patrol
from fedpatrol.core.patrol import _priority_scores
from fedpatrol.datasets.prepare import PreparedManifest, _read_arrays
from fedpatrol.experiment.studies import _exposed_by_site
from fedpatrol.federation import rounds, setup
from fedpatrol.federation.inspection import InspectionRound
from fedpatrol.paths import every_source_file, prepared_manifest_path
from fedpatrol.runtime.execution import fingerprint, results_bound_to_code, sources_fingerprint
from fedpatrol.types import (
    AlertRule,
    Attack,
    Dataset,
    FamilySplit,
    Method,
    Quota,
    RowIndices,
    ScoreVector,
    Seed,
)

PRIMARY = (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.GOTHAM)
SCENARIOS = (Attack.CAMOUFLAGE, Attack.INFORMED_BOUNDARY)
BUDGET = 0.05
SEEDS = range(1, 11)
OUTPUTS = {
    (dataset, seed, attack): Path("outputs/pocs/alert_cost") / f"{dataset}-{seed}-{attack}.json"
    for dataset in PRIMARY
    for seed in SEEDS
    for attack in SCENARIOS
}


def original_priority(view: patrol.PursuitView, rows: RowIndices) -> ScoreVector:
    original = patrol.PursuitView(
        scores=view.scores,
        threshold=view.threshold,
        cells=view.cells,
        hot=view.hot,
        novelty=view.novelty,
        second_opinion=view.second_opinion,
        spread_share=view.spread_share,
        rule=view.rule,
        patrol_quota=Quota(0),
        affinity=None,
    )
    return _priority_scores(original, rows)


def measure(run: rounds.FederatedRun) -> rounds.TrainedModel:
    return rounds.TrainedModel(
        run.request,
        run.setup,
        run.learners.weights,
        run.randomness.evasion,
        run.desk.calibration.target_rates(),
        None,
        _exposed_by_site(run),
    )


def use_model_alerts(runs: list[rounds.FederatedRun]) -> None:
    for run in runs:
        options = run.request.options.model_copy(update={"alert": AlertRule.MODEL_ONLY})
        run.request = run.request.model_copy(update={"options": options})


def run_control(runs: list[rounds.FederatedRun]) -> None:
    use_model_alerts(runs)
    inspect = rounds.inspect_windows

    def inspect_arm(current: InspectionRound) -> tuple[Selection, ...]:
        if current.request is runs[0].request:
            with patch.object(patrol, "_priority_scores", original_priority):
                return inspect(current)
        return inspect(current)

    with (
        patch.object(rounds, "inspect_windows", inspect_arm),
        patch.object(rounds, "verdict_affinity", return_value=None),
    ):
        rounds.complete_rounds(runs)


class Cell(NamedTuple):
    dataset: Dataset
    seed: Seed
    attack: Attack


def paired_runs(
    cell: Cell,
    code: str,
    methods: dict[str, Method],
    complete: Callable[[list[rounds.FederatedRun]], None],
) -> dict:
    dataset, seed, attack = cell
    if dataset not in PRIMARY or seed not in SEEDS or attack not in SCENARIOS:
        raise ValueError("Expected a primary development cell")
    manifest = PreparedManifest.model_validate_json(prepared_manifest_path(dataset).read_bytes())
    snapshot = _read_arrays(dataset, manifest)
    layout = setup.SiteLayout(dataset=dataset, concentration=None, site_count=None)
    families = FamilySplit.VALIDATION
    with results_bound_to_code(code):
        sites = setup.set_up_federation(snapshot, layout, seed, families)
    options = setup.standard_options()
    if options.budget != BUDGET:
        raise ValueError("Expected a five percent inspection budget")
    runs = [
        rounds.FederatedRun(
            setup.RunRequest(
                layout=layout,
                method=method,
                attack=attack,
                families=families,
                seed=seed,
                options=options,
            ),
            sites,
        )
        for method in methods.values()
    ]
    complete(runs)
    quality = rounds.assess_models([measure(run) for run in runs])
    rows = {
        name: {**run.finish().model_dump(), **metrics.model_dump()}
        for name, run, metrics in zip(methods, runs, quality, strict=True)
    }
    if any(row["largest_budget_violation"] for row in rows.values()):
        raise RuntimeError("Inspection quota exceeded")
    return {
        "code": code,
        "config": fingerprint(study_config()),
        "data": setup.data_digest(snapshot),
        "rows": rows,
    }


def replay(dataset: Dataset, seed: Seed, attack: Attack, code: str) -> dict:
    methods = {"base": Method.FEDPATROL, "soft": Method.FEDPATROL, "logo": Method.LOGO}
    return paired_runs(Cell(dataset, seed, attack), code, methods, run_control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    args = parser.parse_args()
    result = replay(
        args.dataset, Seed(args.seed), args.attack, sources_fingerprint(every_source_file())
    )
    path = OUTPUTS[args.dataset, args.seed, args.attack]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
