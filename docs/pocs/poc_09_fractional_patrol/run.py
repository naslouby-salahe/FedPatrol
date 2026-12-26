"""Compare small-quota policies on frozen development snapshots, one process only."""

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fedpatrol.baselines import Selection, WindowSplit, patrol_window
from fedpatrol.datasets.prepare import PreparedManifest, _read_arrays
from fedpatrol.evaluation import RunCondition
from fedpatrol.experiment import studies
from fedpatrol.federation import inspection
from fedpatrol.federation.setup import data_digest
from fedpatrol.paths import every_source_file, prepared_manifest_path
from fedpatrol.runtime.execution import results_bound_to_code, sources_fingerprint
from fedpatrol.types import (
    Attack,
    CellRates,
    Dataset,
    FamilySplit,
    Measurement,
    Method,
    Seed,
    Setting,
    Share,
    Study,
)


def policy(override: int | None) -> Callable:
    def draw(
        split: WindowSplit, rates: CellRates, floor: Share, rng: np.random.Generator
    ) -> Selection:
        if split.exchange and override is not None:
            split = replace(split, exchange=Share(override))
        return patrol_window(split, rates, floor, rng)

    return draw


def replay(dataset: Dataset, seed: Seed) -> dict:
    manifest = PreparedManifest.model_validate_json(prepared_manifest_path(dataset).read_bytes())
    snapshot = _read_arrays(dataset, manifest)
    digest = data_digest(snapshot)
    choice = studies.StudyChoice(
        dataset=dataset, attack=Attack.CAMOUFLAGE, families=FamilySplit.VALIDATION
    )
    plan = studies.plan_study(Study.DETECTION, choice)
    condition = RunCondition(setting=Setting.BUDGET, level=Measurement(0.01))
    unit = studies.study_units(plan)[0].model_copy(
        update={
            "seed": seed,
            "condition": condition,
            "options": studies.condition_options(condition),
            "methods": (Method.FEDPATROL, Method.LOGO),
        }
    )
    results = {}
    for label, probability in (("rounded", 0), ("fractional", None), ("always_swap", 1)):
        with (
            patch.object(studies, "load_sites", return_value=snapshot),
            patch.object(inspection, "patrol_window", policy(probability)),
        ):
            result = studies.compute_unit(studies.unit_inputs(unit, digest))
            results[label] = [row.model_dump(mode="json") for row in result.outcomes]
    if not results["rounded"][1] == results["fractional"][1] == results["always_swap"][1]:
        raise RuntimeError("Control changed between paired runs")
    return {"data": digest, "runs": results}


if __name__ == "__main__":
    code = sources_fingerprint(every_source_file())
    root = Path("outputs/pocs")
    root.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(1, 4), required=True)
    seed = Seed(parser.parse_args().seed)
    with results_bound_to_code(code):
        rows = {dataset: replay(dataset, seed) for dataset in Dataset}
    path = root / f"fractional_patrol_{seed}.json"
    path.write_text(json.dumps({"code": code, "results": rows}, indent=2), encoding="utf-8")
