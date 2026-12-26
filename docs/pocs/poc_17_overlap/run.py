"""Reassess one validation model after excluding previously seen benign test vectors."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from docs.pocs.poc_10_alert_cost.run import PRIMARY, SCENARIOS, SEEDS, Cell, paired_runs

from fedpatrol.datasets.flows import _row_keys
from fedpatrol.datasets.prepare import PreparedManifest, _read_arrays
from fedpatrol.evaluation import DetectionQuality, SiteScores, measure_detection
from fedpatrol.federation import rounds, setup
from fedpatrol.paths import every_source_file, prepared_manifest_path
from fedpatrol.runtime.execution import sources_fingerprint
from fedpatrol.types import Attack, Dataset, FamilySplit, FlowMatrix, Method, Seed, StoredArray


def keys(rows: FlowMatrix) -> StoredArray:
    return _row_keys(rows.astype(np.float64))


def replay(cell: Cell) -> None:
    scores: list[SiteScores] = []

    def capture(sites: Sequence[SiteScores]) -> DetectionQuality:
        scores.extend(sites)
        return measure_detection(sites)

    code = sources_fingerprint(every_source_file())
    with (
        patch.object(setup, "reuse_arrays", lambda _stage, _inputs, compute: compute()),
        patch.object(rounds, "measure_detection", capture),
    ):
        result = paired_runs(cell, code, {"combined": Method.FEDPATROL}, rounds.complete_rounds)

    path = prepared_manifest_path(cell.dataset)
    snapshot = _read_arrays(cell.dataset, PreparedManifest.model_validate_json(path.read_bytes()))
    if setup.data_digest(snapshot) != result["data"]:
        raise RuntimeError("Prepared data changed during replay")
    seen = np.unique(keys(np.concatenate([x for s in snapshot.sites for x in s.trainable()])))
    retained = []
    filtered = []
    support = []
    for index, (site, score) in enumerate(zip(snapshot.sites, scores, strict=True)):
        keep = ~np.isin(keys(site.test), seen)
        support.append({"site": index, "total": len(keep), "retained": int(keep.sum())})
        if np.any(keep):
            retained.append(score)
            filtered.append(replace(score, test_scores=score.test_scores[keep]))

    if not filtered:
        raise RuntimeError("No site has nonmatching benign evaluation flows")
    before = measure_detection(retained)
    after = measure_detection(filtered)
    if before.novel_detection != after.novel_detection:
        raise RuntimeError("Filtering evaluation negatives changed site-threshold detection")
    result["rows"].update(full_common=before.model_dump(), filtered=after.model_dump())
    result.update(
        dataset=cell.dataset,
        attack=cell.attack,
        seed=cell.seed,
        split=FamilySplit.VALIDATION,
        support=support,
        common_site_indices=[s["site"] for s in support if s["retained"]],
        delta_pp={
            metric: 100 * (getattr(after, metric) - getattr(before, metric))
            for metric in ("false_positive_rate", "matched_detection", "strict_matched_detection")
        },
    )
    folder = Path("outputs/pocs/overlap")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{cell.dataset}-{cell.seed}-{cell.attack}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Dataset, choices=PRIMARY, required=True)
    parser.add_argument("--attack", type=Attack, choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    replay(Cell(args.dataset, Seed(args.seed), args.attack))
