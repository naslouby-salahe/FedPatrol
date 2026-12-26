from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core import cells as cells_mod
from fedpatrol.federation import assessment as assessment_mod
from fedpatrol.federation import rounds as rounds_mod
from fedpatrol.federation import verdicts as verdicts_mod
from fedpatrol.federation.rounds import FederatedRun
from fedpatrol.federation.setup import (
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    load_sites,
    set_up_federation,
    standard_options,
)
from fedpatrol.types import (
    Attack,
    CellCount,
    CellCounts,
    CellMask,
    Dataset,
    DishonestCount,
    FamilySplit,
    Method,
    Seed,
    SiteCellMatrix,
)

OUTPUT = Path("outputs") / "pocs" / "poc_07_byzantine_quorum.json"
SEEDS = tuple(Seed(s) for s in range(4, 11))
CLEAN_DATASETS = (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.EDGE_IIOT, Dataset.GOTHAM)
CLEAN_ATTACKS = (Attack.CAMOUFLAGE, Attack.BOUNDARY, Attack.INFORMED_BOUNDARY)
BYZ_DATASETS = (Dataset.TON_IOT, Dataset.GOTHAM)
BYZ_LEVELS = (1, 2, 3)
QUORUM_MIN_SITES = 4
CAP_MIN_MALICIOUS = 2.0
TIE_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class Task:
    variant: str
    condition: str
    dataset: Dataset
    attacks: tuple[Attack, ...]
    dishonest: int
    seed: Seed


@dataclass(frozen=True, slots=True)
class Row:
    variant: str
    condition: str
    dataset: str
    attack: str
    seed: int
    missed_malware: float
    matched_detection: float
    false_positive_rate: float
    max_budget_violation: float


class _QuorumHotCells:
    def __init__(self, count: CellCount) -> None:
        self._malicious: CellCounts = np.zeros(count, dtype=np.float64)
        self._benign: CellCounts = np.zeros(count, dtype=np.float64)
        self._by_site: SiteCellMatrix | None = None

    def update(self, malicious: SiteCellMatrix, benign: SiteCellMatrix) -> None:
        settings = study_config().hot_cells
        limit = settings.largest_site_count
        clipped = np.clip(malicious, 0, limit)
        if self._by_site is None:
            self._by_site = np.zeros_like(clipped)
        self._by_site = settings.kept_share * self._by_site + clipped
        self._malicious = settings.kept_share * self._malicious + clipped.sum(axis=0)
        self._benign = settings.kept_share * self._benign + np.clip(benign, 0, limit).sum(axis=0)

    def mask(self) -> CellMask:
        settings = study_config().hot_cells
        verdicts = self._malicious + self._benign
        is_frequent = self._malicious >= settings.fewest_malicious
        if self._by_site is None:
            return np.zeros(len(self._malicious), dtype=np.bool_)
        needed = 2 if len(self._by_site) >= QUORUM_MIN_SITES else 1
        reporters = np.count_nonzero(self._by_site > 0, axis=0)
        return (
            is_frequent
            & (reporters >= needed)
            & (self._malicious >= settings.least_malicious_share * verdicts)
        )


class _Cap1Min2HotCells:
    def __init__(self, count: CellCount) -> None:
        self._malicious: CellCounts = np.zeros(count, dtype=np.float64)
        self._benign: CellCounts = np.zeros(count, dtype=np.float64)

    def update(self, malicious: SiteCellMatrix, benign: SiteCellMatrix) -> None:
        settings = study_config().hot_cells
        self._malicious = settings.kept_share * self._malicious + np.clip(malicious, 0, 1.0).sum(
            axis=0
        )
        self._benign = settings.kept_share * self._benign + np.clip(
            benign, 0, settings.largest_site_count
        ).sum(axis=0)

    def mask(self) -> CellMask:
        settings = study_config().hot_cells
        verdicts = self._malicious + self._benign
        is_frequent = self._malicious >= CAP_MIN_MALICIOUS
        return is_frequent & (self._malicious >= settings.least_malicious_share * verdicts)


@contextmanager
def _patch_hot_cells(variant: str) -> Iterator[None]:
    orig_cells = cells_mod.HotCells
    orig_verdicts = verdicts_mod.HotCells
    if variant == "quorum_2_sites":
        verdicts_mod.HotCells = _QuorumHotCells  # type: ignore[misc]
        cells_mod.HotCells = _QuorumHotCells  # type: ignore[misc]
    elif variant == "site_cap_1_min_2":
        verdicts_mod.HotCells = _Cap1Min2HotCells  # type: ignore[misc]
        cells_mod.HotCells = _Cap1Min2HotCells  # type: ignore[misc]
    try:
        yield
    finally:
        verdicts_mod.HotCells = orig_verdicts
        cells_mod.HotCells = orig_cells


@lru_cache(maxsize=6)
def _load_setup(dataset: Dataset, seed: Seed) -> tuple[SiteLayout, FederationSetup]:
    layout = SiteLayout(dataset=dataset, concentration=None, site_count=None)
    prepared = load_sites(layout, seed)
    return layout, set_up_federation(prepared, layout, seed, FamilySplit.VALIDATION)


def _run_task(task: Task) -> list[Row]:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    with _patch_hot_cells(task.variant):
        layout, setup = _load_setup(task.dataset, task.seed)
        options = RunOptions.model_validate(
            {**dict(standard_options()), "dishonest_sites": DishonestCount(task.dishonest)}
        )
        runs = [
            FederatedRun(
                RunRequest(
                    layout=layout,
                    method=Method.FEDPATROL,
                    attack=attack,
                    families=FamilySplit.VALIDATION,
                    seed=task.seed,
                    options=options,
                ),
                setup,
            )
            for attack in task.attacks
        ]
        rounds_mod.complete_rounds(runs)
        models = [
            assessment_mod.TrainedModel(
                run.request,
                setup,
                run.learners.weights,
                run.randomness.evasion,
                run.desk.calibration.target_rates(),
                None,
                None,
            )
            for run in runs
        ]
        qualities = assessment_mod.assess_models(models)
        rows = []
        for attack, run, quality in zip(task.attacks, runs, qualities, strict=True):
            insp = run.finish()
            rows.append(
                Row(
                    variant=task.variant,
                    condition=task.condition,
                    dataset=str(task.dataset),
                    attack=str(attack),
                    seed=int(task.seed),
                    missed_malware=float(insp.missed_malware),
                    matched_detection=float(quality.matched_detection),
                    false_positive_rate=float(quality.false_positive_rate),
                    max_budget_violation=float(insp.largest_budget_violation),
                )
            )
        return rows


def _build_tasks(variants: tuple[str, ...]) -> list[Task]:
    tasks: list[Task] = []
    for variant in variants:
        for seed in SEEDS:
            tasks.extend(
                Task(variant, "clean", ds, CLEAN_ATTACKS, 0, seed) for ds in CLEAN_DATASETS
            )
            tasks.extend(
                Task(variant, f"dishonest_{level}", ds, (Attack.CAMOUFLAGE,), level, seed)
                for ds in BYZ_DATASETS
                for level in BYZ_LEVELS
            )
    return tasks


def main() -> None:
    t0 = time.perf_counter()
    variants = ("current", "quorum_2_sites", "site_cap_1_min_2")
    tasks = _build_tasks(variants)
    ctx = get_context("spawn")
    rows: list[Row] = []
    with ctx.Pool(processes=6) as pool:
        for batch in pool.imap_unordered(_run_task, tasks, chunksize=1):
            rows.extend(batch)
    dt = round(time.perf_counter() - t0, 1)
    grouped: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        grouped[(r.variant, "byz_all" if r.condition.startswith("dishonest_") else "clean")].append(
            r
        )
        grouped[(r.variant, r.condition)].append(r)
    print(f"PoC-07 finished in {dt}s ({len(rows)} rows)")
    print("variant           scope        miss   match    fpr   viol")
    for v in variants:
        for sc in ("clean", "byz_all", "dishonest_1", "dishonest_2", "dishonest_3"):
            vals = grouped[(v, sc)]
            print(
                f"{v:17s} {sc:11s} {np.mean([r.missed_malware for r in vals]):6.4f} "
                f"{np.mean([r.matched_detection for r in vals]):6.4f} "
                f"{np.mean([r.false_positive_rate for r in vals]):6.4f} "
                f"{np.max([r.max_budget_violation for r in vals]):6.4f}"
            )
    # Paired clean & byz_all vs current
    cur_map = {
        (r.condition, r.dataset, r.attack, r.seed): r for r in rows if r.variant == "current"
    }
    for v in variants[1:]:
        for label, pred in (
            ("clean", lambda r: r.condition == "clean"),
            ("byz_all", lambda r: r.condition.startswith("dishonest_")),
        ):
            vs = [r for r in rows if r.variant == v and pred(r)]
            dm = np.array(
                [
                    r.missed_malware
                    - cur_map[(r.condition, r.dataset, r.attack, r.seed)].missed_malware
                    for r in vs
                ]
            )
            wins, losses = int(np.sum(dm < -TIE_EPS)), int(np.sum(dm > TIE_EPS))
            print(f"  {v} vs current ({label}): d_miss={dm.mean():+.4f} W-L={wins}-{losses}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"elapsed_seconds": dt, "rows": [asdict(r) for r in rows]}, indent=2))
    tmp.replace(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
