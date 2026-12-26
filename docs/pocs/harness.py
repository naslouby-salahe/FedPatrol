from __future__ import annotations

import importlib
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Protocol

import numpy as np

from fedpatrol.evaluation.outcomes import DetectionQuality, InspectionQuality
from fedpatrol.federation import assessment as assessment_mod
from fedpatrol.federation import rounds as rounds_mod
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
    ArrivalPattern,
    Attack,
    Dataset,
    FamilySplit,
    Method,
    Seed,
    Share,
)

ALL_DATASETS: tuple[Dataset, ...] = (
    Dataset.TON_IOT,
    Dataset.NBAIOT,
    Dataset.EDGE_IIOT,
    Dataset.GOTHAM,
)
ALL_ATTACKS: tuple[Attack, ...] = (
    Attack.OPPORTUNISTIC,
    Attack.CAMOUFLAGE,
    Attack.BOUNDARY,
    Attack.INFORMED_BOUNDARY,
)
OUTPUT_DIR = Path("outputs") / "pocs"
MAX_WORKERS = 6


class VariantHookModule(Protocol):
    def apply_variant(self, name: str) -> object: ...


@dataclass(frozen=True, slots=True)
class PocVariant:
    name: str
    method: Method
    patch_module: str | None = None
    patch_name: str | None = None
    arrivals: ArrivalPattern = ArrivalPattern.STEADY
    wrong_verdicts: float = 0.0
    verdict_delay: int = 0
    condition: str = "standard"


@dataclass(frozen=True, slots=True)
class PocTask:
    variant: PocVariant
    dataset: Dataset
    attacks: tuple[Attack, ...]
    seed: Seed


@dataclass(frozen=True, slots=True)
class PocRow:
    variant: str
    condition: str
    dataset: str
    attack: str
    seed: int
    missed_malware: float
    matched_detection: float
    novel_detection: float
    false_positive_rate: float
    evader_detection: float
    largest_budget_violation: float
    discovery_delay: float
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class _MeanTriple:
    missed: float
    matched: float
    fpr: float


def _set_single_thread_env() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"


def _set_torch_single_thread() -> None:
    import torch

    torch.set_num_threads(1)


@lru_cache(maxsize=6)
def _load_setup(dataset: Dataset, seed: Seed) -> tuple[SiteLayout, FederationSetup]:
    layout = SiteLayout(dataset=dataset, concentration=None, site_count=None)
    prepared = load_sites(layout, seed)
    return layout, set_up_federation(prepared, layout, seed, FamilySplit.VALIDATION)


def _build_options(variant: PocVariant) -> RunOptions:
    base = dict(standard_options())
    base["arrivals"] = variant.arrivals
    base["wrong_verdicts"] = Share(variant.wrong_verdicts)
    base["verdict_delay"] = type(standard_options().verdict_delay)(variant.verdict_delay)
    return RunOptions.model_validate(base)


TIE_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class _RowMetrics:
    quality: DetectionQuality
    inspection: InspectionQuality
    elapsed: float


def _to_row(task: PocTask, attack: Attack, metrics: _RowMetrics) -> PocRow:
    return PocRow(
        variant=task.variant.name,
        condition=task.variant.condition,
        dataset=str(task.dataset),
        attack=str(attack),
        seed=int(task.seed),
        missed_malware=float(metrics.inspection.missed_malware),
        matched_detection=float(metrics.quality.matched_detection),
        novel_detection=float(metrics.quality.novel_detection),
        false_positive_rate=float(metrics.quality.false_positive_rate),
        evader_detection=float(metrics.quality.evader_detection or 0.0),
        largest_budget_violation=float(metrics.inspection.largest_budget_violation),
        discovery_delay=float(metrics.inspection.discovery_delay),
        elapsed_seconds=metrics.elapsed,
    )


def _enter_patch(variant: PocVariant) -> Callable[[], None]:
    if variant.patch_module is None:
        return nullcontext().__exit__
    module = importlib.import_module(variant.patch_module)
    manager = module.apply_variant(variant.patch_name or variant.name)
    manager.__enter__()

    def _cleanup() -> None:
        manager.__exit__(None, None, None)

    return _cleanup


def _run_task(task: PocTask) -> list[PocRow]:
    _set_single_thread_env()
    _set_torch_single_thread()
    cleanup = _enter_patch(task.variant)
    try:
        layout, setup = _load_setup(task.dataset, task.seed)
        options = _build_options(task.variant)
        t0 = time.perf_counter()
        runs = [
            FederatedRun(
                RunRequest(
                    layout=layout,
                    method=task.variant.method,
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
        elapsed = (time.perf_counter() - t0) / max(len(runs), 1)
        return [
            _to_row(task, attack, _RowMetrics(quality, run.finish(), elapsed))
            for attack, run, quality in zip(task.attacks, runs, qualities, strict=True)
        ]
    finally:
        cleanup()


def execute_tasks(tasks: Sequence[PocTask], workers: int = MAX_WORKERS) -> list[PocRow]:
    _set_single_thread_env()
    count = min(workers, MAX_WORKERS, max(len(tasks), 1))
    context = get_context("spawn")
    rows: list[PocRow] = []
    with context.Pool(processes=count) as pool:
        for batch in pool.imap_unordered(_run_task, tasks, chunksize=1):
            rows.extend(batch)
    return rows


def save_rows(poc_id: str, rows: Sequence[PocRow], extra: dict[str, object] | None = None) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / f"{poc_id}.json"
    payload: dict[str, object] = {"poc_id": poc_id, "rows": [asdict(row) for row in rows]}
    if extra:
        payload["extra"] = extra
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _group_rows(rows: Sequence[PocRow]) -> dict[str, dict[tuple[str, str, str, int], PocRow]]:
    grouped: dict[str, dict[tuple[str, str, str, int], PocRow]] = defaultdict(dict)
    for row in rows:
        key = (row.condition, row.dataset, row.attack, row.seed)
        grouped[row.variant][key] = row
    return grouped


def _paired_counts(
    cur: dict[tuple[str, str, str, int], PocRow],
    ref: dict[tuple[str, str, str, int], PocRow],
) -> tuple[int, int, float, int, int, float]:
    keys = [key for key in cur if key in ref]
    if not keys:
        return (0, 0, 0.0, 0, 0, 0.0)
    dm = np.array([ref[k].missed_malware - cur[k].missed_malware for k in keys])
    dd = np.array([cur[k].matched_detection - ref[k].matched_detection for k in keys])
    return (
        int(np.sum(dm > TIE_EPS)),
        int(np.sum(dm < -TIE_EPS)),
        float(np.mean(dm)),
        int(np.sum(dd > TIE_EPS)),
        int(np.sum(dd < -TIE_EPS)),
        float(np.mean(dd)),
    )


def summarize_rows(rows: Sequence[PocRow], baseline: str) -> str:
    grouped = _group_rows(rows)
    ref = grouped.get(baseline, {})
    lines = [
        "variant                       miss  match   own   fpr  viol | "
        "vs_base miss(W-L d)     match(W-L d)   | nba_inf g_fpr"
    ]
    for name, table in grouped.items():
        vals = list(table.values())
        miss = float(np.mean([r.missed_malware for r in vals]))
        match = float(np.mean([r.matched_detection for r in vals]))
        own = float(np.mean([r.novel_detection for r in vals]))
        fpr = float(np.mean([r.false_positive_rate for r in vals]))
        viol = float(np.max([r.largest_budget_violation for r in vals]))
        mw, ml, md, dw, dl, dd = _paired_counts(table, ref)
        nba_inf_vals = [
            r.missed_malware
            for r in vals
            if r.dataset == "nbaiot" and r.attack == "informed_boundary"
        ]
        g_fpr_vals = [r.false_positive_rate for r in vals if r.dataset == "gotham"]
        nba_inf = f"{np.mean(nba_inf_vals):.3f}" if nba_inf_vals else "  n/a"
        g_fpr = f"{np.mean(g_fpr_vals):.3f}" if g_fpr_vals else "  n/a"
        lines.append(
            f"{name:27s} {miss:6.3f} {match:6.3f} {own:5.3f} {fpr:5.3f} {viol:5.3f} | "
            f"{mw:3d}-{ml:<3d} {md:+.4f}   {dw:3d}-{dl:<3d} {dd:+.4f} | {nba_inf:>7s} {g_fpr:>5s}"
        )
    return "\n".join(lines)


def dataset_breakdown(rows: Sequence[PocRow]) -> str:
    grouped = _group_rows(rows)
    lines = ["--- per-dataset mean missed_malware / matched_detection / own_fpr ---"]
    for name, table in grouped.items():
        parts: list[str] = []
        for ds in ALL_DATASETS:
            ds_rows = [r for r in table.values() if r.dataset == str(ds)]
            if not ds_rows:
                continue
            triple = _MeanTriple(
                missed=float(np.mean([r.missed_malware for r in ds_rows])),
                matched=float(np.mean([r.matched_detection for r in ds_rows])),
                fpr=float(np.mean([r.false_positive_rate for r in ds_rows])),
            )
            parts.append(f"{str(ds)[:3]}:{triple.missed:.3f}/{triple.matched:.3f}/{triple.fpr:.3f}")
        lines.append(f"{name:27s} " + "  ".join(parts))
    return "\n".join(lines)
