from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.pocs.harness import ALL_ATTACKS, ALL_DATASETS, OUTPUT_DIR  # noqa: E402

from fedpatrol.config import study_config  # noqa: E402
from fedpatrol.federation import assessment as assessment_mod  # noqa: E402
from fedpatrol.federation import rounds as rounds_mod  # noqa: E402
from fedpatrol.federation.setup import (  # noqa: E402
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    load_sites,
    set_up_federation,
    standard_options,
)
from fedpatrol.learning.network import score_batch  # noqa: E402
from fedpatrol.learning.thresholds import conformal_threshold  # noqa: E402
from fedpatrol.types import (  # noqa: E402
    ArrivalPattern,
    Attack,
    Dataset,
    FalsePositiveRate,
    FamilySplit,
    Method,
    RoundIndex,
    Seed,
    Share,
)

FloatArr = NDArray[np.float64]

TARGET_FPR = 0.05
DENOM_FLOOR = 0.1
ALPHA_MIN = 0.005
EMA_DECAY = 0.4
GAMMA_ACI = 0.10
TUNE_SEED_MAX = 3


@dataclass(frozen=True, slots=True)
class CalibSpec:
    name: str
    mode: str
    z_crit: float = 0.0
    kappa: float = 1.0
    alpha_max: float = 0.15


SPECS: tuple[CalibSpec, ...] = (
    CalibSpec("static", "static"),
    CalibSpec("aci_g10_ema_eval", "aci", alpha_max=0.15),
    CalibSpec("rom_damped_c15", "rom", z_crit=0.0, kappa=1.0, alpha_max=0.15),
    CalibSpec("rom_z164_c10", "rom", z_crit=1.645, kappa=1.0, alpha_max=0.10),
    CalibSpec("rom_z196_c10", "rom", z_crit=1.96, kappa=1.0, alpha_max=0.10),
    CalibSpec("rom_z196_c05", "rom", z_crit=1.96, kappa=1.0, alpha_max=0.05),
)


@dataclass(frozen=True, slots=True)
class _TraceTask:
    condition: str
    dataset: Dataset
    attack: Attack
    seed: Seed
    arrivals: ArrivalPattern
    wrong_verdicts: float


@dataclass(frozen=True, slots=True)
class CalibRow:
    variant: str
    split: str
    condition: str
    dataset: str
    attack: str
    seed: int
    fpr: float
    own_det: float


@lru_cache(maxsize=6)
def _load_setup(dataset: Dataset, seed: Seed) -> tuple[SiteLayout, FederationSetup]:
    layout = SiteLayout(dataset=dataset, concentration=None, site_count=None)
    return layout, set_up_federation(load_sites(layout, seed), layout, seed, FamilySplit.VALIDATION)


def _alpha_for_spec(
    spec: CalibSpec,
    u_hist: FloatArr,
    d_hist: FloatArr,
    n_hist: FloatArr,
) -> float:
    if spec.mode == "static" or len(u_hist) == 0:
        return TARGET_FPR
    if spec.mode == "aci":
        alpha = TARGET_FPR
        ema = TARGET_FPR
        for u_t, d_t in zip(u_hist, d_hist, strict=True):
            f_t = float(np.clip(u_t / max(float(d_t), DENOM_FLOOR), 0.0, 1.0))
            alpha = float(
                np.clip(alpha + GAMMA_ACI * (TARGET_FPR - f_t), ALPHA_MIN, spec.alpha_max)
            )
            ema = (1.0 - EMA_DECAY) * ema + EMA_DECAY * alpha
        return ema
    u_bar = float(np.mean(u_hist))
    d_bar = max(float(np.mean(d_hist)), DENOM_FLOOR)
    f_hat = float(np.clip(u_bar / d_bar, 0.0, 1.0))
    err = f_hat - TARGET_FPR
    if spec.z_crit > 0.0:
        psi = (u_hist - f_hat * d_hist) / d_bar
        var_psi = float(np.var(psi, ddof=1)) if len(psi) > 1 else 0.0
        n_bar = max(float(np.mean(n_hist)), 1.0)
        se = float(
            np.sqrt(
                var_psi / len(psi) + TARGET_FPR * (1.0 - TARGET_FPR) / (len(psi) * n_bar * d_bar)
            )
        )
        shrunk = float(np.sign(err)) * max(abs(err) - spec.z_crit * se, 0.0)
    else:
        shrunk = err
    return float(np.clip(TARGET_FPR - spec.kappa * shrunk, ALPHA_MIN, spec.alpha_max))


def _evaluate_specs(
    task: _TraceTask,
    setup: FederationSetup,
    weights: NDArray[np.float32],
    histories: tuple[dict[int, list[float]], dict[int, list[float]], dict[int, list[float]]],
) -> list[CalibRow]:
    u_by_site, d_by_site, n_by_site = histories
    queries = assessment_mod.evaluation_queries(setup)
    scored = score_batch(np.repeat(weights[None, :], len(queries), axis=0), queries)
    ns = len(setup.sites)
    cal_scores = [s.logits for s in scored[:ns]]
    test_scores = [s.logits for s in scored[ns : 2 * ns]]
    fam_scores = [s.logits for s in scored[2 * ns + 1 :]]
    split = "tune_1_3" if int(task.seed) <= TUNE_SEED_MAX else "sel_4_10"
    rows: list[CalibRow] = []
    for spec in SPECS:
        fprs: list[float] = []
        dets: list[float] = []
        for idx in range(ns):
            alpha = _alpha_for_spec(
                spec,
                np.array(u_by_site[idx], dtype=np.float64),
                np.array(d_by_site[idx], dtype=np.float64),
                np.array(n_by_site[idx], dtype=np.float64),
            )
            tau = conformal_threshold(cal_scores[idx], FalsePositiveRate(alpha))
            fprs.append(float(np.mean(test_scores[idx] >= tau)))
            dets.append(float(np.mean([float(np.mean(fs >= tau)) for fs in fam_scores])))
        rows.append(
            CalibRow(
                variant=spec.name,
                split=split,
                condition=task.condition,
                dataset=str(task.dataset),
                attack=str(task.attack),
                seed=int(task.seed),
                fpr=float(np.mean(fprs)),
                own_det=float(np.mean(dets)),
            )
        )
    return rows


def _run_trace(task: _TraceTask) -> list[CalibRow]:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    layout, setup = _load_setup(task.dataset, task.seed)
    base_opt = dict(standard_options())
    base_opt["arrivals"] = task.arrivals
    base_opt["wrong_verdicts"] = Share(task.wrong_verdicts)
    req = RunRequest(
        layout=layout,
        method=Method.FEDPATROL,
        attack=task.attack,
        families=FamilySplit.VALIDATION,
        seed=task.seed,
        options=RunOptions.model_validate(base_opt),
    )
    run = rounds_mod.FederatedRun(req, setup)
    u_by_site: dict[int, list[float]] = defaultdict(list)
    d_by_site: dict[int, list[float]] = defaultdict(list)
    n_by_site: dict[int, list[float]] = defaultdict(list)

    orig_reported = rounds_mod.reported_labels
    captured: list[NDArray[np.bool_]] = []

    def cap_reported(window: object, wrong: object, gen: object) -> NDArray[np.bool_]:
        labels = orig_reported(window, wrong, gen)  # type: ignore[arg-type]
        captured.append(labels.copy())
        return labels

    rounds_mod.reported_labels = cap_reported  # type: ignore[assignment]
    try:
        for r in range(int(study_config().federation.rounds)):
            inputs = run.open_round(RoundIndex(r))
            readings = rounds_mod.read_windows(inputs)
            selections = rounds_mod.inspect_windows(run.ask_for_inspections(readings))
            captured.clear()
            lessons = run.close_round(RoundIndex(r), readings, selections)
            present = run.present_indices()
            for site, rd, sel, rep in zip(present, readings, selections, captured, strict=True):
                n = len(rd.alerted)
                if n == 0:
                    continue
                mal_mask = sel.mask & rep
                inv_pi = 1.0 / np.maximum(sel.inclusion[mal_mask], 1e-6)
                u_t = float(np.sum(rd.alerted) - np.sum(inv_pi * rd.alerted[mal_mask])) / n
                d_t = float(1.0 - np.sum(inv_pi) / n)
                u_by_site[int(site)].append(u_t)
                d_by_site[int(site)].append(d_t)
                n_by_site[int(site)].append(float(n))
            rounds_mod.train_sites([lessons], req.options)
    finally:
        rounds_mod.reported_labels = orig_reported

    return _evaluate_specs(task, setup, run.learners.weights, (u_by_site, d_by_site, n_by_site))


def _print_table(rows: list[CalibRow], title: str) -> None:
    print(f"=== {title} ===")
    print("variant            fpr    std   own_det |   ton   nba   edg   got | nba_b_std")
    for spec in SPECS:
        sub = [r for r in rows if r.variant == spec.name]
        if not sub:
            continue
        fpr = float(np.mean([r.fpr for r in sub]))
        std = float(np.std([r.fpr for r in sub]))
        det = float(np.mean([r.own_det for r in sub]))
        parts = []
        for ds in ("ton_iot", "nbaiot", "edge_iiot", "gotham"):
            ds_r = [r.fpr for r in sub if r.dataset == ds]
            parts.append(f"{np.mean(ds_r):5.3f}" if ds_r else "  n/a")
        nb_b = [r.fpr for r in sub if r.dataset == "nbaiot" and r.attack == "boundary"]
        nb_std = f"{np.std(nb_b):5.3f}" if nb_b else "  n/a"
        print(
            f"{spec.name:17s} {fpr:5.3f} {std:5.3f}   {det:6.3f}  | "
            + " ".join(parts)
            + f" |    {nb_std}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    all_seeds = tuple(Seed(s) for s in range(1, 11))
    tasks = [
        _TraceTask("standard", ds, att, s, ArrivalPattern.STEADY, 0.0)
        for ds in ALL_DATASETS
        for att in ALL_ATTACKS
        for s in all_seeds
    ]
    tasks.extend(
        _TraceTask(cond, ds, att, s, arrivals, wrong)
        for cond, arrivals, wrong in (
            ("bursts", ArrivalPattern.BURSTS, 0.0),
            ("wrong_10", ArrivalPattern.STEADY, 0.10),
        )
        for ds in (Dataset.TON_IOT, Dataset.GOTHAM)
        for att in ALL_ATTACKS
        for s in all_seeds
    )
    t0 = time.perf_counter()
    rows: list[CalibRow] = []
    with get_context("spawn").Pool(processes=min(args.workers, 6)) as pool:
        for batch in pool.imap_unordered(_run_trace, tasks, chunksize=2):
            rows.extend(batch)
    elapsed = time.perf_counter() - t0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / "poc_06_ht_rom_zgate.json"
    target.write_text(
        json.dumps(
            {"elapsed_seconds": round(elapsed, 2), "rows": [asdict(r) for r in rows]}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"PoC-06 done in {elapsed:.1f}s -> {target}")
    for cond in ("standard", "bursts", "wrong_10"):
        _print_table([r for r in rows if r.condition == cond], f"{cond} (all seeds 1-10)")
    _print_table(
        [r for r in rows if r.condition == "standard" and r.split == "sel_4_10"],
        "standard (selection seeds 4-10)",
    )


if __name__ == "__main__":
    main()
