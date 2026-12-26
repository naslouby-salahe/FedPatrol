from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from fedpatrol.attacks.campaigns import Campaign
from fedpatrol.config import study_config
from fedpatrol.core.rounding import estimate_missed
from fedpatrol.evaluation.metrics import _matched_threshold
from fedpatrol.federation import assessment as assessment_mod
from fedpatrol.federation import inspection as inspection_mod
from fedpatrol.federation import updates as updates_mod
from fedpatrol.federation.rounds import FederatedRun
from fedpatrol.federation.setup import (
    FederationSetup,
    RunRequest,
    SiteLayout,
    load_sites,
    set_up_federation,
    standard_options,
)
from fedpatrol.learning.network import score_batch
from fedpatrol.types import (
    Attack,
    Dataset,
    FamilySplit,
    HotCellSharing,
    Method,
    RoundIndex,
    Seed,
)

OUTPUT = Path("outputs") / "pocs" / "poc_08_audit_and_unexposed.json"
SEEDS = tuple(Seed(s) for s in range(4, 11))
DATASETS = (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.EDGE_IIOT, Dataset.GOTHAM)
ATTACKS = (Attack.CAMOUFLAGE, Attack.INFORMED_BOUNDARY)
METHODS = (
    ("fedpatrol", Method.FEDPATROL),
    ("local_only", Method.LOCAL_ONLY),
    ("logo", Method.LOGO),
    ("ifal", Method.IFAL),
    ("celest", Method.CELEST),
    ("fedmads", Method.FEDMADS),
    ("kafal", Method.KAFAL),
    ("score_ranking", Method.SCORE_RANKING),
)


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    method: Method
    dataset: Dataset
    attack: Attack
    seed: Seed


@dataclass(frozen=True, slots=True)
class Row:
    method: str
    dataset: str
    attack: str
    seed: int
    missed_malware: float
    matched_detection: float
    attacked_site_tpr: float
    unexposed_peer_tpr: float
    fpr_audit_error_ht: float
    fpr_audit_error_naive: float
    quiet_audit_error: float
    true_quiet_mal: float
    est_quiet_mal: float


@lru_cache(maxsize=6)
def _load_setup(dataset: Dataset, seed: Seed) -> tuple[SiteLayout, FederationSetup]:
    layout = SiteLayout(dataset=dataset, concentration=None, site_count=None)
    prepared = load_sites(layout, seed)
    return layout, set_up_federation(prepared, layout, seed, FamilySplit.VALIDATION)


def _eval_split_tpr(
    setup: FederationSetup, weights: np.ndarray, campaigns: Sequence[Campaign]
) -> tuple[float, float]:
    n_sites = len(setup.sites)
    site_weights = np.repeat(weights[None], n_sites, axis=0) if weights.ndim == 1 else weights
    rate = study_config().detection.false_positive_rate
    exposed = [set() for _ in range(n_sites)]
    for camp in campaigns:
        for site in camp.victims:
            exposed[int(site)].add(camp.family)
    queries = [s.test for s in setup.sites]
    nov_fams = list(setup.novel.evaluation.keys())
    nov_mats = [setup.novel.evaluation[f] for f in nov_fams]
    test_scores = [sc.logits for sc in score_batch(site_weights, queries)]
    att_vals: list[float] = []
    unexp_vals: list[float] = []
    for site_idx in range(n_sites):
        tau = _matched_threshold(test_scores[site_idx], rate)
        batch_w = np.repeat(site_weights[[site_idx]], len(nov_mats), axis=0)
        fam_scores = [sc.logits for sc in score_batch(batch_w, nov_mats)]
        for fam, sc in zip(nov_fams, fam_scores, strict=True):
            tpr = float(np.mean(sc >= tau))
            if fam in exposed[site_idx]:
                att_vals.append(tpr)
            else:
                unexp_vals.append(tpr)
    return float(np.mean(att_vals)) if att_vals else float("nan"), float(
        np.mean(unexp_vals)
    ) if unexp_vals else float("nan")


def _run_task(task: Task) -> Row:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    layout, setup = _load_setup(task.dataset, task.seed)
    options = standard_options()
    if task.name == "local_only":
        options = options.model_copy(update={"sharing": HotCellSharing.WITHHELD})
    run = FederatedRun(
        RunRequest(
            layout=layout,
            method=task.method,
            attack=task.attack,
            families=FamilySplit.VALIDATION,
            seed=task.seed,
            options=options,
        ),
        setup,
    )
    n_sites = int(setup.site_count)
    ht_num, ht_den = np.zeros(n_sites), np.zeros(n_sites)
    naive_fp, naive_ben = np.zeros(n_sites), np.zeros(n_sites)
    true_fp, true_ben = np.zeros(n_sites), np.zeros(n_sites)
    est_quiet_list: list[float] = []
    true_quiet_list: list[float] = []
    rounds = study_config().federation.rounds
    prop_floor = study_config().detection.propensity_floor
    is_local_only = task.name == "local_only"

    for r_idx in range(rounds):
        ri = RoundIndex(r_idx)
        inputs = run.open_round(ri)
        readings = inspection_mod.read_windows(inputs)
        selections = inspection_mod.inspect_windows(run.ask_for_inspections(readings))
        lessons = run.close_round(ri, readings, selections)
        for s_idx, sel in zip(run.present_indices(), selections, strict=True):
            rd = readings[int(s_idx)]
            alerted, mal = rd.alerted, rd.window.malicious
            ben = ~mal
            true_fp[int(s_idx)] += float(np.count_nonzero(alerted & ben))
            true_ben[int(s_idx)] += float(np.count_nonzero(ben))
            insp = sel.mask
            naive_fp[int(s_idx)] += float(np.count_nonzero(alerted & insp & ben))
            naive_ben[int(s_idx)] += float(np.count_nonzero(insp & ben))
            pos = insp & mal
            w = 1.0 / np.maximum(sel.inclusion[pos], prop_floor)
            n_f = max(len(alerted), 1)
            ht_num[int(s_idx)] += (
                np.count_nonzero(alerted) - float(np.sum(w * alerted[pos]))
            ) / n_f
            ht_den[int(s_idx)] += 1.0 - float(np.sum(w)) / n_f
            est_quiet_list.append(float(estimate_missed(insp, sel.inclusion, mal, alerted)))
            true_quiet_list.append(float(np.mean(mal & ~alerted)))
        updates_mod.train_sites([lessons], options)

    final_weights = run.learners.separate if is_local_only else run.learners.weights
    att_tpr, unexp_tpr = _eval_split_tpr(setup, final_weights, run.stream.campaigns)
    insp_q = run.finish()
    if is_local_only:
        matched_det = float(np.mean([att_tpr, unexp_tpr]))
    else:
        (dq,) = assessment_mod.assess_models(
            [
                assessment_mod.TrainedModel(
                    run.request,
                    setup,
                    run.learners.weights,
                    run.randomness.evasion,
                    run.desk.calibration.target_rates(),
                    None,
                    None,
                )
            ]
        )
        matched_det = float(dq.matched_detection)

    true_fpr_s = true_fp / np.maximum(true_ben, 1.0)
    est_ht_s = np.clip((ht_num / rounds) / np.maximum(ht_den / rounds, 0.1), 0.0, 1.0)
    est_naive_s = naive_fp / np.maximum(naive_ben, 1.0)
    return Row(
        method=task.name,
        dataset=str(task.dataset),
        attack=str(task.attack),
        seed=int(task.seed),
        missed_malware=float(insp_q.missed_malware),
        matched_detection=matched_det,
        attacked_site_tpr=att_tpr,
        unexposed_peer_tpr=unexp_tpr,
        fpr_audit_error_ht=float(np.mean(np.abs(est_ht_s - true_fpr_s))),
        fpr_audit_error_naive=float(np.mean(np.abs(est_naive_s - true_fpr_s))),
        quiet_audit_error=float(abs(np.mean(est_quiet_list) - np.mean(true_quiet_list))),
        true_quiet_mal=float(np.mean(true_quiet_list)),
        est_quiet_mal=float(np.mean(est_quiet_list)),
    )


def main() -> None:
    t0 = time.perf_counter()
    tasks = [
        Task(name, method, ds, att, seed)
        for name, method in METHODS
        for ds in DATASETS
        for att in ATTACKS
        for seed in SEEDS
    ]
    ctx = get_context("spawn")
    rows: list[Row] = []
    with ctx.Pool(processes=6) as pool:
        rows = list(pool.imap_unordered(_run_task, tasks, chunksize=1))
    dt = round(time.perf_counter() - t0, 1)
    by_m: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_m[r.method].append(r)
    print(f"PoC-08 finished in {dt}s ({len(rows)} rows)")
    print(
        "method          miss   match  att_tpr unexp_tpr | "
        "fpr_err(HT) fpr_err(nv) quiet_err  true_q   est_q"
    )
    for name, _ in METHODS:
        vals = by_m[name]
        print(
            f"{name:14s} {np.mean([r.missed_malware for r in vals]):6.3f} "
            f"{np.mean([r.matched_detection for r in vals]):6.3f} "
            f"{np.mean([r.attacked_site_tpr for r in vals]):8.3f} "
            f"{np.mean([r.unexposed_peer_tpr for r in vals]):9.3f} | "
            f"{np.mean([r.fpr_audit_error_ht for r in vals]):11.4f} "
            f"{np.mean([r.fpr_audit_error_naive for r in vals]):11.4f} "
            f"{np.mean([r.quiet_audit_error for r in vals]):9.4f} "
            f"{np.mean([r.true_quiet_mal for r in vals]):7.4f} "
            f"{np.mean([r.est_quiet_mal for r in vals]):7.4f}"
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"elapsed_seconds": dt, "rows": [asdict(r) for r in rows]}, indent=2))
    tmp.replace(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
