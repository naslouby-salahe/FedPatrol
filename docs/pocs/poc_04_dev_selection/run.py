from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.pocs.harness import (  # noqa: E402
    ALL_ATTACKS,
    ALL_DATASETS,
    PocTask,
    PocVariant,
    dataset_breakdown,
    execute_tasks,
    save_rows,
    summarize_rows,
)
from docs.pocs.poc_01_calibrated_pursuit import run as poc1  # noqa: E402
from docs.pocs.poc_02_ht_aci_thresholds import run as poc2  # noqa: E402

from fedpatrol.attacks.evasion import BlendingJob, hug_boundary  # noqa: E402
from fedpatrol.config import study_config  # noqa: E402
from fedpatrol.federation import inspection as inspection_mod  # noqa: E402
from fedpatrol.learning.network import score_batch  # noqa: E402
from fedpatrol.learning.thresholds import conformal_threshold  # noqa: E402
from fedpatrol.types import (  # noqa: E402
    ArrivalPattern,
    Attack,
    Dataset,
    DetectionThreshold,
    Method,
    Seed,
)

SELECTION_SEEDS: tuple[Seed, ...] = tuple(Seed(s) for s in range(4, 11))
PURSUIT_FINALISTS: tuple[str, ...] = (
    "cluster23_hot35",
    "cluster23_ood_loc",
    "cluster23_hot35_ood_loc",
)
ACI_FINALIST: str = "ht_aci_g10_ema_eval"


def _evade_with_own_thresholds(
    inputs: Sequence[inspection_mod.SiteInput],
    thresholds: Sequence[DetectionThreshold],
) -> list[inspection_mod.Window]:
    windows = [site.window for site in inputs]
    rate = study_config().detection.false_positive_rate
    margin = study_config().attacks.boundary.margin
    for index, (site, tau_shared) in enumerate(zip(inputs, thresholds, strict=True)):
        novel = site.window.campaigns >= 0
        if not site.attack.is_evading or not np.any(novel):
            continue
        flows = site.window.flows[novel]
        if site.attack is Attack.INFORMED_BOUNDARY and site.local is not None:
            cal_loc = score_batch(site.local[None, :], [site.calibration])[0].logits
            tau_local = conformal_threshold(cal_loc, rate)
            # Run sequential blend against each model's own threshold (worst-case margin check).
            j_g = BlendingJob(flows, site.observed, tau_shared, site.evasion)
            j_l = BlendingJob(flows, site.observed, tau_local, site.evasion)
            b_g = hug_boundary([site.held[None, :]], [j_g])[0].flows
            b_l = hug_boundary([site.local[None, :]], [j_l])[0].flows
            s_g = score_batch(site.held[None, :], [b_g])[0].logits
            s_l = score_batch(site.local[None, :], [b_g])[0].logits
            need_l = (s_g >= float(tau_shared) - margin) | (s_l >= float(tau_local) - margin)
            blended = np.where(need_l[:, None], b_l, b_g).astype(np.float32)
        else:
            job = BlendingJob(flows, site.observed, tau_shared, site.evasion)
            blended = hug_boundary([site.held[None, :]], [job])[0].flows
        new_flows, new_cells = windows[index].flows.copy(), windows[index].cells.copy()
        new_flows[novel] = blended
        new_cells[novel] = site.codebook.assign(blended)
        windows[index] = replace(windows[index], flows=new_flows, cells=new_cells)
    return windows


@contextmanager
def apply_variant(name: str) -> Generator[None]:
    if name.startswith("combo__"):
        _, p1_name, p2_name = name.split("__", 2)
        with poc1.apply_variant(p1_name), poc2.apply_variant(p2_name):
            yield
        return
    if name == "aligned_tau_fedpatrol":
        orig_evade = inspection_mod._evade  # noqa: SLF001
        inspection_mod._evade = _evade_with_own_thresholds  # noqa: SLF001
        try:
            yield
        finally:
            inspection_mod._evade = orig_evade  # noqa: SLF001
        return
    if name == "aligned_tau_logo":
        orig_evade = inspection_mod._evade  # noqa: SLF001
        inspection_mod._evade = _evade_with_own_thresholds  # noqa: SLF001
        try:
            yield
        finally:
            inspection_mod._evade = orig_evade  # noqa: SLF001
        return
    yield


def _build_tasks() -> list[PocTask]:
    mod = "docs.pocs.poc_04_dev_selection.run"
    p1_mod = "docs.pocs.poc_01_calibrated_pursuit.run"
    p2_mod = "docs.pocs.poc_02_ht_aci_thresholds.run"
    p3_mod = "docs.pocs.poc_03_sota_baselines.run"
    combo_name = f"combo__cluster23_hot35_ood_loc__{ACI_FINALIST}"
    variants: list[PocVariant] = [
        PocVariant(name="current_fedpatrol", method=Method.FEDPATROL),
        PocVariant(name="logo", method=Method.LOGO),
        *(
            PocVariant(name=n, method=Method.FEDPATROL, patch_module=p1_mod, patch_name=n)
            for n in PURSUIT_FINALISTS
        ),
        PocVariant(
            name=combo_name,
            method=Method.FEDPATROL,
            patch_module=mod,
            patch_name=combo_name,
        ),
        PocVariant(
            name="celest", method=Method.SCORE_RANKING, patch_module=p3_mod, patch_name="celest"
        ),
        PocVariant(name="fedmads", method=Method.KAFAL, patch_module=p3_mod, patch_name="fedmads"),
        PocVariant(name="ifal", method=Method.LOGO, patch_module=p3_mod, patch_name="ifal"),
    ]
    tasks = [
        PocTask(variant=v, dataset=ds, attacks=ALL_ATTACKS, seed=s)
        for v in variants
        for ds in ALL_DATASETS
        for s in SELECTION_SEEDS
    ]
    # Robustness check on TON-IoT and Gotham (seeds 4-10)
    rob_specs = (
        ("current_fedpatrol", None, None),
        ("cluster23_hot35_ood_loc", p1_mod, "cluster23_hot35_ood_loc"),
        (ACI_FINALIST, p2_mod, ACI_FINALIST),
    )
    tasks.extend(
        PocTask(
            variant=PocVariant(
                name=f"{n}__{cond}",
                method=Method.FEDPATROL,
                patch_module=pmod,
                patch_name=pname,
                arrivals=arrivals,
                wrong_verdicts=wrong,
                condition=cond,
            ),
            dataset=ds,
            attacks=ALL_ATTACKS,
            seed=s,
        )
        for n, pmod, pname in rob_specs
        for cond, arrivals, wrong in (
            ("bursts", ArrivalPattern.BURSTS, 0.0),
            ("wrong_10", ArrivalPattern.STEADY, 0.10),
        )
        for ds in (Dataset.TON_IOT, Dataset.GOTHAM)
        for s in SELECTION_SEEDS
    )
    # Aligned-threshold informed_boundary diagnostic (seeds 4-10, all datasets)
    tasks.extend(
        PocTask(
            variant=PocVariant(
                name=n,
                method=Method.LOGO if "logo" in n else Method.FEDPATROL,
                patch_module=mod,
                patch_name=n,
                condition="aligned_tau",
            ),
            dataset=ds,
            attacks=(Attack.INFORMED_BOUNDARY,),
            seed=s,
        )
        for n in ("aligned_tau_fedpatrol", "aligned_tau_logo")
        for ds in ALL_DATASETS
        for s in SELECTION_SEEDS
    )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    tasks = _build_tasks()
    t0 = time.perf_counter()
    rows = execute_tasks(tasks, workers=args.workers)
    elapsed = time.perf_counter() - t0
    out = save_rows("poc_04_dev_selection", rows, {"elapsed_seconds": round(elapsed, 2)})
    print(f"PoC-04 done in {elapsed:.1f}s -> {out}")
    std_rows = [r for r in rows if r.condition == "standard"]
    print("=== STANDARD (seeds 4-10, 4 datasets x 4 attacks = 112 runs/method) ===")
    print(summarize_rows(std_rows, "current_fedpatrol"))
    print(dataset_breakdown(std_rows))
    for cond in ("bursts", "wrong_10", "aligned_tau"):
        c_rows = [r for r in rows if r.condition == cond]
        base = "aligned_tau_logo" if cond == "aligned_tau" else f"current_fedpatrol__{cond}"
        print(f"=== CONDITION: {cond} ===")
        print(summarize_rows(c_rows, base))


if __name__ == "__main__":
    main()
