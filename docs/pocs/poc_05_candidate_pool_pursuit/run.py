from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.pocs.harness import (  # noqa: E402
    ALL_ATTACKS,
    PocTask,
    PocVariant,
    dataset_breakdown,
    execute_tasks,
    save_rows,
    summarize_rows,
)
from docs.pocs.poc_01_calibrated_pursuit import run as poc1  # noqa: E402

from fedpatrol import baselines as sel_mod  # noqa: E402
from fedpatrol.config import study_config  # noqa: E402
from fedpatrol.core import patrol as pursuit_mod  # noqa: E402
from fedpatrol.federation import inspection as inspection_mod  # noqa: E402
from fedpatrol.federation import rounds as rounds_mod  # noqa: E402
from fedpatrol.learning import FlowScores, score_batch  # noqa: E402
from fedpatrol.types import (  # noqa: E402
    Dataset,
    Method,
    Quota,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
)

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class PoolSpec:
    pool_mult: float
    ood: str = "local"
    hot_share: float = 0.35
    hot_unified: bool = False
    spread_share: float = 1.0


SPECS: dict[str, PoolSpec] = {
    "c23_h35_oodloc_rawhot": PoolSpec(
        pool_mult=0.0, ood="local", hot_share=0.35, spread_share=0.67
    ),
    "top_pool_4x_rawhot": PoolSpec(pool_mult=4.0, ood="local", hot_share=0.35, spread_share=1.0),
    "top_pool_3x_rawhot": PoolSpec(pool_mult=3.0, ood="local", hot_share=0.35, spread_share=1.0),
    "top_pool_2x_rawhot": PoolSpec(pool_mult=2.0, ood="local", hot_share=0.35, spread_share=1.0),
    "top_pool_4x_oodavg": PoolSpec(pool_mult=4.0, ood="avg", hot_share=0.35, spread_share=1.0),
    "top_pool_3x_h50_oodavg": PoolSpec(pool_mult=3.0, ood="avg", hot_share=0.50, spread_share=1.0),
}


def _spread_remainder(
    selected: SelectionMask,
    priority: FloatArr,
    local: FlowScores | None,
    allocation: tuple[int, float, np.random.Generator],
) -> SelectionMask:
    remaining, share, generator = allocation
    spread = 0 if local is None else round(share * remaining)
    greedy = remaining - spread
    if greedy > 0:
        available = np.flatnonzero(~selected)
        selected[available[np.argsort(-priority[available], kind="stable")[:greedy]]] = True
    if local is not None and spread > 0:
        left = np.flatnonzero(~selected)
        seed = int(generator.integers(np.iinfo(np.int32).max).item())
        doubted = FlowScores(local.logits[left], local.embeddings[left])
        picked = poc1._cluster_pick(doubted, priority[left], spread, seed)  # noqa: SLF001
        selected[left[picked]] = True
    return selected


def _select_pool_pursuit(
    spec: PoolSpec,
    view: object,
    quota: Quota,
    generator: np.random.Generator,
) -> SelectionMask:
    scores: ScoreVector = view.scores  # type: ignore[attr-defined]
    threshold = float(view.threshold)  # type: ignore[attr-defined]
    cells = view.cells  # type: ignore[attr-defined]
    hot = view.hot  # type: ignore[attr-defined]
    novelty: FloatArr = view.novelty  # type: ignore[attr-defined]
    local: FlowScores | None = view.second_opinion  # type: ignore[attr-defined]
    n = len(scores)
    if quota >= n:
        return np.ones(n, dtype=np.bool_)
    selected = np.zeros(n, dtype=np.bool_)
    if quota == 0:
        return selected
    cal = None if local is None else poc1._CAL_CACHE.get(id(local))  # noqa: SLF001
    v_spec = poc1.VariantSpec(
        ood=spec.ood,
        cluster_mode="prio",
        spread_share=spec.spread_share,
        hot_share=spec.hot_share,
        hot_unified=spec.hot_unified,
    )
    prio = poc1._priority(v_spec, scores, threshold, (novelty, local, cal))  # noqa: SLF001
    quiet = np.flatnonzero((scores < threshold) & hot[cells])
    hot_key = prio[quiet] if spec.hot_unified else scores[quiet]
    hot_q = round(spec.hot_share * int(quota))
    if hot_q > 0 and len(quiet):
        selected[quiet[np.argsort(-hot_key, kind="stable")[:hot_q]]] = True
    rem = int(quota) - int(np.count_nonzero(selected))
    avail = np.flatnonzero(~selected)
    if rem <= 0 or len(avail) == 0:
        return selected
    if spec.pool_mult <= 0.0 or local is None:
        return _spread_remainder(selected, prio, local, (rem, spec.spread_share, generator))
    # Priority-gated top-pool clustering: keep top `pool_mult * rem` flows by unified priority.
    cap = min(len(avail), max(rem, round(spec.pool_mult * rem)))
    pool = avail[np.argsort(-prio[avail], kind="stable")[:cap]]
    if len(pool) <= rem:
        selected[pool] = True
        return selected
    seed_val = int(generator.integers(np.iinfo(np.int32).max).item())
    doubted = FlowScores(local.logits[pool], local.embeddings[pool])
    picked = poc1._cluster_pick(doubted, prio[pool], rem, seed_val)  # noqa: SLF001
    selected[pool[picked]] = True
    return selected


@contextmanager
def apply_variant(name: str) -> Generator[None]:
    if name in {"current_fedpatrol", "logo"}:
        yield
        return
    if name == "cluster23_hot35_ood_loc":
        with poc1.apply_variant(name):
            yield
        return
    spec = SPECS[name]
    orig_read = rounds_mod.read_windows
    orig_split = inspection_mod.split_window
    orig_sel_pursuit = sel_mod.select_pursuit
    orig_core_pursuit = pursuit_mod.select_pursuit

    def wrapped_read(
        inputs: Sequence[inspection_mod.SiteInput],
    ) -> tuple[inspection_mod.SiteReading, ...]:
        readings = orig_read(inputs)
        poc1._CAL_CACHE.clear()  # noqa: SLF001
        held = np.stack([site.held for site in inputs])
        cal_shared = score_batch(held, [site.calibration for site in inputs])
        loc_idxs = [i for i, s in enumerate(inputs) if s.local is not None]
        cal_local_map: dict[int, FlowScores] = {}
        if loc_idxs:
            loc_w = np.stack([inputs[i].local for i in loc_idxs if inputs[i].local is not None])
            loc_c = score_batch(loc_w, [inputs[i].calibration for i in loc_idxs])
            cal_local_map = dict(zip(loc_idxs, loc_c, strict=True))
        for i, (site_in, rd) in enumerate(zip(inputs, readings, strict=True)):
            if rd.local is not None:
                poc1._CAL_CACHE[id(rd.local)] = poc1._compute_cal_stats(  # noqa: SLF001
                    site_in, rd, cal_shared[i], cal_local_map.get(i)
                )
        return readings

    def wrapped_split(
        view: sel_mod.WindowView,
        quota: Quota,
        shares: sel_mod.BudgetSplit,
        generator: np.random.Generator,
    ) -> sel_mod.WindowSplit:
        new_shares = sel_mod.BudgetSplit(
            patrol=Share(study_config().patrol.patrol_share),
            spread=Share(spec.spread_share),
            rule=shares.rule,
        )
        return orig_split(view, quota, new_shares, generator)

    def wrapped_pursuit(
        view: pursuit_mod.PursuitView,
        quota: Quota,
        generator: np.random.Generator,
    ) -> SelectionMask:
        return _select_pool_pursuit(spec, view, quota, generator)

    rounds_mod.read_windows = wrapped_read
    inspection_mod.read_windows = wrapped_read
    inspection_mod.split_window = wrapped_split
    sel_mod.select_pursuit = wrapped_pursuit
    pursuit_mod.select_pursuit = wrapped_pursuit
    try:
        yield
    finally:
        poc1._CAL_CACHE.clear()  # noqa: SLF001
        rounds_mod.read_windows = orig_read
        inspection_mod.read_windows = orig_read
        inspection_mod.split_window = orig_split
        sel_mod.select_pursuit = orig_sel_pursuit
        pursuit_mod.select_pursuit = orig_core_pursuit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection", action="store_true")
    args = parser.parse_args()
    mod = "docs.pocs.poc_05_candidate_pool_pursuit.run"
    if args.selection:
        seeds = tuple(Seed(s) for s in range(4, 11))
        datasets = (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.EDGE_IIOT, Dataset.GOTHAM)
        picked = ("top_pool_4x_rawhot", "c23_h35_oodloc_rawhot")
        poc_id = "poc_05_selection_lock"
        variants = [
            PocVariant(name=n, method=Method.FEDPATROL, patch_module=mod, patch_name=n)
            for n in picked
        ]
    else:
        seeds = (Seed(1), Seed(2), Seed(3))
        datasets = (Dataset.TON_IOT, Dataset.NBAIOT)
        poc_id = "poc_05_candidate_pool_pursuit"
        variants = [
            PocVariant(name="current_fedpatrol", method=Method.FEDPATROL),
            PocVariant(name="logo", method=Method.LOGO),
            PocVariant(
                name="cluster23_hot35_ood_loc",
                method=Method.FEDPATROL,
                patch_module=mod,
                patch_name="cluster23_hot35_ood_loc",
            ),
            *(
                PocVariant(name=n, method=Method.FEDPATROL, patch_module=mod, patch_name=n)
                for n in SPECS
            ),
        ]
    tasks = [
        PocTask(variant=v, dataset=ds, attacks=ALL_ATTACKS, seed=s)
        for v in variants
        for ds in datasets
        for s in seeds
    ]
    t0 = time.perf_counter()
    rows = execute_tasks(tasks, workers=args.workers)
    elapsed = time.perf_counter() - t0
    out = save_rows(poc_id, rows, {"elapsed_seconds": round(elapsed, 2)})
    print(f"{poc_id} done in {elapsed:.1f}s -> {out}")
    print(summarize_rows(rows, variants[0].name))
    print(dataset_breakdown(rows))


if __name__ == "__main__":
    main()
