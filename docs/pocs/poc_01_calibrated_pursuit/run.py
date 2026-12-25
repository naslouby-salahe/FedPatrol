from __future__ import annotations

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
    ALL_DATASETS,
    PocTask,
    PocVariant,
    dataset_breakdown,
    execute_tasks,
    save_rows,
    summarize_rows,
)

from fedpatrol.baselines import selection as sel_mod  # noqa: E402
from fedpatrol.config import study_config  # noqa: E402
from fedpatrol.core import pursuit as pursuit_mod  # noqa: E402
from fedpatrol.core.pursuit import robust_standing  # noqa: E402
from fedpatrol.federation import inspection as inspection_mod  # noqa: E402
from fedpatrol.federation import rounds as rounds_mod  # noqa: E402
from fedpatrol.learning.network import FlowScores, score_batch  # noqa: E402
from fedpatrol.learning.thresholds import conformal_threshold, novelty_distance  # noqa: E402
from fedpatrol.types import (  # noqa: E402
    Method,
    Quota,
    ScoreVector,
    Seed,
    SelectionMask,
    Share,
)

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]

MAD_FLOOR = 1e-4
NORMAL_MAD = 1.4826


@dataclass(frozen=True, slots=True)
class VariantSpec:
    opinion: str = "raw_diff"
    ood: str = "global"
    cluster_mode: str = "current"
    spread_share: float = 0.33
    hot_share: float = 0.50
    hot_unified: bool = False
    patrol_share: float = 0.15
    doubt_on_margin: bool = False
    boundary_mode: str = "global"
    envelope_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class _CalStats:
    shared_tau: float
    shared_mad: float
    local_tau: float
    local_mad: float
    local_novelty: FloatArr


SPECS: dict[str, VariantSpec] = {
    "current_fedpatrol": VariantSpec(),
    "cal_margin_signed": VariantSpec(opinion="cal_signed"),
    "cal_margin_rectified": VariantSpec(opinion="cal_rectified"),
    "cal_margin_max": VariantSpec(opinion="cal_max"),
    "cal_margin_envelope": VariantSpec(
        opinion="cal_rectified", boundary_mode="min_abs", envelope_weight=0.4
    ),
    "local_ood_replace": VariantSpec(ood="local"),
    "local_ood_max": VariantSpec(ood="max"),
    "local_ood_avg": VariantSpec(ood="avg"),
    "spread_only_prio": VariantSpec(cluster_mode="prio", spread_share=0.33),
    "cluster_half_prio": VariantSpec(cluster_mode="prio", spread_share=0.50, hot_unified=True),
    "cluster_twothirds_prio": VariantSpec(cluster_mode="prio", spread_share=0.67, hot_unified=True),
    "cluster_all_prio": VariantSpec(
        cluster_mode="prio", spread_share=1.0, hot_unified=True, doubt_on_margin=True
    ),
    "cluster_all_raw_doubt": VariantSpec(
        cluster_mode="prio", spread_share=1.0, hot_unified=True, doubt_on_margin=False
    ),
    "hot35_patrol15": VariantSpec(hot_share=0.35, patrol_share=0.15),
    "hot35_patrol10": VariantSpec(hot_share=0.35, patrol_share=0.10),
    "hot0_patrol15": VariantSpec(hot_share=0.0, patrol_share=0.15),
    "cluster23_hot35": VariantSpec(
        cluster_mode="prio", spread_share=0.67, hot_unified=True, hot_share=0.35
    ),
    "cluster12_hot35": VariantSpec(
        cluster_mode="prio", spread_share=0.50, hot_unified=True, hot_share=0.35
    ),
    "cluster23_cal_rect": VariantSpec(
        opinion="cal_rectified", cluster_mode="prio", spread_share=0.67, hot_unified=True
    ),
    "cluster23_cal_signed": VariantSpec(
        opinion="cal_signed", cluster_mode="prio", spread_share=0.67, hot_unified=True
    ),
    "cluster23_cal_rect_h35": VariantSpec(
        opinion="cal_rectified",
        cluster_mode="prio",
        spread_share=0.67,
        hot_unified=True,
        hot_share=0.35,
    ),
    "cluster23_ood_max": VariantSpec(
        ood="max", cluster_mode="prio", spread_share=0.67, hot_unified=True
    ),
    "cluster23_ood_loc": VariantSpec(
        ood="local", cluster_mode="prio", spread_share=0.67, hot_unified=True
    ),
    "cluster23_hot35_ood_loc": VariantSpec(
        ood="local", cluster_mode="prio", spread_share=0.67, hot_unified=True, hot_share=0.35
    ),
    "cluster23_hot35_ood_max": VariantSpec(
        ood="max", cluster_mode="prio", spread_share=0.67, hot_unified=True, hot_share=0.35
    ),
    "cluster23_cal_env_ood": VariantSpec(
        opinion="cal_rectified",
        ood="max",
        boundary_mode="min_abs",
        envelope_weight=0.4,
        cluster_mode="prio",
        spread_share=0.67,
        hot_unified=True,
        hot_share=0.35,
    ),
}

_CAL_CACHE: dict[int, _CalStats] = {}


def _mad_scale(values: FloatArr) -> float:
    spread = NORMAL_MAD * float(np.median(np.abs(values - np.median(values))))
    return max(spread, MAD_FLOOR)


def _compute_cal_stats(
    site_input: inspection_mod.SiteInput,
    reading: inspection_mod.SiteReading,
    cal_shared: FlowScores,
    cal_local: FlowScores | None,
) -> _CalStats:
    rate = study_config().detection.false_positive_rate
    shared_tau = float(conformal_threshold(cal_shared.logits, rate))
    shared_mad = _mad_scale(cal_shared.logits)
    if cal_local is None or reading.local is None or site_input.local is None:
        return _CalStats(shared_tau, shared_mad, shared_tau, shared_mad, reading.novelty)
    local_tau = float(conformal_threshold(cal_local.logits, rate))
    local_mad = _mad_scale(cal_local.logits)
    local_nov = novelty_distance(reading.local.embeddings, cal_local.embeddings)
    return _CalStats(shared_tau, shared_mad, local_tau, local_mad, local_nov)


def _opinion_term(
    spec: VariantSpec,
    scores: FloatArr,
    local_logits: FloatArr,
    cal: _CalStats | None,
) -> FloatArr:
    if spec.opinion == "raw_diff" or cal is None:
        return local_logits - scores
    m_g = (scores - cal.shared_tau) / cal.shared_mad
    m_k = (local_logits - cal.local_tau) / cal.local_mad
    if spec.opinion == "cal_signed":
        return m_k - m_g
    if spec.opinion == "cal_rectified":
        return np.maximum(0.0, m_k - m_g)
    return np.maximum(m_g, m_k)


def _ood_term(spec: VariantSpec, global_nov: FloatArr, cal: _CalStats | None) -> FloatArr:
    if spec.ood == "global" or cal is None:
        return robust_standing(global_nov)
    z_l = robust_standing(cal.local_novelty)
    if spec.ood == "local":
        return z_l
    z_g = robust_standing(global_nov)
    if spec.ood == "max":
        return np.maximum(z_g, z_l)
    return 0.5 * (z_g + z_l)


def _priority(
    spec: VariantSpec,
    scores: FloatArr,
    threshold: float,
    extras: tuple[FloatArr, FlowScores | None, _CalStats | None],
) -> FloatArr:
    global_nov, local, cal = extras
    settings = study_config().pursuit
    if spec.boundary_mode == "min_abs" and local is not None and cal is not None:
        m_g = (scores - cal.shared_tau) / cal.shared_mad
        m_k = (local.logits - cal.local_tau) / cal.local_mad
        b_term = -np.minimum(np.abs(m_g), np.abs(m_k))
    else:
        b_term = -np.abs(scores - threshold)
    prio = settings.boundary_weight * robust_standing(b_term) + settings.novelty_weight * _ood_term(
        spec, global_nov, cal
    )
    if local is not None:
        op = _opinion_term(spec, scores, local.logits, cal)
        prio = prio + settings.opinion_weight * robust_standing(op)
        if spec.envelope_weight > 0 and cal is not None:
            m_g = (scores - cal.shared_tau) / cal.shared_mad
            m_k = (local.logits - cal.local_tau) / cal.local_mad
            prio = prio + spec.envelope_weight * robust_standing(np.maximum(m_g, m_k))
    return prio


def _cluster_pick(
    opinion: FlowScores,
    key: FloatArr,
    quota: int,
    seed_val: int,
) -> IntArr:
    from sklearn.cluster import KMeans

    doubt = np.exp(-np.logaddexp(0.0, np.abs(opinion.logits)))
    feats = opinion.embeddings.astype(np.float64) * doubt[:, None]
    n_clusters = min(quota, len(feats))
    clusters = KMeans(
        n_clusters=n_clusters,
        n_init=study_config().pursuit.cluster_restarts,
        random_state=seed_val,
    ).fit_predict(feats)
    order = np.lexsort((-key, clusters))
    _, first, sizes = np.unique(clusters[order], return_index=True, return_counts=True)
    turns = np.empty(len(clusters), dtype=np.int64)
    turns[order] = np.arange(len(clusters)) - np.repeat(first, sizes)
    return np.lexsort((-key, turns))[:quota]


def _pick_spread(
    spec: VariantSpec,
    left: IntArr,
    spread: int,
    pack: tuple[FloatArr, FloatArr, FlowScores, _CalStats | None, int],
) -> IntArr:
    scores, prio, local, cal, seed_val = pack
    logits = local.logits[left]
    if spec.doubt_on_margin and cal is not None:
        logits = (logits - cal.local_tau) / cal.local_mad
    doubted = FlowScores(logits, local.embeddings[left])
    key = -np.abs(scores[left]) if spec.cluster_mode == "current" else prio[left]
    return left[_cluster_pick(doubted, key, spread, seed_val)]


def _select_pursuit_poc(
    spec: VariantSpec,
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
    cal = None if local is None else _CAL_CACHE.get(id(local))
    prio = _priority(spec, scores, threshold, (novelty, local, cal))
    quiet = np.flatnonzero((scores < threshold) & hot[cells])
    hot_key = prio[quiet] if spec.hot_unified else scores[quiet]
    hot_q = round(spec.hot_share * int(quota))
    if hot_q > 0 and len(quiet):
        selected[quiet[np.argsort(-hot_key, kind="stable")[:hot_q]]] = True
    rem = int(quota) - int(np.count_nonzero(selected))
    spread = 0 if local is None else round(spec.spread_share * rem)
    avail = np.flatnonzero(~selected)
    greedy = rem - spread
    if greedy > 0:
        selected[avail[np.argsort(-prio[avail], kind="stable")[:greedy]]] = True
    if local is not None and spread > 0:
        left = np.flatnonzero(~selected)
        seed_val = int(generator.integers(np.iinfo(np.int32).max).item())
        selected[_pick_spread(spec, left, spread, (scores, prio, local, cal, seed_val))] = True
    return selected


@contextmanager
def apply_variant(name: str) -> Generator[None]:
    if name not in SPECS or name == "current_fedpatrol":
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
        _CAL_CACHE.clear()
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
                _CAL_CACHE[id(rd.local)] = _compute_cal_stats(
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
            patrol=Share(spec.patrol_share),
            spread=Share(spec.spread_share),
            rule=shares.rule,
        )
        return orig_split(view, quota, new_shares, generator)

    def wrapped_pursuit(
        view: pursuit_mod.PursuitView,
        quota: Quota,
        generator: np.random.Generator,
    ) -> SelectionMask:
        return _select_pursuit_poc(spec, view, quota, generator)

    rounds_mod.read_windows = wrapped_read
    inspection_mod.read_windows = wrapped_read
    inspection_mod.split_window = wrapped_split
    sel_mod.select_pursuit = wrapped_pursuit
    pursuit_mod.select_pursuit = wrapped_pursuit
    try:
        yield
    finally:
        _CAL_CACHE.clear()
        rounds_mod.read_windows = orig_read
        inspection_mod.read_windows = orig_read
        inspection_mod.split_window = orig_split
        sel_mod.select_pursuit = orig_sel_pursuit
        pursuit_mod.select_pursuit = orig_core_pursuit


def main() -> None:
    seeds = (Seed(1), Seed(2), Seed(3))
    selected_names = (
        "current_fedpatrol",
        "cal_margin_signed",
        "cal_margin_rectified",
        "cal_margin_max",
        "cal_margin_envelope",
        "local_ood_replace",
        "local_ood_max",
        "local_ood_avg",
        "cluster23_hot35",
        "cluster12_hot35",
        "cluster23_cal_rect",
        "cluster23_cal_signed",
        "cluster23_cal_rect_h35",
        "cluster23_ood_max",
        "cluster23_ood_loc",
        "cluster23_cal_env_ood",
    )
    variants = [
        PocVariant(name="logo", method=Method.LOGO),
        *(
            PocVariant(
                name=name,
                method=Method.FEDPATROL,
                patch_module="docs.pocs.poc_01_calibrated_pursuit.run",
                patch_name=name,
            )
            for name in selected_names
        ),
    ]
    tasks = [
        PocTask(variant=v, dataset=ds, attacks=ALL_ATTACKS, seed=s)
        for v in variants
        for ds in ALL_DATASETS
        for s in seeds
    ]
    t0 = time.perf_counter()
    rows = execute_tasks(tasks)
    elapsed = time.perf_counter() - t0
    out = save_rows("poc_01b_calibrated_pursuit", rows, {"elapsed_seconds": round(elapsed, 2)})
    print(f"PoC-01b done in {elapsed:.1f}s -> {out}")
    print(summarize_rows(rows, "current_fedpatrol"))
    print(dataset_breakdown(rows))


if __name__ == "__main__":
    main()
