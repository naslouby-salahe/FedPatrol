from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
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
from fedpatrol.core.pursuit import robust_standing  # noqa: E402
from fedpatrol.federation import inspection as inspection_mod  # noqa: E402
from fedpatrol.federation import rounds as rounds_mod  # noqa: E402
from fedpatrol.types import Method, Quota, Seed  # noqa: E402

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]

PROB_FLOOR = 1e-5
_IF_CACHE: dict[int, object] = {}
_SHARED_EMB_CACHE: dict[int, FloatArr] = {}
_ANOMALY_CACHE: dict[int, FloatArr] = {}


def _sigmoid(logits: FloatArr) -> FloatArr:
    return np.clip(np.exp(-np.logaddexp(0.0, -logits)), PROB_FLOOR, 1.0 - PROB_FLOOR)


def _softmax(matrix: FloatArr) -> FloatArr:
    shifted = matrix - matrix.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return np.clip(exps / np.maximum(exps.sum(axis=1, keepdims=True), 1e-12), 1e-9, 1.0)


def _celest_rows(view: sel_mod.WindowView, quota: Quota) -> IntArr:
    n = len(view.scores)
    if quota >= n:
        return np.arange(n, dtype=np.int64)
    half = round(0.5 * int(quota))
    top_global = np.argsort(-view.scores, kind="stable")[:half]
    selected = np.zeros(n, dtype=np.bool_)
    selected[top_global] = True
    rem = int(quota) - int(np.count_nonzero(selected))
    if rem <= 0:
        return np.flatnonzero(selected)
    anom = _ANOMALY_CACHE.get(id(view.scores), view.novelty)
    avail = np.flatnonzero(~selected)
    top_anom = avail[np.argsort(-anom[avail], kind="stable")[:rem]]
    selected[top_anom] = True
    return np.flatnonzero(selected)


def _fedmads_rows(view: sel_mod.WindowView, quota: Quota, *, standardize: bool) -> IntArr:
    if view.local is None:
        raise ValueError("fedmads requires local model scores")
    p_loc = _sigmoid(view.local.logits)
    p_glo = _sigmoid(view.scores)
    ce = -p_loc * np.log(p_glo) - (1.0 - p_loc) * np.log(1.0 - p_glo)
    emb_glo = _SHARED_EMB_CACHE.get(id(view.scores))
    if emb_glo is None:
        kl = np.zeros_like(ce)
    else:
        qz_loc = _softmax(view.local.embeddings.astype(np.float64))
        qz_glo = _softmax(emb_glo.astype(np.float64))
        kl = np.sum(qz_loc * (np.log(qz_loc) - np.log(qz_glo)), axis=1)
    score = robust_standing(kl) + robust_standing(ce) if standardize else kl + ce
    return np.argsort(-score, kind="stable")[: int(quota)]


def _ifal_rows(view: sel_mod.WindowView, quota: Quota, generator: np.random.Generator) -> IntArr:
    from sklearn.cluster import KMeans

    if view.local is None:
        raise ValueError("ifal requires site-only model scores")
    p_loc = _sigmoid(view.local.logits)
    p_glo = _sigmoid(view.scores)
    p_mid = 0.5 * (p_loc + p_glo)
    kl_l = p_loc * np.log(p_loc / p_mid) + (1.0 - p_loc) * np.log((1.0 - p_loc) / (1.0 - p_mid))
    kl_g = p_glo * np.log(p_glo / p_mid) + (1.0 - p_glo) * np.log((1.0 - p_glo) / (1.0 - p_mid))
    js = 0.5 * (kl_l + kl_g)
    # Down-weight extreme ambiguous noise where both models are near 0.5 entropy saturation.
    ent_loc = -p_loc * np.log(p_loc) - (1.0 - p_loc) * np.log(1.0 - p_loc)
    ent_glo = -p_glo * np.log(p_glo) - (1.0 - p_glo) * np.log(1.0 - p_glo)
    inter = js * (1.0 - 0.5 * (ent_loc + ent_glo) / np.log(2.0))
    intra = ent_glo / np.log(2.0)
    score = robust_standing(inter) + robust_standing(intra)
    n = len(score)
    if quota >= n:
        return np.arange(n, dtype=np.int64)
    seed_val = int(generator.integers(np.iinfo(np.int32).max).item())
    feats = view.local.embeddings.astype(np.float64)
    clusters = KMeans(
        n_clusters=int(quota),
        n_init=study_config().pursuit.cluster_restarts,
        random_state=seed_val,
    ).fit_predict(feats)
    order = np.lexsort((-score, clusters))
    _, first, sizes = np.unique(clusters[order], return_index=True, return_counts=True)
    turns = np.empty(n, dtype=np.int64)
    turns[order] = np.arange(n) - np.repeat(first, sizes)
    return np.lexsort((-score, turns))[: int(quota)]


def _fit_if(site_key: int, observed: NDArray[np.float32]) -> object:
    from sklearn.ensemble import IsolationForest

    if site_key not in _IF_CACHE:
        model = IsolationForest(
            n_estimators=100,
            max_samples=min(256, len(observed)),
            random_state=site_key & 0xFFFFFFFF,
            n_jobs=1,
        )
        model.fit(observed)
        _IF_CACHE[site_key] = model
    return _IF_CACHE[site_key]


@contextmanager
def apply_variant(name: str) -> Generator[None]:
    if name in {"current_fedpatrol", "logo"}:
        yield
        return

    _IF_CACHE.clear()
    _SHARED_EMB_CACHE.clear()
    _ANOMALY_CACHE.clear()

    orig_read = rounds_mod.read_windows
    orig_select = sel_mod.select_flows
    orig_inspect_select = inspection_mod.select_flows

    def wrapped_read(
        inputs: Sequence[inspection_mod.SiteInput],
    ) -> tuple[inspection_mod.SiteReading, ...]:
        readings = orig_read(inputs)
        _SHARED_EMB_CACHE.clear()
        _ANOMALY_CACHE.clear()
        for idx, (site_in, rd) in enumerate(zip(inputs, readings, strict=True)):
            _SHARED_EMB_CACHE[id(rd.scores.logits)] = rd.scores.embeddings
            if name == "celest":
                site_key = (id(site_in.observed), idx)
                forest = _fit_if(hash(site_key), site_in.observed)
                _ANOMALY_CACHE[id(rd.scores.logits)] = -forest.score_samples(rd.window.flows)  # type: ignore[attr-defined]
        return readings

    def wrapped_select(
        method: Method,
        view: sel_mod.WindowView,
        quota: Quota,
        generator: np.random.Generator,
    ) -> sel_mod.Selection:
        if name == "celest":
            rows = _celest_rows(view, quota)
            return sel_mod._inspect_exactly(view, rows)  # noqa: SLF001
        if name in {"fedmads", "fedmads_z"}:
            rows = _fedmads_rows(view, quota, standardize=(name == "fedmads_z"))
            return sel_mod._inspect_exactly(view, rows)  # noqa: SLF001
        if name == "ifal":
            rows = _ifal_rows(view, quota, generator)
            return sel_mod._inspect_exactly(view, rows)  # noqa: SLF001
        return orig_select(method, view, quota, generator)

    rounds_mod.read_windows = wrapped_read
    inspection_mod.read_windows = wrapped_read
    sel_mod.select_flows = wrapped_select
    inspection_mod.select_flows = wrapped_select
    try:
        yield
    finally:
        rounds_mod.read_windows = orig_read
        inspection_mod.read_windows = orig_read
        sel_mod.select_flows = orig_select
        inspection_mod.select_flows = orig_inspect_select
        _IF_CACHE.clear()
        _SHARED_EMB_CACHE.clear()
        _ANOMALY_CACHE.clear()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = (Seed(1), Seed(2), Seed(3))
    variants = [
        PocVariant(name="current_fedpatrol", method=Method.FEDPATROL),
        PocVariant(name="logo", method=Method.LOGO),
        PocVariant(
            name="celest",
            method=Method.SCORE_RANKING,
            patch_module="docs.pocs.poc_03_sota_baselines.run",
            patch_name="celest",
        ),
        PocVariant(
            name="fedmads",
            method=Method.KAFAL,
            patch_module="docs.pocs.poc_03_sota_baselines.run",
            patch_name="fedmads",
        ),
        PocVariant(
            name="fedmads_z",
            method=Method.KAFAL,
            patch_module="docs.pocs.poc_03_sota_baselines.run",
            patch_name="fedmads_z",
        ),
        PocVariant(
            name="ifal",
            method=Method.LOGO,
            patch_module="docs.pocs.poc_03_sota_baselines.run",
            patch_name="ifal",
        ),
    ]
    tasks = [
        PocTask(variant=v, dataset=ds, attacks=ALL_ATTACKS, seed=s)
        for v in variants
        for ds in ALL_DATASETS
        for s in seeds
    ]
    t0 = time.perf_counter()
    rows = execute_tasks(tasks, workers=args.workers)
    elapsed = time.perf_counter() - t0
    out = save_rows("poc_03_sota_baselines", rows, {"elapsed_seconds": round(elapsed, 2)})
    print(f"PoC-03 done in {elapsed:.1f}s -> {out}")
    print(summarize_rows(rows, "current_fedpatrol"))
    print(dataset_breakdown(rows))


if __name__ == "__main__":
    main()
