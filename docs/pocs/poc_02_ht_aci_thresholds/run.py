from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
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

from fedpatrol.config import study_config  # noqa: E402
from fedpatrol.evaluation import metrics as metrics_mod  # noqa: E402
from fedpatrol.federation import assessment as assessment_mod  # noqa: E402
from fedpatrol.federation import inspection as inspection_mod  # noqa: E402
from fedpatrol.federation import rounds as rounds_mod  # noqa: E402
from fedpatrol.learning.network import score_batch  # noqa: E402
from fedpatrol.learning.thresholds import conformal_threshold  # noqa: E402
from fedpatrol.types import (  # noqa: E402
    ArrivalPattern,
    Dataset,
    DetectionThreshold,
    FalsePositiveRate,
    Method,
    RoundIndex,
    Seed,
)

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]

TARGET_FPR = 0.05
ALPHA_MIN = 0.005
ALPHA_MAX = 0.15
DENOM_FLOOR = 0.1
EMA_DECAY = 0.4


@dataclass(frozen=True, slots=True)
class AciSpec:
    mode: str
    gamma: float = 0.0
    use_ema: bool = False
    online_apply: bool = True


@dataclass(slots=True)
class _PendingRound:
    due: int
    site: int
    alerts: BoolArr
    inspected: BoolArr
    inclusion: FloatArr
    reported: BoolArr
    true_malicious: BoolArr


@dataclass(slots=True)
class _SiteAci:
    alpha: float = TARGET_FPR
    ema: float = TARGET_FPR
    est_sum: float = 0.0
    true_sum: float = 0.0
    updates: int = 0


SPECS: dict[str, AciSpec] = {
    "static_fedpatrol": AciSpec(mode="static"),
    "ht_aci_g05_final": AciSpec(mode="ht_aci", gamma=0.05, use_ema=False, online_apply=True),
    "ht_aci_g10_final": AciSpec(mode="ht_aci", gamma=0.10, use_ema=False, online_apply=True),
    "ht_aci_g20_final": AciSpec(mode="ht_aci", gamma=0.20, use_ema=False, online_apply=True),
    "ht_aci_g05_ema": AciSpec(mode="ht_aci", gamma=0.05, use_ema=True, online_apply=True),
    "ht_aci_g10_ema": AciSpec(mode="ht_aci", gamma=0.10, use_ema=True, online_apply=True),
    "ht_aci_g20_ema": AciSpec(mode="ht_aci", gamma=0.20, use_ema=True, online_apply=True),
    "ht_aci_g10_eval_only": AciSpec(mode="ht_aci", gamma=0.10, use_ema=False, online_apply=False),
    "ht_aci_g10_ema_eval": AciSpec(mode="ht_aci", gamma=0.10, use_ema=True, online_apply=False),
    "logo_static": AciSpec(mode="static"),
    "logo_naive_benign": AciSpec(mode="naive_benign"),
}

_STATE: dict[str, dict[int, _SiteAci]] = defaultdict(dict)
_PENDING: dict[str, list[_PendingRound]] = defaultdict(list)
_NAIVE_TAUS: dict[str, dict[int, float]] = defaultdict(dict)


def _estimate_ht_fpr(pending: _PendingRound) -> float:
    n = len(pending.alerts)
    if n == 0:
        return TARGET_FPR
    alert_rate = float(np.sum(pending.alerts)) / n
    mal_mask = pending.inspected & pending.reported
    inv_pi = 1.0 / np.maximum(pending.inclusion[mal_mask], 1e-6)
    mal_alert_est = float(np.sum(inv_pi * pending.alerts[mal_mask])) / n
    mal_est = float(np.sum(inv_pi)) / n
    denom = max(1.0 - mal_est, DENOM_FLOOR)
    return float(np.clip((alert_rate - mal_alert_est) / denom, 0.0, 1.0))


def _oracle_fpr(pending: _PendingRound) -> float:
    benign = ~pending.true_malicious
    count = int(np.sum(benign))
    if count == 0:
        return TARGET_FPR
    return float(np.sum(pending.alerts & benign)) / count


def _run_key(attack: object, seed: object) -> str:
    return f"{attack}:{seed}"


def _update_site_aci(state: _SiteAci, pending: _PendingRound, spec: AciSpec) -> None:
    est = _estimate_ht_fpr(pending)
    true_fpr = _oracle_fpr(pending)
    state.est_sum += est
    state.true_sum += true_fpr
    state.updates += 1
    nxt = float(np.clip(state.alpha + spec.gamma * (TARGET_FPR - est), ALPHA_MIN, ALPHA_MAX))
    state.alpha = nxt
    state.ema = (1.0 - EMA_DECAY) * state.ema + EMA_DECAY * nxt


def _apply_online_thresholds(
    run: rounds_mod.FederatedRun,
    readings: Sequence[inspection_mod.SiteReading],
    spec: AciSpec,
) -> tuple[inspection_mod.SiteReading, ...]:
    if not spec.online_apply or spec.mode != "ht_aci":
        return tuple(readings)
    key = _run_key(run.request.attack, run.request.seed)
    site_states = _STATE[key]
    present = run.present_indices()
    cal_scores = score_batch(
        run.learners.held[present], [run.setup.sites[i].threshold for i in present]
    )
    updated: list[inspection_mod.SiteReading] = []
    for idx, (site, rd, cs) in enumerate(zip(present, readings, cal_scores, strict=True)):
        del idx
        alpha = site_states.get(int(site), _SiteAci()).alpha
        tau = conformal_threshold(cs.logits, FalsePositiveRate(alpha))
        updated.append(replace(rd, threshold=tau))
    return tuple(updated)


def _record_naive_taus(run: rounds_mod.FederatedRun) -> None:
    key = _run_key(run.request.attack, run.request.seed)
    w = run.learners.weights
    for site_idx, buf in enumerate(run.learners.buffers):
        data = buf.contents()
        benign = data.flows[~data.labels]
        if len(benign) == 0:
            continue
        logits = score_batch(w[None, :], [benign])[0].logits
        _NAIVE_TAUS[key][site_idx] = float(conformal_threshold(logits, FalsePositiveRate(0.05)))


def _measure_with_custom_own(
    sites: Sequence[metrics_mod.SiteScores],
    taus: Sequence[DetectionThreshold],
) -> object:
    base = metrics_mod.measure_detection(sites)
    own_fpr = float(
        np.mean([float(np.mean(s.test_scores >= t)) for s, t in zip(sites, taus, strict=True)])
    )
    own_det = float(
        np.mean(
            [
                float(np.mean([float(np.mean(fs >= t)) for fs in s.family_scores.values()]))
                for s, t in zip(sites, taus, strict=True)
            ]
        )
    )
    return base.model_copy(
        update={
            "false_positive_rate": type(base.false_positive_rate)(own_fpr),
            "novel_detection": type(base.novel_detection)(own_det),
        }
    )


def _record_pending(
    run: rounds_mod.FederatedRun,
    round_index: RoundIndex,
    adjusted: Sequence[inspection_mod.SiteReading],
    selections: Sequence[object],
) -> None:
    key = _run_key(run.request.attack, run.request.seed)
    due = int(round_index) + int(run.request.options.verdict_delay)
    present = run.present_indices()
    for site, rd, sel, reported in zip(present, adjusted, selections, _LAST_REPORTED, strict=True):
        _PENDING[key].append(
            _PendingRound(
                due=due,
                site=int(site),
                alerts=rd.alerted.copy(),
                inspected=sel.mask.copy(),  # type: ignore[attr-defined]
                inclusion=sel.inclusion.copy(),  # type: ignore[attr-defined]
                reported=reported,
                true_malicious=rd.window.malicious.copy(),
            )
        )


def _settle_pending(key: str, round_index: RoundIndex, spec: AciSpec) -> None:
    still: list[_PendingRound] = []
    for item in _PENDING[key]:
        if item.due <= int(round_index):
            st = _STATE[key].setdefault(item.site, _SiteAci())
            _update_site_aci(st, item, spec)
        else:
            still.append(item)
    _PENDING[key] = still


def _custom_measure(key: str, spec: AciSpec, sites: Sequence[metrics_mod.SiteScores]) -> object:
    if spec.mode == "naive_benign":
        tm = _NAIVE_TAUS.get(key, {})
        taus = [
            DetectionThreshold(tm[i])
            if i in tm
            else conformal_threshold(
                s.threshold_scores, study_config().detection.false_positive_rate
            )
            for i, s in enumerate(sites)
        ]
        return _measure_with_custom_own(sites, taus)
    ss = _STATE.get(key, {})
    taus = [
        conformal_threshold(
            s.threshold_scores,
            FalsePositiveRate(
                ss.get(i, _SiteAci()).ema if spec.use_ema else ss.get(i, _SiteAci()).alpha
            ),
        )
        for i, s in enumerate(sites)
    ]
    return _measure_with_custom_own(sites, taus)


_LAST_REPORTED: list[BoolArr] = []


def _reset_caches() -> None:
    _STATE.clear()
    _PENDING.clear()
    _NAIVE_TAUS.clear()
    _LAST_REPORTED.clear()


@contextmanager
def apply_variant(name: str) -> Generator[None]:
    spec = SPECS[name]
    if spec.mode == "static":
        yield
        return

    _reset_caches()
    orig_close = rounds_mod.FederatedRun.close_round
    orig_ask = rounds_mod.FederatedRun.ask_for_inspections
    orig_assess = assessment_mod.assess_models
    orig_finish = rounds_mod.FederatedRun.finish
    orig_reported = rounds_mod.reported_labels

    def wrapped_reported(window: object, wrong_share: object, generator: object) -> BoolArr:
        labels = orig_reported(window, wrong_share, generator)  # type: ignore[arg-type]
        _LAST_REPORTED.append(labels.copy())
        return labels

    def wrapped_ask(
        self: rounds_mod.FederatedRun, readings: Sequence[inspection_mod.SiteReading]
    ) -> inspection_mod.InspectionRound:
        return orig_ask(self, _apply_online_thresholds(self, readings, spec))

    def wrapped_close(
        self: rounds_mod.FederatedRun,
        round_index: RoundIndex,
        readings: Sequence[inspection_mod.SiteReading],
        selections: Sequence[object],
    ) -> rounds_mod.RunLessons:
        adjusted = _apply_online_thresholds(self, readings, spec)
        _LAST_REPORTED.clear()
        result = orig_close(self, round_index, adjusted, selections)  # type: ignore[arg-type]
        if spec.mode == "ht_aci":
            _record_pending(self, round_index, adjusted, selections)
            _settle_pending(_run_key(self.request.attack, self.request.seed), round_index, spec)
        elif spec.mode == "naive_benign" and int(round_index) == (
            int(study_config().federation.rounds) - 1
        ):
            _record_naive_taus(self)
        return result

    def wrapped_assess(models: Sequence[assessment_mod.TrainedModel]) -> tuple[object, ...]:
        orig_measure = assessment_mod.measure_detection
        out: list[object] = []
        for model in models:
            key = _run_key(model.request.attack, model.request.seed)
            assessment_mod.measure_detection = (  # type: ignore[assignment]
                lambda sites, k=key: _custom_measure(k, spec, sites)
            )
            out.append(orig_assess([model])[0])
        assessment_mod.measure_detection = orig_measure
        return tuple(out)

    def wrapped_finish(self: rounds_mod.FederatedRun) -> object:
        return orig_finish(self)

    rounds_mod.reported_labels = wrapped_reported  # type: ignore[assignment]
    rounds_mod.FederatedRun.ask_for_inspections = wrapped_ask  # type: ignore[method-assign]
    rounds_mod.FederatedRun.close_round = wrapped_close  # type: ignore[method-assign]
    rounds_mod.FederatedRun.finish = wrapped_finish  # type: ignore[method-assign]
    assessment_mod.assess_models = wrapped_assess  # type: ignore[assignment]
    try:
        yield
    finally:
        rounds_mod.reported_labels = orig_reported
        rounds_mod.FederatedRun.ask_for_inspections = orig_ask  # type: ignore[method-assign]
        rounds_mod.FederatedRun.close_round = orig_close  # type: ignore[method-assign]
        rounds_mod.FederatedRun.finish = orig_finish  # type: ignore[method-assign]
        assessment_mod.assess_models = orig_assess
        _reset_caches()


def _build_tasks() -> list[PocTask]:
    seeds = (Seed(1), Seed(2), Seed(3))
    tasks = [
        PocTask(
            variant=PocVariant(
                name=name,
                method=Method.LOGO if name.startswith("logo_") else Method.FEDPATROL,
                patch_module="docs.pocs.poc_02_ht_aci_thresholds.run",
                patch_name=name,
                condition="standard",
            ),
            dataset=ds,
            attacks=ALL_ATTACKS,
            seed=s,
        )
        for name in SPECS
        for ds in ALL_DATASETS
        for s in seeds
    ]
    rob_names = ("static_fedpatrol", "ht_aci_g05_ema", "ht_aci_g10_ema", "ht_aci_g20_ema")
    rob_ds = (Dataset.TON_IOT, Dataset.GOTHAM)
    tasks.extend(
        PocTask(
            variant=PocVariant(
                name=f"{name}__{cond}",
                method=Method.FEDPATROL,
                patch_module="docs.pocs.poc_02_ht_aci_thresholds.run",
                patch_name=name,
                arrivals=arrivals,
                wrong_verdicts=wrong,
                condition=cond,
            ),
            dataset=ds,
            attacks=ALL_ATTACKS,
            seed=s,
        )
        for name in rob_names
        for cond, arrivals, wrong in (
            ("bursts", ArrivalPattern.BURSTS, 0.0),
            ("wrong_10", ArrivalPattern.STEADY, 0.10),
        )
        for ds in rob_ds
        for s in seeds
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
    out = save_rows("poc_02_ht_aci_thresholds", rows, {"elapsed_seconds": round(elapsed, 2)})
    print(f"PoC-02 done in {elapsed:.1f}s -> {out}")
    std_rows = [r for r in rows if r.condition == "standard"]
    print("=== STANDARD (all 4 datasets x 4 attacks, seeds 1-3) ===")
    print(summarize_rows(std_rows, "static_fedpatrol"))
    print(dataset_breakdown(std_rows))
    for cond in ("bursts", "wrong_10"):
        c_rows = [r for r in rows if r.condition == cond]
        print(f"=== CONDITION: {cond} (TON-IoT + Gotham, seeds 1-3) ===")
        print(summarize_rows(c_rows, f"static_fedpatrol__{cond}"))


if __name__ == "__main__":
    main()
