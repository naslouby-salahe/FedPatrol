# Proof-of-Concept Workspace

Lightweight, reproducible experiments that test candidate mechanisms and baseline comparisons
before any change enters `src/fedpatrol/` or `configs/study.yaml`.

## Rules

- Reuse `fedpatrol` production components and prepared datasets; never duplicate the simulator.
- Write raw JSON outputs only under `outputs/pocs/` (gitignored).
- Use development validation families only:
  - seeds `1–3` for exploration and design iteration;
  - seeds `4–10` for development selection (previously reused);
  - seeds `31–40` for full development studies after integration;
  - never touch confirmation seeds `201–230` (test families).
- Keep CPU-only execution, at most 6 spawned worker processes, and 1 BLAS thread per worker.
- Record every PoC decision (`retain`, `improve`, `combine`, `reject`, `revisit`) and its exact
  numbers in `docs/research_log.yaml`.

## Current replay

[PoC 17](poc_17_overlap/README.md) excludes benign test vectors already seen across sites. [PoC 16](poc_16_deployment/README.md) isolates distance scoring and curved feedback. [PoC 15](poc_15_comparators/README.md) compares four methods at the same inspection budget. [PoC 14](poc_14_operating_point/README.md) is the current comparison against the prior operating point. It checks identical inspection masks and trained weights. [PoC 13](poc_13_anchor/README.md) isolates the checkpoint correction. [PoC 12](poc_12_calibration/README.md) compares feedback rules with the other mechanisms held at their current settings. Use the original source revision for historical numbers.

## Historical registry

Prior runs and decisions belong to the [archive](../archive/README.md). Check the associated source revision before replay.

| ID | Directory | Hypothesis / Mechanism | Seed Scope | Status |
|---|---|---|---|---|
| `poc_01` | `poc_01_calibrated_pursuit/` | Calibrated asymmetric consensus deficit, local-manifold novelty, and unified priority-clustered pursuit improve missed malware and close the N-BaIoT `informed_boundary` gap vs LoGo | `1–3` | done |
| `poc_02` | `poc_02_ht_aci_thresholds/` | Exact-propensity complementary Horvitz-Thompson Adaptive Conformal Inference (HT-ACI) restores Gotham own-threshold FPR near 5% without test leakage or overfitting | `1–3` | done |
| `poc_03` | `poc_03_sota_baselines/` | Faithful exact-budget comparisons against CELEST, FedMADS, and IFAL under identical `Stage1Net`, 4 local epochs, and seeds | `1–3` | done |
| `poc_04` | `poc_04_dev_selection/` | Unbiased selection validation of top finalists from `poc_01`–`poc_03` plus `informed_boundary` threshold-alignment diagnostic | `4–10` | done |
| `poc_05` | `poc_05_candidate_pool_pursuit/` | Priority-gated top-pool clustering (`k * rem`) and raw hot-cell ranking to eliminate the TON-IoT miss regression while preserving N-BaIoT `informed_boundary` gains | `1–3` | done |
| `poc_06` | `poc_06_ht_rom_zgate/` | Unclipped pooled ratio-of-means + influence-function SE deadzone (`z`-gate) + non-overshooting cap to fix `poc_02` clipping bias, `wrong_10`/burst Jensen bias, and N-BaIoT variance spike | `1–10` | done |
| `poc_07` | `poc_07_byzantine_quorum/` | Multi-site hot-cell quorum (`>=2` sites or per-site cap `1.0` + min `2.0`) to eliminate single-Byzantine hot-cell forgery (Prop. 5) | `4–10` | done |
| `poc_08` | `poc_08_audit_and_unexposed/` | Operational risk-audit error (Prop. A complementary HT vs. deterministic SOTA) and `attacked_site` vs. `unexposed_peer` TPR (`FedPatrol` vs. `local_only`) | `4–10` | done |
| `poc_09` | `poc_09_fractional_patrol/` | Exact small quotas with positive sampling support under camouflage | `1, 4` | integrated |
| `poc_10` | `poc_10_alert_cost/` | Smooth discount for already alerted flows at 5% | `1–10` | integrated for whole patrol slots |
| `poc_11` | `poc_11_verdict_memory/` | Prior local verdicts as additional ranking evidence at 5% | `1–10` | integrated nearest-class ratio |

## Verdict memory replay

From the repository root, run one validation cell at a time against manifest-checked prepared arrays. Repeat for `ton_iot`, `nbaiot`, `gotham` and both `camouflage` and `informed_boundary`. Use 1–3 for exploration and 4–10 for the recorded selection comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python -m docs.pocs.poc_11_verdict_memory.run --seed 4 --dataset ton_iot --attack informed_boundary
```

Outputs under `outputs/pocs/verdict_memory/` pair the previous ranking (`base`), production (`near`) and a symmetric cost variant (`echo`). The last adds back the positive logit excess over the threshold, leaving a cost of softplus applied to negative absolute distance. Use six equally weighted cells per seed, or two for Gotham alone. For audit errors, lower means closer agreement with the simulated truth. The actual false-positive rate is a separate measure.

## Alert cost replay

Use the same manifest-verified snapshots as PoC 09. Run one cell per invocation. Select a dataset from `ton_iot`, `nbaiot`, `gotham` and a scenario from `camouflage`, `informed_boundary`. Keep exploration seeds 1–3 separate from selection seeds 4–10.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python docs/pocs/poc_10_alert_cost/run.py --dataset ton_iot --seed 4 --attack informed_boundary
```

Each JSON file in `outputs/pocs/alert_cost/` pairs the original score (`base`), the smooth cost without verdict memory (`soft`) and LoGo. Average the six paired differences within each seed before summarizing across seeds. All arms use validation families.

## Fractional patrol replay

Use the prepared snapshots already on disk. The replay verifies array hashes against the local manifests and does not rebuild raw captures. Run the following once for each seed (1 and 4).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python docs/pocs/poc_09_fractional_patrol/run.py --seed 4
```

Each output in `outputs/pocs/fractional_patrol_<seed>.json` records code and data digests. Compare the fractional exchange with dropping patrol and always exchanging one candidate. The control is LoGo. These are development snapshots, separate from the study publication pipeline.

## Running a PoC

From the repository root:

```bash
uv run --locked python docs/pocs/poc_01_calibrated_pursuit/run.py
```

Raw results are written to `outputs/pocs/<poc_id>.json`.
