# Equal inspection budget comparison

Run from the repository root with prepared validation snapshots and the locked environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m docs.pocs.poc_15_comparators.run \
  --dataset ton_iot --seed 7 --attack informed_boundary
```

The four arms are FedPatrol, LoGo, local patrol and score ranking. Each uses the same 5% budget, setup, seed and scenario. The replay checks the novel arrival counts, quotas and eligible flows in each round, and reconciles missed flows by site. Adaptive workloads may differ in their features. The inspection budget does not constrain the alert count.

Repeat for `ton_iot`, `gotham` and `nbaiot`, seeds 7 through 10, and `camouflage` and `informed_boundary`. Each call replaces one JSON in `outputs/pocs/comparators/`. After the same 24 cases of [PoC 14](../poc_14_operating_point/README.md), run the cross-check.

```sh
.venv/bin/python -B -m docs.pocs.poc_15_comparators.summarize > outputs/pocs/comparators/summary.csv
```

The summary requires matching inputs and identical FedPatrol outputs across both experiments. Each row averages four reused seeds. Rates are percentages, audit errors are percentage points, and the last three columns are pooled counts per thousand active flows. With unsupported flows, audit errors describe this simulation only. These development results cannot replace the planned full comparisons.
