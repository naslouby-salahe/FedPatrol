# Combined operating point replay

From the repository root with the locked environment and prepared validation snapshots, run one paired case.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m docs.pocs.poc_14_operating_point.run \
  --dataset nbaiot --seed 7 --attack informed_boundary
```

Choose development seeds 1 through 10, datasets `ton_iot`, `gotham` or `nbaiot`, and scenarios `camouflage` or `informed_boundary`. PoC 10 fixes the split to validation and checks the 5% inspection budget.

Two independent FedPatrol instances share a starting setup and seed. The baseline recreates the scientific settings of `74a35df` in the current simulator by switching to model-only alerts without additions or swaps, removing both deployment score adjustments and restoring linear asymmetric feedback before the first round. The combined arm uses verdict-memory additions and alert swaps and the current checkpoint, distance and curved feedback rules. The replay verifies site inspection masks, quota fulfillment, cumulative novel arrivals, inspected novel counts and final model weights. At each round the cumulative reduction in misses must equal the running total of additional and promoted novel catches minus displaced novel catches. A displacement can increase misses. The replay also verifies that swaps preserve total alert count and that net false positives reconcile with the participating sites.

Each case replaces `outputs/pocs/operating_point/<dataset>-<seed>-<attack>.json`. The `differences` object separates new alerts, swaps, promotions and displacements. Use `net_novel_caught` for the reduction in missed flows and `net_false_positives` for the change in false alarms. Each equals additions plus promotions minus displacements in the corresponding category. Rate changes are combined minus baseline in percentage points. The stream false-positive rate measures the operational alert cost. The separate held-out false-positive rate measures detector performance at evaluation. Use PoC 13 to isolate checkpoint scoring. A paired case is development evidence only.

After all 24 paired cases for seeds 7 through 10, run `.venv/bin/python -B -m docs.pocs.poc_14_operating_point.summarize`. It checks the current code and configuration, consistency of each dataset digest, quotas and cumulative counts. The output gives equal weight to each available case within each group. Rates are percentages. The evader diagnostic is defined only for informed-boundary cases.

Each arm records original, projected and score-assisted audit errors. Compare estimators within the same arm. The assisted estimator uses predictions made before inspection and corrects them with the very same inspected verdicts. The baseline arm also computes the newer diagnostics retrospectively.
