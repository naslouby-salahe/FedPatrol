# Paired calibration replay

Run from the repository root with prepared validation snapshots and the locked environment.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m docs.pocs.poc_12_calibration.run --dataset gotham --seed 4 --attack camouflage
```

Choose `ton_iot`, `gotham` or `nbaiot` and `camouflage` or `informed_boundary`. Seeds 1–3 cover exploration and 4–6 cover development selection. The helper fixes validation families and checks the 5% inspection budget.

Each invocation replaces one JSON file under `outputs/pocs/calibration/`. The two FedPatrol arms differ only in evaluation feedback. The control uses symmetric error correction. The candidate uses curved correction for overshoot. Compare `false_positive_rate` and `novel_detection` across arms. Calculate the absolute gap from 0.05 per case before averaging. Compare `fpr_audit_error` with `projected_fpr_audit_error` within one arm. The script checks that stream misses, matched detection and audit errors agree across arms. The projected estimator can be biased.

Results include source, configuration and dataset digests. The paired elapsed time includes setup and assessment and can include cache hits. It cannot establish a per-method runtime advantage.
