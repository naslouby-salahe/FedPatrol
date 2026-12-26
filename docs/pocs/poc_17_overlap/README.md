# Benign overlap sensitivity

From the repository root, run one validation case on a prepared snapshot.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m docs.pocs.poc_17_overlap.run --dataset gotham --seed 7 --attack camouflage
```

The pilot trains FedPatrol once, collects its final evaluation scores and removes each benign test vector equal to any site's bootstrap, threshold or stream vector. Equality uses the complete prepared feature vector before model scaling. The pilot leaves training, calibration, malware scores and online decisions unchanged. It recomputes matched thresholds on the retained benign scores.

In `outputs/pocs/overlap/`, compare `filtered` with `full_common`. Both use sites with at least one retained row. Their local site indices map to the original sites through `common_site_indices`. The `combined` row preserves the full result across all sites. Differences in `delta_pp` are filtered minus full on common sites, in percentage points. Check `support` before interpreting small groups or changes driven by ties.

This sensitivity check covers exact benign vector overlap only. It cannot rule out similar flows, repeated devices, temporal leakage or dependence among observations.
