# Separating distance scoring from feedback

Run a single paired development case from the repository root with prepared validation snapshots.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m docs.pocs.poc_16_deployment.run \
  --dataset ton_iot --seed 7 --attack informed_boundary
```

Choose `ton_iot`, `gotham` or `nbaiot`, either `camouflage` or `informed_boundary`, and a development seed from 1 through 10. The output replaces `outputs/pocs/deployment/<dataset>-<seed>-<attack>.json`.

The replay trains once. Two calibration rules see the same arriving verdicts and sampling probabilities. All assessments start from identical model weights and random state. Every arm shares the current live additions and swaps. Only the raw score arm disables the checkpoint adjustment.

| Arm | Local distance term | Feedback when the target is exceeded |
|---|---|---|
| raw_score | Off | Curved |
| previous | Off | Piecewise linear |
| distance_only | On | Piecewise linear |
| curvature_only | Off | Curved |
| combined | On | Curved |

Compare raw_score with combined to isolate both score corrections together at identical feedback. This diagnostic has no planned hypothesis test. The `previous` arm reconstructs the prior deployment scoring control from `bf8013b` using the score formula from `ce6a4c8`. It applies piecewise linear calibration to the current live policy. Alert swaps can change the feedback, so the resulting thresholds and performance need not reproduce either historical run. Compare `combined` against `curvature_only` for the effect of the distance score, and against `distance_only` for the threshold adjustment. Only the combined record carries the shared training and inspection evidence. The replay checks that switching the feedback leaves matched, pooled, known-family and diagnostic detection unchanged. Use [PoC 14](../poc_14_operating_point/README.md) to verify inspection masks and model weights against the earlier model-only alert policy.

These runs use development data. Keep them separate from the validation study tables.
