# Checkpoint anchoring replay

From the repository root, with prepared validation snapshots and the locked Python environment, run one paired case.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m docs.pocs.poc_13_anchor.run \
  --dataset ton_iot --seed 7 --attack informed_boundary
```

Choose a development seed from 1 through 10, a dataset from `ton_iot`, `gotham` and `nbaiot`, and either `camouflage` or `informed_boundary`. The PoC 10 helper selects validation families and checks the 5% inspection budget. The script bypasses the starting-point cache and trains once.

The `final` control sets the anchor share to zero. The distance correction remains enabled for both arms. The `anchored` arm uses the configured initial checkpoint adjustment, which clips the logit difference and gives more weight to initial scores near zero. Both assessments use the same trained weights, site targets and independent copies of the same initial random state for the evader diagnostic. Compare matched and novel detection alongside the achieved false-positive rate and known-family detection. Stream misses and audit errors are shared measurements from one training trajectory.

Each replay replaces `outputs/pocs/checkpoint/<dataset>-<seed>-<attack>.json`. The file records the parameters, input digests, elapsed time for the pair and both sets of outcomes. These development results cannot establish independent generalization.
