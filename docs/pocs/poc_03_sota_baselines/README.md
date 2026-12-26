# Historical selector adaptations

These pilot estimates predate the current detector. Use the [comparator definitions](../../manuscript/README.md#comparator-provenance-for-table-2) for manuscript work.

## Methods

All methods run on the exact same `Stage1Net`, 4 local epochs, exact window quota `B_k`, and
development validation families (seeds `1–3`, all 4 datasets × all 4 attacks):

- `celest` (Ongun et al., IEEE TIFS 2025): 50% top global scores + 50% top local unsupervised
  anomaly scores from a per-site `IsolationForest` fitted once on `site.bootstrap`.
- `fedmads` ([arXiv 2612.09536](https://arxiv.org/abs/2612.09536)): dual-space discrepancy between the site's last-sent model
  (`LocalModelRule.LATEST`) and the global model combining latent-space KL divergence on
  softmax-normalized hidden embeddings and predictive cross-entropy (`fedmads` raw sum and
  `fedmads_z` MAD-standardized sum).
- `ifal` (Zong et al., IJCAI 2025): inter-model prediction inconsistency between the site-only model
  (`LocalModelRule.SEPARATE`) and the global model (down-weighting maximally noisy extremes) plus
  intra-model boundary uncertainty, diversified via k-means clustering into `B_k` clusters.

Compared against `current_fedpatrol` and `logo`.

## Execution

```bash
uv run --locked python docs/pocs/poc_03_sota_baselines/run.py
```

Raw outputs go to `outputs/pocs/poc_03_sota_baselines.json`.

## Results (Dev Seeds 1–3, 48 runs per method, zero budget violations)

| Method | `missed_malware` | `matched_detection` | `nba_inf` | `gotham_miss` | Decision |
|---|---:|---:|---:|---:|---|
| `current_fedpatrol` | `0.058` | `0.973` | `0.247` | `0.022` | baseline |
| `logo` | `0.069` | `0.975` | `0.178` | `0.057` | baseline |
| `ifal` (IJCAI 2025) | `0.101` | `0.970` | `0.231` | `0.089` | retain comparator (`2-41` vs FedPatrol on miss) |
| `celest` (IEEE TIFS 2025) | `0.162` | `0.978` | `0.261` | `0.212` | retain comparator (`2-39` on miss; strong `matched_detection`) |
| `fedmads` (arXiv 2612.09536) | `0.183` | `0.940` | `0.375` | `0.279` | retain comparator (`0-44` vs FedPatrol on miss) |
| `fedmads_z` | `0.194` | `0.931` | `0.390` | `0.284` | dominated by raw `fedmads` |
