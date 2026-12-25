# PoC-01: Calibrated Asymmetric Consensus Deficit & Unified Priority-Clustered Pursuit

## Hypothesis

1. **Calibration of local vs. shared logits (`cal_margin_*`)**: The site-specialist model and the
   shared model can have different logit offsets and scales. Subtracting raw logits (`s_local - s_shared`)
   mixes scale differences with true disagreement. Calibrating both against each site's disjoint
   benign calibration pool (`m_k = (s_k - tau_k) / mad_k`, `m_g = (s_g - tau_g) / mad_g`) isolates
   genuine relative suspicion.
2. **Rectified excess & envelope (`cal_margin_rectified`, `cal_margin_envelope`)**: Taking the
   positive excess `max(0, m_k - m_g)` avoids penalizing flows where the local model is more
   confident they are benign, while an envelope term `max(m_g, m_k)` preserves sensitivity to flows
   near either boundary.
3. **Local-manifold novelty (`local_ood_*`)**: Computing Mahalanobis novelty in the site-specialist
   embedding space `h_k` captures anomalies invisible to the global embedding `h_g`.
4. **Unified priority-clustered pursuit (`cluster_*_prio`)**: Replacing the 67%/33% split between
   greedy priority ranking and LoGo's `argmin |s_shared|` cluster sampling with clustering that picks
   the highest unified-priority flow per cluster combines informativeness with diversity.
5. **Hot-cell & patrol budget balance (`hot35_*`, `hot0_*`)**: Testing whether reserving 50% of
   pursuit for hot cells starves diverse coverage against the informed evader on N-BaIoT.

## Execution

```bash
uv run --locked python docs/pocs/poc_01_calibrated_pursuit/run.py
```

Runs on development validation families, seeds `1–3`, all 4 datasets × all 4 attacks (48 runs per
variant). Raw outputs go to `outputs/pocs/poc_01_calibrated_pursuit.json` (first pass) and
`outputs/pocs/poc_01b_calibrated_pursuit.json` (fixed hook pass).

## Results (Dev Seeds 1–3, 48 runs per variant)

- **Rejected — `cal_margin_*`**: Standardizing `s_local - s_shared` by per-site benign `(tau, mad)`
  degraded overall `missed_malware` (`0.058 -> 0.066–0.090`) and hurt Gotham (`0.022 -> 0.047–0.081`).
  Drifting/skewed local benign scales amplify noise.
- **Retained — `local_ood_*`**: Computing Mahalanobis novelty on site-specialist embeddings `h_k`
  alone cut overall `missed_malware` from `0.058` to `0.053` (`22-8` W-L) and lowered N-BaIoT
  `informed_boundary` from `0.247` to `0.210–0.231`.
- **Retained (top finalists) — Unified Priority-Clustered Pursuit**:
  - `cluster23_hot35`: `miss = 0.046` (vs FedPatrol `0.058`, LoGo `0.069`), `match = 0.976` (vs
    FedPatrol `0.973`, LoGo `0.975`), N-BaIoT `informed_boundary = 0.147` (vs FedPatrol `0.247`,
    LoGo `0.178`), Gotham `miss = 0.011` (vs FedPatrol `0.022`, LoGo `0.057`).
  - `cluster23_ood_loc`: `miss = 0.046`, `match = 0.975`, N-BaIoT `informed_boundary = 0.147`,
    Gotham `miss = 0.009`.
  - `cluster23_ood_max`: `miss = 0.046`, `match = 0.976`, N-BaIoT `informed_boundary = 0.150`,
    Gotham `miss = 0.011`.
  - Zero budget violations (`0.000`) on all runs.
