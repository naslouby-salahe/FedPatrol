# PoC-08: Operational Risk Auditing & Unexposed-Peer Transfer

## Hypothesis
1. **Collaborative Transfer (`unexposed_peer_tpr`):** Compared against standalone `local_only` (identical `PRIORITY_CLUSTERED` + `LOCAL_MANIFOLD` + same-rate patrol + local buffer, zero `FedAvg` and zero hot-cell sharing), federated `FedPatrol` delivers large TPR gains on never-attacked peer sites ($k \notin \mathcal{V}_f$).
2. **Positivity-Preserving Risk Auditing (Prop. A):** Because deterministic FAL selectors (`LoGo`, `IFAL`, `CELEST`, `FedMADS`, `KAFAL`, `score_ranking`) assign $\pi_i = 0$ to uninspected flows, their operational FPR and quiet-malware estimates suffer selection bias, whereas `FedPatrol`'s exact-propensity complementary HT estimator remains nearly unbiased.

## Protocol
- Development validation families, seeds `4–10` (confirmation seeds `201–230` untouched).
- All 4 datasets × `camouflage` & `informed_boundary`.

## Run
```bash
uv run --locked python docs/pocs/poc_08_audit_and_unexposed/run.py
```
