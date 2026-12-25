# PoC-05: Priority-Gated Top-Pool Clustering & Hot-Cell Ranking Isolation

## Hypothesis

In `poc_01b`, unified priority-clustered pursuit (`cluster23_hot35`, `cluster23_ood_loc`) cut overall
`missed_malware` from `0.058` to `0.046` and slashed N-BaIoT `informed_boundary` from `0.247` to
`0.147`, while TON-IoT `missed_malware` ticked up slightly (`0.078 -> 0.085–0.087`). Two candidate
causes are tested cleanly on TON-IoT + N-BaIoT (`seeds 1–3`, all 4 attacks, lightweight `workers=1`):

1. **`hot_unified=True` vs. raw `scores[quiet]`** inside hot cells (`c23_h35_oodloc_rawhot`).
2. **Clustering all remaining flows vs. priority-gated top-$k \cdot \text{rem}$ pool** (`k in {2, 3, 4}`),
   avoiding spending pursuit slots on low-priority benign clusters.

## Execution

```bash
uv run --locked python docs/pocs/poc_05_candidate_pool_pursuit/run.py --workers 1
```

Raw outputs go to `outputs/pocs/poc_05_candidate_pool_pursuit.json`.

## Results (Dev Seeds 1–3, TON-IoT & N-BaIoT × 4 attacks = 24 runs/variant, `633.5s`, zero budget violations)

| Variant | `miss` | `match` | vs FedPatrol `miss` (W-L, Δ) | `ton` (`miss`/`match`) | `nba` | `nba_inf` | Decision |
|---|---:|---:|---|---:|---:|---:|---|
| `current_fedpatrol` | `0.092` | `0.960` | `0-0` | `0.078 / 0.922` | `0.105` | `0.247` | baseline |
| `logo` | `0.091` | `0.965` | `8-11, +0.0009` | `0.100 / 0.930` | `0.081` | `0.178` | baseline |
| `cluster23_hot35_ood_loc` | `0.077` | `0.965` | `8-8, +0.0144` | `0.087 / 0.931` | `0.067` | `0.151` | superseded by raw hot-cell variants |
| **`c23_h35_oodloc_rawhot`** | **`0.073`** | **`0.966`** | **`13-4, +0.0189`** | **`0.072 / 0.933`** | `0.074` | `0.181` | finalist (best TON-IoT + match) |
| **`top_pool_4x_rawhot`** | **`0.072`** | **`0.965`** | **`11-6, +0.0201`** | **`0.077 / 0.931`** | **`0.066`** | **`0.154`** | finalist (best combined + faster) |
| `top_pool_3x_rawhot` | `0.071` | `0.964` | `13-5, +0.0205` | `0.075 / 0.928` | `0.067` | `0.165` | strong alternative |
| `top_pool_2x_rawhot` | `0.078` | `0.962` | `13-6, +0.0135` | `0.080 / 0.925` | `0.077` | `0.193` | pool too narrow |

Keeping raw `scores[quiet]` inside hot cells (`hot_unified=False`) eliminated the TON-IoT regression
(`0.087 -> 0.072–0.077`), and priority-gated `4 * rem` top-pool clustering cut N-BaIoT
`informed_boundary` to `0.154` (vs LoGo `0.178`) with faster `KMeans`.

## Head-to-Head Lock on Dev Selection Seeds `4–10` (`155.4s`, 112 runs/variant)

| Variant | `miss` | `match` | `own` | `fpr` | `ton` | `nba` | `edg` | `got` | `nba_inf` | `g_fpr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cluster23_hot35_ood_loc` (PoC-04)** | **`0.042`** | `0.975` | `0.971` | `0.059` | `0.057` | `0.078` | `0.022` | **`0.013`** | **`0.174`** | `0.096` |
| `c23_h35_oodloc_rawhot` | `0.043` | **`0.977`** | **`0.973`** | **`0.058`** | **`0.055`** | `0.079` | `0.022` | `0.018` | `0.180` | `0.095` |
| `top_pool_4x_rawhot` | `0.047` | `0.976` | `0.972` | `0.062` | `0.067` | `0.076` | `0.020` | `0.027` | `0.175` | `0.109` |

**Locked decision**: per the pre-registered selection rule, adopt **`cluster23_hot35_ood_loc`**
(`hot_share=0.35`, unified priority ranking in hot cells, `spread_share=0.67` priority-clustered
pursuit, local-manifold Mahalanobis OOD) paired with **`rom_damped_c15`** deployment calibration.
