# PoC-04: Unbiased Dev Selection Validation (`seeds 4–10`)

Evaluates the top finalists from `poc_01`–`poc_03` once on development selection seeds `4–10`
(validation families only; confirmation seeds `201–230` remain untouched), alongside:

- `current_fedpatrol` and `logo` baselines,
- faithful exact-budget `celest`, `fedmads`, and `ifal` baselines,
- robustness checks (`bursts`, `wrong_verdicts=0.10`) on TON-IoT and Gotham for HT-ACI,
- an `informed_boundary` threshold-alignment diagnostic comparing `tau_local` vs `tau_shared` on
  the site-only model during evasion.

## Execution

```bash
uv run --locked python docs/pocs/poc_04_dev_selection/run.py --workers 6
```

Raw outputs go to `outputs/pocs/poc_04_dev_selection.json`.

## Results (Dev Selection Seeds 4–10, 4 datasets × 4 attacks = 112 runs/method, `933.7s`, zero budget violations)

| Variant | `miss` | `match` | `own` | `fpr` | vs FedPatrol `miss` (W-L, Δ) | `ton` | `nba` | `edg` | `got` | `nba_inf` | `g_fpr` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`combo__c23_h35_oodloc__ht_aci`** | **`0.042`** | **`0.975`** | **`0.973`** | **`0.049`** | **`60-24, +0.0155`** | `0.057` | `0.078` | `0.022` | `0.013` | `0.174` | **`0.076`** |
| `cluster23_hot35_ood_loc` | **`0.042`** | `0.975` | `0.971` | `0.059` | `60-24, +0.0155` | `0.057` | `0.078` | `0.022` | `0.013` | `0.174` | `0.096` |
| `cluster23_ood_loc` | `0.043` | `0.975` | `0.971` | `0.059` | `62-22, +0.0153` | `0.056` | `0.078` | `0.023` | `0.014` | `0.179` | `0.096` |
| `cluster23_hot35` | `0.044` | `0.976` | `0.971` | `0.059` | `61-22, +0.0138` | `0.062` | `0.075` | `0.022` | `0.017` | `0.171` | `0.097` |
| `current_fedpatrol` | `0.058` | `0.976` | `0.973` | `0.059` | `0-0` | `0.067` | `0.108` | `0.027` | `0.030` | `0.248` | `0.101` |
| `logo` | `0.068` | `0.975` | `0.972` | `0.057` | `30-65, -0.0099` | `0.090` | `0.076` | `0.028` | `0.076` | `0.162` | `0.089` |
| `ifal` | `0.100` | `0.972` | `0.967` | `0.056` | `12-90, -0.0421` | `0.144` | `0.116` | `0.031` | `0.110` | `0.239` | `0.087` |
| `celest` | `0.175` | `0.972` | `0.969` | `0.058` | `5-88, -0.1175` | `0.274` | `0.134` | `0.074` | `0.219` | `0.259` | `0.094` |
| `fedmads` | `0.202` | `0.926` | `0.925` | `0.061` | `3-100, -0.1445` | `0.270` | `0.169` | `0.055` | `0.315` | `0.374` | `0.111` |

- **Robustness (TON-IoT & Gotham, seeds `4–10`)**:
  - `bursts`: `cluster23_hot35_ood_loc` `0.145 / 0.947` vs `current_fedpatrol` `0.169 / 0.946` (`41-14` W-L); `ht_aci_g10_ema_eval` `fpr 0.084 -> 0.036`, `g_fpr 0.120 -> 0.055`.
  - `wrong_10`: `cluster23_hot35_ood_loc` `0.110 / 0.939` vs `current_fedpatrol` `0.133 / 0.943` (`32-21` W-L); `ht_aci_g10_ema_eval` `fpr 0.071 -> 0.048`, `g_fpr 0.094 -> 0.065`.
- **`aligned_tau` diagnostic (`informed_boundary`, 28 runs)**:
  - `aligned_tau_fedpatrol` `0.167 / 0.924` (`nba_inf 0.225`) vs `aligned_tau_logo` `0.130 / 0.938` (`nba_inf 0.163`), `8-19` W-L.
