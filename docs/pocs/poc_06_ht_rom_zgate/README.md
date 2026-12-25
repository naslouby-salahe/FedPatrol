# PoC-06: Stabilized Unclipped Ratio-of-Means + Influence-Function Deadzone Calibration (`ht_rom_zgate`)

## Hypothesis

Based on the exact finite-sample bias/variance analysis of `poc_02`:

1. Replacing round-level clipped mean-of-ratios with **unclipped pooled Ratio-of-Means**
   (`u_bar = mean(u_t)`, `d_bar = max(mean(d_t), 0.1)`) eliminates zero-clipping bias on rare
   `K_t >= 1` rounds and denominator Jensen bias under `wrong_10` and `bursts`.
2. Adding an **influence-function SE deadzone (`z`-gate)** with non-overshooting gain `kappa = 1.0`
   and tighter upper cap (`0.10` or one-sided `0.05`) keeps well-calibrated sites (`ton_iot`,
   `edge_iiot`) at `0.050`, removes the `gamma * T = 2.0` open-loop overshoot on `nbaiot`, and still
   corrects genuinely drifting sites (`gotham`).

Because every variant is strictly decoupled (`eval_only`, zero feedback into online pursuit or
training), all calibrators are evaluated from the exact same single simulation pass per
`(dataset, attack, seed)` with zero test leakage.

## Execution

```bash
uv run --locked python docs/pocs/poc_06_ht_rom_zgate/run.py --workers 4
```

Evaluates seeds `1–3` (tuning) and seeds `4–10` (selection) across all 4 datasets × 4 attacks, plus
`bursts` and `wrong_10` on TON-IoT and Gotham. Raw outputs go to `outputs/pocs/poc_06_ht_rom_zgate.json`.

## Results (`268.4s`, zero test leakage, zero pursuit/training feedback)

### Standard (`selection seeds 4–10`, 112 runs/variant)

| Variant | `fpr` (std) | `own_det` | `ton` | `nba` | `edg` | `got` | `nba_b_std` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static` | `0.059` (`0.029`) | `0.973` | `0.049` | `0.043` | `0.044` | `0.101` | `0.008` |
| `aci_g10_ema_eval` | `0.048` (`0.019`) | `0.974` | `0.045` | `0.035` | `0.040` | `0.074` | `0.011` |
| **`rom_damped_c15`** | **`0.053` (`0.021`)** | **`0.974`** | **`0.049`** | **`0.037`** | **`0.046`** | **`0.082`** | **`0.008`** |
| `rom_z164_c10` | `0.054` (`0.023`) | `0.973` | `0.048` | `0.038` | `0.043` | `0.087` | `0.009` |
| `rom_z196_c10` | `0.054` (`0.024`) | `0.973` | `0.048` | `0.038` | `0.043` | `0.087` | `0.009` |
| `rom_z196_c05` | `0.053` (`0.024`) | `0.971` | `0.046` | `0.036` | `0.043` | `0.086` | `0.007` |

### Robustness (`seeds 1–10`, TON-IoT & Gotham)

- **`bursts`**: `static` `fpr 0.083 / own 0.937 (ton 0.048, got 0.117)`; `aci_g10_ema_eval` collapsed
  `ton` to **`0.019`** (`own 0.913`, `-2.4 pp`); **`rom_damped_c15`** stayed rock-solid
  (`ton 0.045`, `got 0.098`, `own 0.934`).
- **`wrong_10`**: `static` `fpr 0.070 / own 0.935 (ton 0.048, got 0.092)`; `aci_g10_ema_eval`
  undershot `ton` to **`0.030`** (`own 0.919`, `-1.6 pp`); **`rom_damped_c15`** stayed rock-solid
  (`ton 0.046`, `got 0.083`, `own 0.933`).

**Decision — RETAIN `rom_damped_c15`** (unclipped pooled HT ratio-of-means, `kappa=1.0`,
`[0.005, 0.15]`, zero `z_crit` tuning): eliminates `aci_g10_ema_eval`'s burst/noise collapse and
N-BaIoT variance doubling while lowering Gotham FPR by `-1.9 pp` and improving `own_det` (`0.973 -> 0.974`).
