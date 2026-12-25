# PoC-02: Exact-Propensity Complementary HT-ACI Threshold Calibration

## Hypothesis

Gotham's own-threshold false positive rate averages ~9.5% against a 5% target because benign traffic
shifts temporally after the static split-conformal calibration window. Because FedPatrol enforces a
strictly positive inclusion probability $\pi_i > 0$ on every flow, each site can estimate its true
round-$t$ benign FPR without test leakage via the complementary Horvitz-Thompson estimator:

$$\widehat{\mathrm{FPR}}_k^{(t)} = \mathrm{clip}\!\left(\frac{\frac{1}{N}\sum_i a_i - \frac{1}{N}\sum_{i:A_i=1}\frac{y_i a_i}{\pi_i}}{\max\!\left(1 - \frac{1}{N}\sum_{i:A_i=1}\frac{y_i}{\pi_i},\ 0.1\right)},\ 0,\ 1\right)$$

and adapt its conformal level on the disjoint calibration pool via adaptive conformal inference:

$$\alpha_k^{(t+1)} = \mathrm{clip}\!\left(\alpha_k^{(t)} + \gamma\left(\alpha_{\text{target}} - \widehat{\mathrm{FPR}}_k^{(t)}\right),\ \alpha_{\min},\ \alpha_{\max}\right).$$

Controls compare against static split-conformal ($\gamma = 0$) and naive unweighted benign-verdict
calibration on LoGo (where $\pi_i \in \{0, 1\}$ is unknown / deterministic).

## Execution

```bash
uv run --locked python docs/pocs/poc_02_ht_aci_thresholds/run.py
```

Runs on development validation families, seeds `1–3`, all 4 datasets × all 4 attacks, plus `bursts`
and `wrong_verdicts=0.10` on TON-IoT and Gotham. Raw outputs go to
`outputs/pocs/poc_02_ht_aci_thresholds.json`.

## Results (Dev Seeds 1–3, 48 runs/variant standard; 24 runs/variant bursts & wrong_10)

- **Best variant — `ht_aci_g10_eval_only` / `ht_aci_g10_ema_eval`** (adapts deployment `alpha_k`
  via complementary HT FPR estimate while keeping the online pursuit/alert threshold fixed at 0.05):
  - Standard: `miss = 0.058` (zero change), `match = 0.973` (zero change), overall `fpr = 0.055`
    (down from `0.064`), Gotham `fpr = 0.095–0.097` (down from `0.122`), TON-IoT `0.041`,
    N-BaIoT `0.043–0.044`, Edge-IIoTset `0.039–0.040`.
- **Online threshold updates (`ht_aci_g*_final/ema`) — rejected**:
  - Standard: slightly hurt `miss` (`0.058 -> 0.060`, N-BaIoT `informed_boundary` `0.247 -> 0.268–0.283`)
    and gave worse Gotham FPR (`0.104–0.108`) than `eval_only` (`0.095–0.097`).
  - Bursts: raised `miss` from `0.169` to `0.181–0.211` (raising `tau` during a burst hides quiet
    malicious flows from pursuit).
- **Causal bound note**: Two Gotham IP camera sites (`museum`, `street`) shift from `0.041–0.046` on
  `site.stream` to `0.293–0.332` on `site.test`. No causal stream-only calibrator can anticipate a
  post-stream step shift, explaining why Gotham FPR bottoms out near `0.095` rather than `0.050`.
- **Fixed `logo_naive_benign` control** (`outputs/pocs/poc_02_naive_control.json`, TON-IoT & Gotham,
  seeds `1–3`, `camouflage` + `boundary`, `114.3s`):
  - `logo_static`: `own_det = 0.956`, `fpr = 0.084` (`ton = 0.048`, `got = 0.120`).
  - `logo_naive_benign`: **`own_det` collapsed `0.956 -> 0.916` (`-4.0 pp`)**, `ton_fpr` overshot to
    **`0.062`**, `got_fpr` collapsed to **`0.022`** — confirming severe selection bias when
    calibrating thresholds on unweighted inspected benign verdicts under deterministic active learning
    (`pi_i in {0, 1}`).
