# FedPatrol: Coordinated Log-Escape Inspection for Collaborative IoT Malware Detection

**Stable ID:** `C2` | **Acronym:** `FPAT` (*FedPatrol*) | **Authoritative File:** `docs/FedPatrol.md` *(supersedes `ConDefer-FL` / `CDFL` v3.1)*  
**Doctoral Thesis Scope:** *Collaborative Malware Detection with Federated Learning in IoT Networks*  
**Status:** `CONFIRMED_BLUEPRINT` — Mathematically proved, unit-tested (`15/15 pytest`), dev-selected (`seeds [1,2,3]`, `val_novel_fams`), and confirmed on **10 untouched paired seeds (`[101..110]`, `test_novel_fams`)** across 4 real public IoT datasets.  
**Frozen PoC Provenance:** `poc/configs/final_v4.json` (`sha256: ac64edbaddeb6f29`) | Source bundle `sha256: 9ff817a114c77b3d` | `20` API-verified arXiv PDFs in `literature/`  
**Target Q1 Venues:** *IEEE Internet of Things Journal (IoTJ)* (primary), *IEEE Transactions on Information Forensics and Security (TIFS)*, *IEEE Transactions on Dependable and Secure Computing (TDSC)*, *Computer Networks* (Elsevier). *(Note: **Computers & Security** is explicitly excluded due to its active editorial moratorium on AI/ML submissions.)*

**File locations:** paths under `poc/`, `literature/` and `archive/` refer to the original research workspace. Those files are not in this repository.

---

### Document Scope & Maturity Matrix

This document is a **complete, zero-ambiguity research and implementation specification** separating what is already verified today from what is specified for the full journal-scale implementation:

| Component | Status | Authoritative Section |
|---|---|---|
| KL-regularized log-escape game, proofs (Lemma 1, Thms. 1–2, Props. 3–5), exact-quota dependent rounding, HT audit | **Verified & unit-tested** (`15/15 pytest`) | §6, §7, §12.3 |
| Exact numerical constants, solver bisections, `Dual-Signal Pursuit`, `HotCellTracker`, `VerdictBuffer`, `Stage1Net`, `PD-PDR` plugin | **Verified in `poc/src/`** | §7, §8 |
| 4 real public IoT datasets (`gotham2025`, `nbaiot`, `ton_net`, `edge_iiot`), G0/G1/G2 audit, E1–E3, 14+2 comparators, A1–A7, ST-1..ST-5 | **Verified (`10` untouched seeds)** | §9.1–9.2, §10, §11 |
| Federated per-site `RobustScaler` everywhere *(reconciling PoC helper `sim_v4.py::build_bootstrap_and_scaler`)* | **Specified for full implementation** | §4.3, Alg. 1 |
| `Gotham2025` 10-second bidirectional flow aggregation & `IoT-PRISM 1.3` integration | **Specified for full implementation** | §9.3 |
| Attacked-site vs. unexposed-peer (never-attacked site) TPR, 1-epoch personalization, heterogeneous budgets, $K \in \{8,12,40,78\}$ scale-up, 30-seed H1–H4 matrix, explicit integer Byzantine counts $f \in \{1,2,3\}$ | **Specified for full implementation** | §10.4–10.5, §12.1–12.3 |

### Changes to the method since the proof of concept

The results in §11 come from the proof of concept, before these changes. Results of the current method, and the versions that were tried and rejected, are in [`research_log.yaml`](research_log.yaml).

| Part | Earlier PoC / Dev | Current Production (`src/fedpatrol/`, commit `afe6d97`) |
|---|---|---|
| Pursuit | Boundary + global novelty; later added local-global second opinion and separate doubt spreading (`hot_share=0.50`, `spread_share=0.33`) | Unified `PRIORITY_CLUSTERED` pursuit: ranks hot-cell candidates and within-cluster representatives by the same boundary + local-manifold novelty + signed second-opinion priority (`hot_share=0.35`, `spread_share=0.67`) |
| Novelty (OOD) | Global shared-embedding Mahalanobis distance (`thr_ben`) | `OodRule.LOCAL_MANIFOLD`: Mahalanobis distance in the local site model's embedding space relative to disjoint `thr_ben` reference embeddings |
| Threshold calibration | Fixed split-conformal $\alpha = 0.05$ on `thr_ben` | Eval-only `CalibrationRule.COMPLEMENTARY_HT`: unclipped pooled complementary Horvitz–Thompson ratio-of-means FPR estimator with damped target adjustment ($\kappa = 1.0$, clamped to $[0.005, 0.15]$); never feeds back into training or window selection |
| Patrol share $\kappa$ | `0.50` | `0.15` |
| Local epochs | `2` | `4`, for every method |
| Threat model | E1, E2 and E3 | Adds `informed_boundary`, evaluating both shared and local models against their own aligned split-conformal thresholds (`tau_shared`, `tau_local`) |
| SOTA baselines | `LoGo`, `KAFAL`, `novelty_sampling`, `conformal_deferral`, `cell_coverage`, etc. | Adds faithful exact-budget `CELEST` (global score + local `IsolationForest`), `FedMADS` (latent KL + predictive cross-entropy), and `IFAL` (entropy-weighted JS inconsistency + embedding clustering) |
| `HotCellTracker` quorum | `largest_site_count=5.0`, `fewest_malicious=1.0` (1 dishonest site forges a hot cell in 1 round) | `site_cap_1_min_2` (`largest_site_count=1.0`, `fewest_malicious=2.0`): 5× vote cap; single dishonest site needs ≥ 3 consecutive rounds (`2.8525 ≥ 2.0`, after 2 rounds `1.95 < 2.0`) |
| Standalone baseline & audit metrics | Federated/centralized comparators only; no exposure split or audit-error outputs | Adds `Method.LOCAL_ONLY` (`0` coordination & `0` model bytes, separate per-site models), `attacked_site_detection`, `unexposed_peer_detection`, `fpr_audit_error`, and `quiet_audit_error` |
| Worker DuckDB memory | `query_memory_gib=3` could OOM inside `worker_memory_gib=2` (`RLIMIT_DATA`) | `configure_query_db` clamps `memory_limit` to `min(query_memory_gib, rlimit_gib / 2)` (`1.0 GiB` under `2 GiB` worker cap) while preserving `preserve_insertion_order=true` |
| Patrol rates | Planned by the sites together (Alg. 3) | Same rate for every cell of a site (`fedpatrol`). Alg. 3 is retained as the comparator `planned_patrol` |
| Main claim | Coordination game | Exact per-window quotas with unified priority-clustered pursuit, local-manifold OOD, and complementary HT evaluation calibration; coordination (`planned_patrol`) is evaluated separately and shows no significant gain over same-rate patrol |

**What this means for the rest of the document.** The game in §6.1–§6.4 and Alg. 3 describe `planned_patrol` (not the deployed same-rate `fedpatrol`). §6.8 presents the theory that directly governs the deployed framework (Proposition A, eval-only ratio-of-means corollary, and Proposition C). Historical PoC results in §11.1–§11.4 are retained verbatim for provenance; current production evidence on fresh development seeds `31–40` is reported in §11.5 (`results/validation_*/`).

---

## 1. Research Motivation, Operational Setting & Root-Cause Diagnosis

Real-world collaborative IoT malware detection operates as a **two-stage selective-inspection loop** across $K$ decentralized sites (homes, industrial plants, campus segments, enterprise gateways):

1. Each site $k \in \{1,\dots,K\}$ runs a lightweight **Stage-1 neural detector** $f_{\theta_t}(x)$ locally on arriving telemetry windows $X_k^t$ of size $N_k^t$.
2. Because Stage-2 deep forensics (sandbox detonation, packet forensics, or SOC analyst triage) is strictly capacity-bound, site $k$ may inspect **at most $B_k = \lfloor b_k N_k^t \rfloor$ flows per window** ($b_k \in (0,1)$) to obtain ground-truth verdicts for continual collaborative retraining.

The core unresolved question is:

> **Given hard, site-specific Stage-2 inspection budgets and no sharing of raw traffic or labels, how should a federation coordinate *which* site inspects *which* network behaviors so that emerging and camouflaged malware families are discovered early, blocked everywhere, and resilient to prevalence bursts and dishonest peers?**

### 1.1 Why Federated Learning Is Scientifically Essential (and Why Plain `FedAvg` Is Not Enough)

Recent multi-testbed evidence (Noura & Salman 2026a, `arXiv:2612.13972`) shows that when labeled attacks are plentiful locally, weight averaging alone (`FedAvg`) often fails to beat standalone local models. In `ConDefer-FL v3.1`, inspection was purely local and collaboration was limited to plain `FedAvg`. **FedPatrol** makes federation intrinsic to the *inspection policy itself* by exploiting a fundamental security asymmetry:

> **Malware can camouflage itself as behavior that is common—and therefore expensive to inspect—at one IoT site, while remaining rare and cheap to inspect at a different site with a distinct traffic profile.**

Instead of treating Non-IID cross-site heterogeneity solely as an optimization nuisance, **FedPatrol converts cross-site traffic heterogeneity into a measurable collaborative detection dividend** (Theorem 2).

### 1.2 Root-Cause Diagnosis of Superseded `ConDefer-FL v3.1`

Independent mathematical and code audits (archived under `archive/temp_audit1.md`, `archive/temp_audit2.md`, `archive/temp_audit3.md`) verified six fatal flaws in `ConDefer-FL v3.1` (`poc/src/legacy_v31.py`):

1. **Unbounded-Below Neural DR Risk:** In `OCV-FedDR`, $\tilde\ell_i(z) = c_i(z) + \frac{A_i}{\pi_i}(\ell(z, y_i) - c_i(z))$. For inspected flows ($A_i = 1$) with $\pi_i < 1$ and $\beta_k^* > 0$, the control variate $c_i(z)$ receives strictly negative weight $(1 - 1/\pi_i) < 0$. Because $c_i(z) \to +\infty$ as $|z| \to \infty$, $\inf_z \tilde\ell_i(z) = -\infty$, destabilizing multi-epoch Adam optimization.
2. **Self-Imputation Gradient Degeneracy:** Setting $\hat\mu_t = 0.9 p_t + 0.05$ with $\mathrm{gate} = 1$ yields logit gradient $0.1\beta(p_t - 0.5)$ at round start—nearly indistinguishable from pure IPW and offering minimal variance reduction.
3. **Wrong Variance Target:** Optimizing scalar *loss* variance rather than *gradient* variance fails to guarantee SGD/Adam learning-variance dominance.
4. **Incorrect MNAR Framing:** Because $A_i \sim \mathrm{Bern}(\pi_k(x_i))$ depends only on observed features $x_i$ and past history $\mathcal{F}_{t-1}$, $A_i \perp Y_i \mid X_i, \mathcal{F}_{t-1}$. The missingness mechanism is **Missing At Random (MAR) by design** (Rubin 1976), not MNAR.
5. **Expected-Only Budget Control:** Stream-CRC (`calibrate_crc_lambda`) controls only marginal expected rate $\mathbb{E}_{X \sim P_k}[\pi_k(X; \hat\lambda_k)] \le b_k$ under exchangeability. During non-exchangeable burst waves (`ST-2`), single-round overshoots reach **`maxViol = 0.0866`** on a `0.05` target (**+173% spike**).
6. **Discarded Verdict History & Uncoordinated Inspection:** Training solely on each window's ~15–50 inspected flows discarded scarce historical verdicts, and inspection made zero use of peer sites.

---

## 2. Verified Research Gap, Closest Related Work & Portfolio Non-Overlap

### 2.1 Critical Contrast with Closest Prior Art

| Framework / Method | Setting | Budget Guarantee | Opponent / Camouflage | Heterogeneity Effect on Coordination | Federated Role | Debiased / Bounded Learner |
|---|---|---|---|---|---|---|
| **Mohr & Weinshall 2026** (`arXiv:2608.18634`) | Federated active learning (shared cells) | Hard quota | None (one-time coverage) | **Helps most under IID** (avoids redundant labels) | Server-coordinated cell coverage | Standard supervised |
| **cSamp** (Sekar et al. 2008) | Single-owner network monitoring | Per-router capacity | None (flow deduplication) | Topology-driven | Centralized LP | N/A (no learning) |
| **Kodialam & Lakshman 2003** | Single-network IDS sampling game | Total link budget | Strategic path choice | Path-flow asymmetry | Centralized | N/A |
| **LoGo** (Kim et al. 2023, `arXiv:2303.12317`) | Federated active learning | Hard quota | None | Diversity + uncertainty | Local clustering + global unc. | Standard supervised |
| **KAFAL** (Cao et al. 2023) | Non-IID federated active learning | Hard quota | None | Local-global KL specialization | Per-client KL scoring | Compensatory update |
| **LeaDQ** (Sun et al. 2024, `arXiv:2412.08138`) | Streaming FAL | Soft/budgeted | None | MARL reward on server val set | Learned query policy | Requires labeled server pool |
| **FairFAL** (Zong & Huang 2026, `arXiv:2603.10341`) | Extreme Non-IID FAL | Hard quota | None | Minority-class balancing | Class-fair acquisition | Standard supervised |
| **Active Stat. Inference** (Zrnic & Candès 2024, `arXiv:2403.03208`) | Single-party estimation | Expected/budget | None | N/A | Single-party | Known-propensity DR/IPW |
| **Conformal PID** (Angelopoulos et al. 2023, `arXiv:2307.16895`) | Time-series calibration | Long-run $O(1/T)$ | None | N/A | Single-party | N/A |
| **`ConDefer-FL v3.1`** *(superseded)* | Federated IoT cascade | Expected only (CRC) | Score-only floor | Unused | Plain `FedAvg` only | Unbounded `OCV-FedDR` |
| **`FedPatrol` (Ours)** | **Collaborative IoT malware detection** | **Exact hard quota (`0.0000` viol.)** | **Policy-aware camouflage (E2) & boundary evasion (E3)** | **Helps most under Non-IID** *(Theorem 2 — opposite of Mohr & Weinshall!)* | **KL-regularized log-escape game + attention-only verdict sharing + `FedAvg`** | **Calibrated verdict buffer + optional bounded `PD-PDR` plugin** |

**Decisive Distinction vs. Mohr & Weinshall (2026):** In `arXiv:2608.18634`, inspecting a cell twice is redundant because there is no adversary, so coordination yields its greatest benefit under **IID** clients. In **FedPatrol**, a second inspection in a cell strictly increases detection probability against a strategic campaign (Lemma 1). Consequently, under strategic camouflage, coordination yields zero benefit under **IID** site profiles and **strictly positive gain whenever site profiles differ** (Theorem 2).

### 2.2 Portfolio Non-Overlap Verification

- **`FABRID-IDS`:** Post-training alert-budget reallocation *across* clients. **FedPatrol** never transfers budget between sites; every site strictly enforces its own local hard cap $B_k$.
- **`PACE` / `FedCueGuard` / `DATP` / `TrajCert` / `CTK-Android`:** Benign-only onboarding calibration, paired host-to-network proxy disagreement, threshold adaptation, partial identification, or family transfer. Zero algorithmic overlap with `FedPatrol`.

---

## 3. Genuine Scientific Contributions & Honest Novelty Boundaries

### 3.1 Contributions of the Consolidated Deployed Framework (`src/fedpatrol/`)

1. **Exact-Quota Unified Priority-Clustered Pursuit with Local-Manifold OOD (`PRIORITY_CLUSTERED` + `LOCAL_MANIFOLD`):** Under hard per-window Stage-2 quotas ($B_k = \lfloor b_k N_k^t \rfloor$, `maxViol = 0.0000`), unifies hot-cell selection (`hot_share = 0.35`) and clustered representative selection (`spread_share = 0.67`) under one MAD-standardized priority combining shared boundary uncertainty, local-manifold Mahalanobis novelty, and signed local-minus-global disagreement. On fresh development seeds `31–40`, `local_manifold` beats `global_ood` in **6/6** paired component scenarios (`−0.0034` missed malware), the signed second opinion cuts missed malware from `0.1489` to `0.0295` (**6/6** raw $p < 0.05$; **3/6** Holm-adjusted at `0.0352`), and `fedpatrol` achieves the lowest overall `missed_malware` (`0.0513`) with `0` significant losses on `missed_malware` across all 13 non-planned comparators (`logo` wins `3/16` and `celest` wins `2/16` non-significantly; on `matched_detection`, 3 near-saturated N-BaIoT micro-losses are Holm-significant at $\le 0.0008$: `ifal` `0.9999 vs 0.9997`, `score_ranking` `0.9999 vs 0.9997`, `cell_coverage` `0.9984 vs 0.9976`).
2. **Unbiased Complementary Horvitz–Thompson FPR Auditing & Eval-Only Ratio-of-Means Calibration (`COMPLEMENTARY_HT`):** Estimates benign false-positive rates from exact-propensity inspected positives without selection bias (Proposition A), explaining why deterministic selectors (`LoGo`, `KAFAL`, `CELEST`, `FedMADS`, `IFAL`, `score_ranking`) suffer positivity failure. The eval-only damped pooled ratio-of-means target adjustment ($\kappa = 1.0$, $[0.005, 0.15]$) avoids zero-clipping/Jensen biases and cuts Gotham mean FPR in paired `validation_components` ablations (`31–40`) from `0.1016` to `0.0862` (`−1.54 pp`) while preserving `matched_detection`. (Across cohorts, `wrong_verdicts=0.10` FPR fell from `0.0730` on `11–20` `planned_patrol` + fixed threshold to `0.0510` on `31–40` same-rate + HT calibration.)
3. **Fair Exact-Budget Benchmarking & Aligned Adaptive Threat Evaluation:** Integrates faithful exact-budget implementations of `CELEST`, `FedMADS`, and `IFAL` alongside `LoGo`, `KAFAL`, `planned_patrol`, `local_patrol`, `random_patrol`, `cell_coverage`, `novelty_sampling`, and `conformal_deferral`, and aligns `informed_boundary` evasion with each site's own split-conformal local threshold (`tau_local`) so evasion reflects real operating points.
4. **Coordinated Log-Escape Game Analysis (`planned_patrol` comparator, §6.1–§6.4):** Retained and mathematically tightened (Theorem 2 split into $\beta = \infty$ vs. finite $\beta$, Proposition 3 explicit error bound, Proposition 5 bounded pursuit redirection). Empirically, on fresh seeds `31–40`, `planned_patrol` (`0.0505`) and same-rate `fedpatrol` (`0.0513`) show no statistically significant difference (`0` sig wins / `0` sig losses across 16 scenarios), so coordination is **not** claimed as a benefit of deployed `fedpatrol`.

### 3.2 Honest Novelty Boundaries vs. Recent 2024–2026 Prior Art

- **`FALCON` (Wang et al., *IEEE TMC* 2026, `doi:10.1109/TMC.2026.3684501`):** Combines local diversity + global uncertainty with data pruning for malware concept drift. *Boundary:* Do not claim first local clustering + global uncertainty in federated malware detection. FedPatrol's distinction lies in exact per-window quotas with positive patrol floors, signed local-minus-global disagreement, local-manifold OOD, and exact-propensity complementary HT FPR calibration.
- **`UBR` (Zhang & Yang, *IEEE ICTAI* 2024, `doi:10.1109/ICTAI62512.2024.00127`):** Uses generic local-global disagreement for budget reduction. *Boundary:* Do not claim first local-global disagreement for federated budgeting.
- **`PW-OCP` / `DR-OCP` (Qiao et al., *NeurIPS* 2026, `arXiv:2609.30811`):** Propensity-weighted and doubly robust online conformal prediction under adaptive logging. *Boundary:* Do not claim first IPW online conformal inference. FedPatrol targets complementary benign FPR estimation from positive-only Stage-2 verdicts under exact-quota dependent rounding and uses an eval-only pooled ratio-of-means adjustment rather than online closed-loop conformal quantile updates.
- **`PFC-FedIDS` (Li & Cui, *PRICAI* 2026):** Device-wise conformal false-alarm calibration for federated IoT IDS. *Boundary:* Do not claim first conformal FPR calibration for federated IoT IDS.
- **`LoGo` (ICCV 2023), `KAFAL` (ICCV 2023), `IFAL` (IJCAI 2025), `FedMADS` (`arXiv:2612.09536`), `CELEST` (`arXiv:2205.11459`):** All evaluated directly as exact-budget comparators under identical `Stage1Net`, 4 epochs, splits, and seeds `31–40`.

---

## 4. Framework Architecture, Wire Protocol & Hard Invariants

### 4.1 End-to-End Architecture

```mermaid
flowchart TB
    subgraph Site_k ["Edge IoT Site k (Raw Traffic, Labels and Propensities Stay Local)"]
        W["Arrival Window X_k^t (size N_k^t)"] --> F["Stage1Net f_{theta_t}(x) (logit s_t, embed h_t in R^32)"]
        V["Disjoint Benign Pool V_{k,ben} (thr_ben)"] --> T["Split-Conformal tau_{det,k} and OOD Stats (mu_h, var_h)"]
        F --> T
        W --> CB["Shared FederatedCodebook (C = 2*M_C = 64 cells)"]
        F --> P["Step 1: PRIORITY_CLUSTERED Pursuit (m_pur, pi_i = 1.0)"]
        T --> P
        CB --> P
        P --> Q["Step 2: Remaining Pool (~pursued)"]
        Q --> PAT["Step 3: Same-Rate Patrol (planned_patrol: Alg. 3)"]
        PAT --> DR["Water-Fill + Pairwise Dependent Rounding (sum A_i = m_cov)"]
        DR --> ORC["Stage-2 Oracle (EXACT B_k = m_pur + m_cov)"]
        P --> ORC
        ORC --> BUF["VerdictBuffer (cap 5000, mild pos_cap = 2.0)"]
        BUF --> TR["Local AdamW (E = 4) + Eval-Only HT FPR Calibration"]
    end
    PAT -- "Clipped credit phi(r_kc) (I*C floats)" --> SRV["Federated Server"]
    SRV -- "Boltzmann price p*_c(r) (I*C floats)" --> PAT
    ORC -- "Clipped verdict counts (2*C uint16)" --> SRV
    SRV -- "Boolean hot_mask (C bits)" --> P
    TR -- "Model weights (FP32, median-norm clipped)" --> SRV
    SRV -- "FedAvg global theta_{t+1}" --> F
```

### 4.2 Exact Client–Server Wire Protocol & Communication Payload

Parameters: $C = 2M_C = 64$, coordination iterations $I = 20$, `Stage1Net` parameters $P(d) = 128d + 4{,}609$.

| Phase | Message | Direction | Dtype & Shape | Exact Bytes per Active Client |
|---|---|---|---|---:|
| Setup (once) | Local median, IQR, count | Site → Server | `float32[d]`, `float32[d]`, `uint32` | $8d + 4$ B |
| Setup (once) | Global federated median & IQR | Server → Site | `float32[d]`, `float32[d]` | $8d$ B |
| Setup (once) | Local k-means centroids & counts ($k_{\text{loc}} \le 24$) | Site → Server | `float32[k_loc, d]`, `uint32[k_loc]` | $\le 96d + 96$ B |
| Setup (once) | Global codebook centroids & band radius $R$ | Server → Site | `float32[M_C, d]`, `float32` | $128d + 4$ B |
| Round $t$ (coord.) | Clipped credit vector $c_k^{(i)}$ ($I=20$ steps) | Site → Server | `float32[C]` × $I$ | $4 \cdot I \cdot C = 5{,}120$ B |
| Round $t$ (coord.) | Equilibrium price $p^{*(i)}$ ($I=20$ steps) | Server → Site | `float32[C]` × $I$ | $4 \cdot I \cdot C = 5{,}120$ B |
| Round $t$ (verdicts) | Per-cell `(mal, ben)` counts | Site → Server | `uint16[2, C]` | $4 \cdot C = 256$ B |
| Round $t$ (verdicts) | Boolean `hot_mask` | Server → Site | `bool[C]` | $8$ B *(packed bits; 64 B unpacked)* |
| **Coord. subtotal** | **Exact accounting in `sim_v4.py`** | **Bidirectional** | $2 I C \cdot 4 + 4 C$ | **`10,496 B` (`10.25 KiB`, printed `10.2 KB`)** |
| Round $t$ (model) | `Stage1Net` upload + download | Bidirectional | `float32[P(d)]` × 2 | `59.0–151.0 KiB` *(see below)* |

Exact measured `Stage1Net` round-trip model payloads (`v4_confirm_results.json`):
- `gotham2025` ($d=23$, $P=7{,}553$): **`59.01 KiB`** / client / round
- `edge_iiot` ($d=30$, $P=8{,}449$): **`66.01 KiB`** / client / round
- `ton_net` ($d=40$, $P=9{,}729$): **`76.01 KiB`** / client / round
- `nbaiot` ($d=115$, $P=19{,}329$): **`151.01 KiB`** / client / round

### 4.3 Five Hard Architectural & Privacy Invariants

1. **Hard Integer Budget Invariant:** Every active site inspects **strictly $B_k = \lfloor b_k N_k^t \rfloor$ flows** on every window regardless of prevalence bursts, drift, or peer dropout (`maxViol = 0.0000` confirmed across all datasets and ST-2 bursts).
2. **Pursuit-Before-Patrol Invariant:** Pursued flows are selected first with exact inclusion probability $\pi_i = 1.0$ and strictly excluded from the empirical patrol profile $q_k$ and patrol sampling pool. All remaining flows receive $\pi_i \ge \rho \bar b_k > 0$, keeping the Horvitz–Thompson missed-malware audit estimator strictly unbiased.
3. **Attention-Only Sharing Invariant:** Peer verdict counts only update server decay counters and toggle boolean `hot_mask` flags for Pursuit. Remote flows, features, labels, or propensities **never** enter any site's `VerdictBuffer`.
4. **Zero Test Leakage Invariant:** Feature scalers, codebooks, Round-0 bootstrap $\theta_0$, conformal thresholds $\tau_{\text{det},k}$, and Mahalanobis OOD statistics $(\mu_h, \sigma_h^2)$ never touch `stream_ben`, `test_ben`, `val_novel_fams` (during confirmation), or `test_novel_fams` (during dev selection).
5. **Federated-Only Scaler Invariant *(Code-vs-Spec Reconciliation)*:** In the PoC, `poc/src/fedpatrol.py::FederatedCodebook.fit_federated` properly aggregates per-site medians and IQRs weighted by site count $w_k = |X_{k,\text{boot}}| / \sum_j |X_{j,\text{boot}}|$, whereas the PoC simulation helper `poc/src/sim_v4.py::build_bootstrap_and_scaler` computed the input `RobustScaler` on pooled `boot_ben` for speed. **In the full implementation, ALL scaling MUST use the federated sample-weighted average of per-site medians and IQRs** so zero raw bootstrap rows ever leave any site. (A dedicated parity unit test is required in §12.3.)

---

## 5. Formal Problem Formulation, Complete Notation & Threat Model

### 5.1 Complete Notation Table

| Symbol | Type / Domain | Definition |
|---|---|---|
| $K$, $k$ | $\mathbb{Z}_{>0}$, $\{1,\dots,K\}$ | Number of edge IoT sites and site index |
| $M_C$, $C$ | $\mathbb{Z}_{>0}$, $C = 2M_C$ | Codebook centroids and total core/outer behavior cells (`32`, `64`) |
| $d$, $T$ | $\mathbb{Z}_{>0}$ | Input feature dimension and number of federated rounds (`20`) |
| $X_k^t$, $N_k^t$ | $\mathbb{R}^{N_k^t \times d}$, $\mathbb{Z}_{>0}$ | Arrival telemetry window at site $k$, round $t$, and its flow count |
| $b_k$, $B_k$ | $(0,1)$, $\lfloor b_k N_k^t \rfloor$ | Site inspection rate budget (`0.05`) and exact integer quota |
| $\kappa$, $m_{\text{cov}}$, $m_{\text{pur}}$ | $[0,1]$, $\mathbb{Z}_{\ge 0}$ | Patrol budget share (`0.15`), $m_{\text{cov}}=\mathrm{round}(\kappa B_k)$, $m_{\text{pur}}=B_k - m_{\text{cov}}$ |
| $q_k$, $\bar b_k$ | $\Delta_C$, $m_{\text{cov}} / N_k^{\text{rem}}$ | Smoothed empirical profile of non-pursued flows and effective patrol rate |
| $r_{kc}$, $\rho$ | $[\rho\bar b_k, 1]$, $(0,1)$ | Patrol probability in cell $c$ at site $k$ and minimum floor ratio (`0.30`) |
| $\sigma$, $M$ | $(0, 0.5]$, $\mathbb{R}_{>0}$ | Design victim probability ($\min(0.5, 2/K)$) and campaign horizon (`10.0`) |
| $\beta$ | $\mathbb{R}_{>0}$ | KL-regularization risk aversion in $\widetilde{J}_\beta$ (`beta_risk = 4.0`) |
| $p^0$, $p^*(r)$ | $\Delta_C$ | Uniform attacker prior ($1/C$) and Boltzmann equilibrium attacker mix |
| $\phi(r)$, $\Phi_c(r)$ | $[0, -\log(1-\sigma))$, $\mathbb{R}_{\ge 0}$ | Per-site saturating coverage credit and federation aggregate credit on cell $c$ |
| $\tau_{\text{det},k}$, $\alpha_{\text{FPR}}$ | $\mathbb{R}$, $(0,1)$ | Site split-conformal alert logit threshold and target benign FPR (`0.05`) |
| $h_{\text{cap}}$, $\gamma_{\text{hot}}$, $h_{\min}$, $c_{\max}$ | $(0,1]$, $(0,1]$, $\mathbb{R}_{>0}$ | Hot-cell pursuit cap (`0.35`; PoC used `0.50`), decay (`0.95`), alert min (`2.0`; PoC used `1.0`), per-site vote clip (`1.0`; PoC used `5.0`) |
| $\kappa_z$, $\nu_0$, $\rho_\beta$, $\lambda_{\text{imp}}$ | $\mathbb{R}_{>0}$, $(0,1]$ | Optional `PD-PDR` proximal weight (`0.25`), shrinkage (`5.0`), EMA (`0.40`), ridge (`1.0`) |

**Feasible patrol policy set:**
$$\mathcal{R} = \left\{ r \in \mathbb{R}^{K \times C} \;:\; \rho \bar b_k \le r_{kc} \le 1 \;\;\forall k,c, \qquad \sum_{c=1}^C q_{kc} r_{kc} \le \bar b_k \;\;\forall k \right\}.$$

### 5.2 Threat Model & Out-of-Scope Assumptions

| Threat | Adversary Capability | Primary Defense & Guarantee |
|---|---|---|
| **T1 — Opportunistic Novel Malware (`E1`)** | Unseen real malware families injected unmodified at random victim sites | $p^0$-weighted patrol + Boundary+OOD pursuit + federated verdict propagation |
| **T2 — Policy-Aware Camouflage (`E2`)** | Knows shared codebook and *each method's* aggregate cell credit $\Phi_c$; selects real malicious records sitting in least-covered cells | KL-regularized log-escape game (Thms. 1–2) |
| **T3 — Score-Aware Boundary Evader (`E3`)** | Queries Stage-1 logit threshold $\tau_{\text{det},k}$ and shifts malware just below threshold | Positive patrol floor $\rho\bar b_k$ + Boundary+OOD pursuit |
| **T4 — Dishonest / Byzantine Clients (`ST-3`)** | Corrupt sites claim `10×` fake coverage credit and inject fake hot-cell counts | Server credit clipping (Prop. 4), per-site vote clipping & attention-only isolation (Prop. 5), median-norm update clipping |
| **T5 — Prevalence Burst / Flood (`ST-2`)** | Sudden `2% -> 35% -> 5%` attack wave breaking exchangeability | Exact-quota water-filling + pairwise dependent rounding (`maxViol = 0.0000`) |

**Explicitly Out of Scope:** Compromised local Stage-2 oracle (beyond `ST-4` 5–10% label-flip noise evaluation), malicious central aggregation server altering model weights, formal $(\epsilon, \delta)$-differential privacy guarantees on coverage credits (see §12.5), and malware strictly identical to benign traffic across all observable features.

---

## 6. Complete Mathematical Definitions & Proofs

### 6.1 Saturating Coverage Credit & Negative-Association Escape Bound (Lemma 1)

Suppose a campaign using behavior cell $c$ strikes each site independently with probability $\sigma \in (0,1)$, generating $M$ flows per victim within the detection horizon. Define the saturating per-site coverage credit:
$$\phi(r) = -\log\!\big(1 - \sigma + \sigma e^{-Mr}\big), \qquad \Phi_c(r) = \sum_{k=1}^K \phi(r_{kc}), \qquad \phi_{\max}(\sigma) = -\log(1 - \sigma).$$

**Lemma 1.** *If inspections within each site are independent or negatively associated (as guaranteed by pairwise dependent rounding / pivotal sampling) and independent across sites, then*
$$\Pr(\text{escape} \mid c) \le \prod_{k=1}^K \big(1 - \sigma + \sigma e^{-Mr_{kc}}\big) = e^{-\Phi_c(r)}.$$
*Moreover, $\phi$ is $C^\infty$-smooth, strictly increasing, strictly concave, satisfies $\phi(0) = 0$, and saturates strictly below $\phi_{\max}(\sigma)$.*

*Proof.* At any victim site, negative association implies $\Pr\!\left(\bigcap_{j=1}^M \{A_j = 0\}\right) \le \prod_{j=1}^M \Pr(A_j = 0) = (1 - r)^M \le e^{-Mr}$. Conditioning on victim indicator $V_k \sim \mathrm{Bern}(\sigma)$ gives $\Pr(\text{no hit at site } k) \le 1 - \sigma + \sigma e^{-Mr_{kc}} = e^{-\phi(r_{kc})}$. Multiplying across independent sites yields $e^{-\Phi_c(r)}$. Differentiating:
$$\phi'(r) = \frac{M \sigma e^{-Mr}}{1 - \sigma + \sigma e^{-Mr}} > 0, \qquad \phi''(r) = -\frac{M^2 \sigma (1-\sigma) e^{-Mr}}{(1 - \sigma + \sigma e^{-Mr})^2} < 0.$$
Thus $\phi$ is strictly increasing and strictly concave on $[0,1]$, with $\phi(0)=0$ and $\lim_{r\to\infty}\phi(r) = -\log(1-\sigma)$. $\square$

*Why saturation is critical:* Unlike linear credit ($\phi(r) = r$), saturation ensures no single site can monopolize coverage of cell $c$, forcing multi-site redundancy against narrow campaigns (confirmed in Ablation `A3`: `ton_net` E2 TPR drops from `0.362` to `0.176` without saturation).

### 6.2 KL-Regularized Log-Escape Game & Exact Equilibrium (Theorem 1)

For uniform prior $p^0 \in \Delta_C$ ($p_c^0 = 1/C$) and risk-aversion parameter $\beta > 0$, define the smooth **KL-regularized log-escape minimax objective**:
$$\widetilde{J}_\beta(r) = \min_{p \in \Delta_C} \left\{ \sum_{c=1}^C p_c \Phi_c(r) + \frac{1}{\beta} D_{\mathrm{KL}}(p \,\|\, p^0) \right\} = -\frac{1}{\beta}\log\!\left(\sum_{c=1}^C p_c^0 e^{-\beta \Phi_c(r)}\right).$$

**Theorem 1 (Saddle-Point Equilibrium & Closed-Form Boltzmann Attacker Mix).** *For every $\beta > 0$, $\widetilde{J}_\beta(r)$ is $C^\infty$-smooth and concave on the compact convex set $\mathcal{R}$. Strong minimax duality holds:*
$$\max_{r \in \mathcal{R}} \min_{p \in \Delta_C} \left\{\sum_c p_c \Phi_c(r) + \frac{1}{\beta} D_{\mathrm{KL}}(p \,\|\, p^0)\right\} = \min_{p \in \Delta_C} \max_{r \in \mathcal{R}} \left\{\sum_c p_c \Phi_c(r) + \frac{1}{\beta} D_{\mathrm{KL}}(p \,\|\, p^0)\right\}.$$
*For any $r \in \mathcal{R}$, the unique inner minimizer (equilibrium attacker mix) and exact cell price $\pi_c = \partial \widetilde{J}_\beta / \partial \Phi_c$ are:*
$$p_c^*(r) = \frac{p_c^0 e^{-\beta \Phi_c(r)}}{\sum_{j=1}^C p_j^0 e^{-\beta \Phi_j(r)}}, \qquad \frac{\partial \widetilde{J}_\beta(r)}{\partial \Phi_c} = p_c^*(r).$$
*As $\beta \to 0^+$, $\widetilde{J}_\beta(r) \to \sum_c p_c^0 \Phi_c(r)$ (opportunistic mean); as $\beta \to \infty$, $\widetilde{J}_\beta(r) \to \min_c \Phi_c(r)$ (worst-case minimax).*

*Proof.* The inner objective is strictly convex in $p \in \Delta_C$. Forming the Lagrangian $\sum_c p_c \Phi_c + \frac{1}{\beta}\sum_c p_c \log(p_c/p_c^0) + \nu(\sum_c p_c - 1)$ and setting $\partial/\partial p_c = 0$ yields $p_c^*(r) = p_c^0 e^{-\beta \Phi_c(r)} / Z(r)$, where $Z(r) = \sum_j p_j^0 e^{-\beta \Phi_j(r)}$. Substituting back cancels the $\Phi_c$ term and leaves $-\frac{1}{\beta}\log Z(r)$. Since $u \mapsto -\frac{1}{\beta}\log\sum_c p_c^0 e^{-\beta u_c}$ is concave and componentwise non-decreasing and each $\Phi_c(r)$ is concave in $r$, the composition $\widetilde{J}_\beta(r)$ is concave in $r$. Sion's minimax theorem establishes equality of max-min and min-max over compact convex sets, and Danskin's theorem gives $\nabla_\Phi \widetilde{J}_\beta = p^*(r)$. Standard log-sum-exp bounds give $\min_c \Phi_c \le \widetilde{J}_\beta \le \min_c \Phi_c + \frac{\log C}{\beta}$ and first-order expansion around $\beta = 0$ yields $\sum_c p_c^0 \Phi_c$. $\square$

**Closed-Form Per-Site Best Response (Exact KKT Inversion):** For fixed cell prices $\pi_c = p_c^*(r)$, site $k$ solves $\max_r \sum_c \pi_c \phi(r_{kc})$ s.t. $\rho\bar b_k \le r_{kc} \le 1$, $\sum_c q_{kc} r_{kc} \le \bar b_k$. The interior KKT condition $\pi_c \phi'(r_{kc}) = \lambda_k q_{kc}$ with $x_{kc} = \lambda_k q_{kc} / \pi_c$ gives:
$$\frac{M \sigma e^{-M r_{kc}}}{1 - \sigma + \sigma e^{-M r_{kc}}} = x_{kc} \iff e^{-M r_{kc}} = \frac{x_{kc}(1 - \sigma)}{\sigma(M - x_{kc})} \triangleq u_{kc}.$$
Thus:
$$r_{kc}(m_k) = \operatorname{clip}\!\left(-\frac{1}{M}\ln u_{kc},\ \rho \bar b_k,\ 1\right), \quad x_{kc} = \exp\!\left(\operatorname{clip}\!\left(\ln\frac{\max(q_{kc}, 10^{-12})}{\max(\pi_c, 10^{-18})} + m_k,\ -700,\ 700\right)\right),$$
setting $u_{kc} = +\infty$ (hence $r_{kc} = \rho\bar b_k$) whenever $x_{kc} \ge M$. Because $r_{kc}(m_k)$ is monotonically non-increasing in $m_k = \ln \lambda_k$, 50-step bisection on $m_k \in [-80, 80]$ solves the budget constraint to machine precision, returning the feasible upper bound `hi`. Verified to `< 1e-4` against SLSQP (`test_best_response_matches_scipy`).

*Why Log-Escape Beats Bounded-Escape Entropic ($J_\tau$) and Mixture ($J_\theta$):*
- Bounded-escape entropic $J_\tau(r) = 1 - \frac{1}{\tau}\log\sum_c p_c^0 e^{\tau e^{-\Phi_c(r)}}$ suffers gradient flatness at moderate $\tau$ because $e^{-\Phi_c} \in (0,1]$ compresses dynamic range (`G1` `D_uncoord = 1.0010` at $\tau=6$).
- Audit 2's mixture $J_\theta(r) = (1-\theta)\sum_c p_c^0(1 - e^{-\Phi_c}) + \theta \min_c(1 - e^{-\Phi_c})$ is non-smooth and requires noisy multiplicative-weight subgradient updates.
- Acting directly on log-escape $\Phi_c$ yields sharp exponential focus on under-covered cells at moderate $\beta \in [4, 10]$ with exact zero-tuning Boltzmann prices.

### 6.3 The Heterogeneity Dividend (Theorem 2 & Proposition 3)

**Theorem 2 (Iff Characterization of Coordination Gain — `planned_patrol` only).**
- **Minimax limit ($\beta \to \infty$):** With $0 < \sigma < 1$, $0 \le \rho < 1$, and $0 < \bar b_k < 1$, the uncoordinated uniform policy $r_{kc} = \bar b_k$ maximizes $\widetilde{J}_\infty(r)$ **if and only if** $q_1 = q_2 = \dots = q_K$.
- **Finite $\beta > 0$:** Because the Boltzmann price satisfies $p_c^*(\bar b) \propto e^{-\beta \Phi_c(\bar b)}$ and $\Phi_c(\bar b) = \sum_k \phi(\bar b_k)$ is identical across all cells $c$, the equilibrium price at $r_{kc} = \bar b_k$ is uniform ($p_c^* = p_c^0 = 1/C$). Hence $r_{kc} = \bar b_k$ is optimal for finite $\beta$ **if and only if** $q_k = p^0$ (uniform profile) for every site $k$ — a strictly stronger condition than identical profiles. (For example, at $\beta = 4$ with identical non-uniform $q_k$, tilting $r_{kc}$ toward rare cells strictly increases $\widetilde{J}_\beta$.)

*Proof (minimax limit).* ($\Leftarrow$) If $q_k = q$ for all $k$, Jensen's inequality and monotonicity of $\phi$ yield
$$\min_c \Phi_c(r) \le \sum_c q_c \Phi_c(r) = \sum_k \sum_c q_c \phi(r_{kc}) \le \sum_k \phi\!\Big(\sum_c q_c r_{kc}\Big) \le \sum_k \phi(\bar b_k),$$
attained by $r_{kc} = \bar b_k$. ($\Rightarrow$) Conversely, if $r_{kc} = \bar b_k$ solves $\max_{r\in\mathcal{R}, t} t$ s.t. $\Phi_c(r) \ge t$ (strictly feasible by Slater's condition, box constraints inactive since $\rho\bar b_k < \bar b_k < 1$), KKT yields multipliers $p \in \Delta_C$ and $\lambda_k \ge 0$ with $p_c \phi'(\bar b_k) = \lambda_k q_{kc}$ for all $k, c$. Summing over $c$ forces $\lambda_k = \phi'(\bar b_k) > 0$, hence $q_{kc} = p_c$ for all $k$. $\square$

**Proposition 3 (Neyman–Pearson Power Value, Linear Regime — `planned_patrol` only).** *When $M r_{\max} \ll 1$ (where $r_{\max} = \max_{k,c} r_{kc}$; stronger than $M \bar b_k \ll 1$ since optimal rates can saturate at $1$), $\phi(r) = \sigma M r - \epsilon(r)$ with $0 \le \epsilon(r) \le \frac{1}{2} M^2 \sigma (1 - \sigma) r^2$, so the federation-wide approximation error is bounded by $\frac{K}{2} M^2 \sigma (1 - \sigma) r_{\max}^2$. For $\rho = 0$, the linearized minimax value satisfies:*
$$\max_{r \in \mathcal{R}} \min_c \sum_{k=1}^K r_{kc} = \min_{p \in \Delta_C} \sum_{k=1}^K \beta_{\bar b_k}(p \,\|\, q_k),$$
*where $\beta_\alpha(p\|q) = \max\{\sum_c p_c r_c : \sum_c q_c r_c \le \alpha,\ 0 \le r_c \le 1\}$ is the most powerful level-$\alpha$ Neyman–Pearson test of $q$ against $p$ (equaling $\alpha e^{D_\infty(p\|q)}$ whenever the cap $r_c \le 1$ is inactive).* Verified to `< 1e-6` against exact HiGHS primal/dual LPs (`test_proposition3_linear_value_equals_np_power`).

### 6.4 Byzantine Robustness Bounds (Propositions 4 & 5)

**Proposition 4 (Bounded Credit Forgery — `planned_patrol` only).** *With server-side clipping of each uploaded credit $c_{kc}$ to $[0, \phi_{\max}(\sigma)]$ where $\phi_{\max}(\sigma) = -\log(1-\sigma)$, any coalition of $f$ dishonest sites claiming arbitrarily large coverage can overstate cell $c$'s aggregate credit by at most $f \cdot \phi_{\max}(\sigma)$, while honest sites guarantee true aggregate credit $\Phi_c^{\text{hon}} \ge \sum_{k\text{ honest}}\phi(\rho\bar b_k)$ on every cell.*

**Proposition 5 (Attention-Only Verdict Isolation & Single-Byzantine Delay).** *With per-site count clipping $c_{\max} = 1.0$, hot-cell threshold $h_{\min} = 2.0$, and decay $\gamma_{\text{hot}} = 0.95$ (deployed `site_cap_1_min_2`; earlier PoC used $c_{\max}=5.0, h_{\min}=1.0$), a single dishonest site's vote power is reduced 5× and requires at least **3 consecutive rounds** on the same cell to exceed $h_{\min}$ ($1 + 0.95 = 1.95 < 2.0$; $1 + 0.95 + 0.95^2 = 2.8525 \ge 2.0$). False verdict reports can only toggle boolean `hot_mask` flags, redirecting at most $n_{\text{hot}} = \mathrm{round}(h_{\mathrm{cap}} m_{\mathrm{pur}})$ pursuit inspections per window at honest sites. Zero remote labels or features are injected into any honest site's `VerdictBuffer`. Under `planned_patrol`, shifting $n_{\text{hot}}$ flows out of the patrol pool perturbs the smoothed empirical profile $q_k$ by at most $\|q_k - q_k'\|_1 \le 2 n_{\text{hot}} / (|\text{rem}_k| + 0.5 C)$; under deployed same-rate `fedpatrol`, the patrol rate $\bar b_k$ is strictly invariant to false hot-cell reports.*

### 6.5 Randomized Pairwise Dependent Rounding (Exact Hard Quota)

Given water-filled patrol probabilities $\pi \in [r_{\min}, 1]^{N_{\text{rem}}}$ with $\sum_{i=1}^{N_{\text{rem}}} \pi_i = m_{\text{cov}} \in \mathbb{Z}_{\ge 0}$, maintain a randomized stack of fractional indices $\mathcal{F} = \{i : \epsilon < \pi_i < 1 - \epsilon\}$ ($\epsilon = 10^{-12}$). While $|\mathcal{F}| \ge 2$, pop $(i, j)$ with values $(u, v)$, set $A = \min(1-u, v)$ and $D = \min(u, 1-v)$, and update:
$$(\pi_i, \pi_j) \leftarrow \begin{cases} (u + A, v - A) & \text{with probability } \dfrac{D}{A + D}, \\ (u - D, v + D) & \text{with probability } \dfrac{A}{A + D}. \end{cases}$$
Every step strictly preserves $\pi_i + \pi_j$, preserves exact marginals ($\mathbb{E}[\pi_i^{\text{new}}] = u + \frac{AD - DA}{A+D} = u$), fixes at least one of $(i,j)$ to $\{0,1\}$, terminates in at most $N_{\text{rem}} - 1$ steps ($O(N_{\text{rem}})$), guarantees $\sum_i A_i = m_{\text{cov}}$ deterministically, and induces **negative association** (Deville & Tillé 1998), satisfying Lemma 1.

### 6.6 Horvitz–Thompson Unbiased Missed-Malware Audit Estimator

For monitoring true un-alerted malware rate strictly from Stage-2 inspected flows (reporting/auditing only; never used in training):
$$\widehat{M}_k^t = \frac{1}{N_k^t} \sum_{i : A_i = 1} \frac{\mathbf{1}[s_i < \tau_{\text{det},k}]\, y_i}{\max(\pi_i, 10^{-6})}.$$
Because every pursued flow has $\pi_i = 1.0$ and every patrolled flow has $\pi_i \ge \rho\bar b_k > 0$, $\mathbb{E}[\widehat{M}_k^t \mid X_k^t, Y_k^t, \mathcal{F}_{t-1}] = \frac{1}{N_k^t}\sum_{i=1}^{N_k^t} \mathbf{1}[s_i < \tau_{\text{det},k}] y_i$ **exactly** (unbiased). Verified via 2,000-trial Monte Carlo (`test_ht_missed_malware_audit_unbiased`).

### 6.7 Optional `PD-PDR` Plugin Learner (Partition-Decoupled Proximal DR)

Retained strictly as an **optional plug-in** (tested in Ablation `A6`), replacing unbounded `OCV-FedDR` on extreme non-stationary shifts:
$$\psi_i(z) = \mathrm{softplus}(z) - \tilde y_i(\beta_k)\, z + \frac{\kappa_z}{2}\big(z - z_i^{(t)}\big)^2, \qquad \tilde y_i(\beta_k) = \beta_k \hat\mu_k^{(t)}(x_i) + \frac{A_i}{\max(\pi_i, 10^{-4})}\big(y_i - \beta_k \hat\mu_k^{(t)}(x_i)\big),$$
where $z_i^{(t)} = f_{\theta_t}(x_i)$ is the detached round-start anchor logit, $\kappa_z = 0.25$, and optional FedProx penalty $\frac{\mu_{\text{prox}}}{2}\|\theta - \theta_t\|_2^2$ ($\mu_{\text{prox}} = 0.01$).

- **Guaranteed Lower Bound & Strong Convexity:** Because $\mathrm{softplus}(z) > 0$, completing the square yields $\psi_i''(z) = \sigma(z)(1-\sigma(z)) + \kappa_z \ge \kappa_z > 0$ and
  $$\inf_{z \in \mathbb{R}} \psi_i(z) \ge -\tilde y_i z_i^{(t)} - \frac{\tilde y_i^2}{2\kappa_z} > -\infty.$$
- **Exact First-Step Unbiasedness at $\theta_t$:** At $z = z_i^{(t)}$, $\psi_i'(z_i^{(t)}) = \sigma(z_i^{(t)}) - \tilde y_i(\beta_k)$, whose conditional expectation given $(X_i, Y_i, \mathcal{F}_{t-1})$ is $\sigma(z_i^{(t)}) - y_i = \nabla_z \mathrm{BCE}(z_i^{(t)}, y_i)$ exactly (verified in `test_pdpdr_bounded_below_and_unbiased_at_theta_t`).
- **3-Regime $\mathcal{F}_{t-1}$-Measurable Local Residual Imputer (`fit_local_residual_imputer`, $\lambda_{\text{imp}} = 1.0$):** Uses buffered verdicts $(s_{\text{mem}}, h_{\text{mem}}, y_{\text{mem}}, \pi_{\text{mem}})$ of size $n$ with normalized weights $w_i \propto \operatorname{clip}(1/\max(\pi_i, 10^{-3}), 1.0, 50.0)$:
  1. $n < 50$ or $\min(n_{\text{pos}}, n_{\text{neg}}) < 5$: global identity $\hat\mu(x) = \sigma(s(x))$.
  2. $50 \le n < 200$: IPW-weighted 2-parameter Platt calibration $\sigma(a s + b)$ via up to 10 damped Newton steps (`H + 1e-6 * I`, prior $\frac{\lambda_{\text{imp}}}{2}((a-1)^2 + b^2)$, stop if $\|\Delta\| < 10^{-4}$).
  3. $n \ge 200$: L2-regularized residual ridge on penultimate embeddings $\hat\mu(x) = \sigma(s(x) + \theta^\top [h_t(x); 1])$ via up to 8 Newton steps (`H + 1e-6 * I`, prior $\frac{\lambda_{\text{imp}}}{2}\|\theta\|_2^2$, stop if $\|\Delta\| < 10^{-4}$).
- **Empirical-Bayes HT Gradient-Variance $\beta_k$ Update** (when $|\mathcal{I}| \ge 5$ inspected rows; $\nu_0 = 5.0$, $\rho_\beta = 0.40$):
  $$g_{\text{ref},i} = \|h_t(x_i)\|_2^2 + 1, \quad w_{\text{var},i} = \frac{1 - \pi_i}{\pi_i^2} g_{\text{ref},i}, \quad \bar d = \frac{1}{|\mathcal{I}|}\sum_{i\in\mathcal{I}} w_{\text{var},i} \hat\mu_i^2,$$
  $$\hat\beta_{\text{shrunk}} = \operatorname{clip}\!\left(\frac{\sum_{i\in\mathcal{I}} w_{\text{var},i} y_i \hat\mu_i + \nu_0 \bar d}{\sum_{i\in\mathcal{I}} w_{\text{var},i} \hat\mu_i^2 + \nu_0 \bar d + 10^{-8}},\ 0,\ 1\right), \qquad \beta_k^{\text{new}} = (1 - \rho_\beta)\beta_k + \rho_\beta \hat\beta_{\text{shrunk}}.$$

### 6.8 Theory for the Deployed FedPatrol Framework (`src/fedpatrol/`)

Unlike §6.1–§6.4 (which analyze the `planned_patrol` comparator), the three results below apply directly to deployed same-rate `fedpatrol`:

**Proposition A (Complementary Horvitz–Thompson FPR Estimator & Positivity).** Let $S_i = \mathbf{1}[s_i \ge \tau_{k,t}]$ be the alert indicator, $Y_i \in \{0,1\}$ the true label, $A_i \in \{0,1\}$ the Stage-2 inspection indicator with known conditional inclusion probability $\pi_i = \Pr(A_i = 1 \mid \mathcal{F}_{t-1}, X_k^t) \ge \pi_{\min} > 0$, and window size $N = N_k^t$. Define the complementary numerator and denominator estimates:
$$\widehat{U}_k^t = \frac{1}{N}\left(\sum_{i=1}^N S_i - \sum_{i: A_i = 1} \frac{Y_i S_i}{\pi_i}\right), \qquad \widehat{D}_k^t = 1 - \frac{1}{N}\sum_{i: A_i = 1} \frac{Y_i}{\pi_i}.$$
1. *Exact conditional unbiasedness:* Because $\mathbb{E}[A_i / \pi_i \mid \mathcal{F}_{t-1}, X_k^t, Y_k^t] = 1$, we have $\mathbb{E}[\widehat{U}_k^t] = \frac{1}{N}\sum_i (1 - Y_i) S_i$ and $\mathbb{E}[\widehat{D}_k^t] = \frac{1}{N}\sum_i (1 - Y_i)$ exactly.
2. *Prevalence-scaled variance dominance:* Only positive flows ($Y_i = 1$) contribute sampling variance to $(\widehat{U}_k^t, \widehat{D}_k^t)$, scaling variance by attack prevalence $p_{\text{mal}}$ instead of benign prevalence $1 - p_{\text{mal}} \approx 0.95$ as in a direct HT benign-FP estimator.
3. *Ratio bias and denominator floor:* The ratio estimator $\widehat{\text{FPR}}_k^t = \widehat{U}_k^t / \max(\widehat{D}_k^t, d_{\min})$ exhibits $O(p_{\text{mal}} / (\pi_{\min} N))$ finite-sample Jensen bias (mitigated by pooling $\sum_{t=1}^T \widehat{U}_k^t / \max(\sum_{t=1}^T \widehat{D}_k^t, T d_{\min})$ rather than averaging per-round ratios).
4. *Positivity failure of deterministic selectors:* For deterministic acquisition rules (`LoGo`, `KAFAL`, `CELEST`, `FedMADS`, `IFAL`, `score_ranking`), uninspected flows satisfy $\pi_i = 0$, breaking Horvitz–Thompson unbiasedness. Under label-flip noise rate $\eta$ (`wrong_verdicts`), observed positives carry upward bias whenever $\text{TPR} > \text{FPR}$.

**Eval-Only Pooled Ratio-of-Means Calibration Corollary (and Scope of Theorem B).** In deployed `fedpatrol` (`src/fedpatrol/learning/thresholds.py::DeploymentCalibration`), the cumulative unclipped pooled complementary HT estimate $\overline{\text{FPR}}_k = \operatorname{clip}\!\left(\frac{\frac{1}{T}\sum_t \widehat{U}_k^t}{\max(\frac{1}{T}\sum_t \widehat{D}_k^t, 0.1)},\, 0,\, 1\right)$ sets an eval-only target $\alpha_k^{\text{eval}} = \operatorname{clip}(\alpha^* - \kappa (\overline{\text{FPR}}_k - \alpha^*),\, 0.005,\, 0.15)$ with $\kappa = 1.0$. Because $\alpha_k^{\text{eval}}$ is applied **strictly at evaluation** (`federation/assessment.py`), it preserves training/selection stationarity and prevents variance collapse under bursts (`nba_b_std = 0.008` in PoC-06 vs. `0.016` for online ACI). *Caveat:* The finite-horizon deterministic Adaptive Conformal Inference guarantee (Theorem B, bounded empirical average error with step $\gamma$ and interval $[-\gamma(1-\alpha^*), 1+\gamma\alpha^*]$) strictly requires **closed-loop** online threshold updates and does **not** apply to the eval-only ratio-of-means adjustment; in PoC-02/PoC-06, closed-loop ACI was explicitly rejected after hurting `bursts` and `wrong_verdicts=0.10` recall.

**Proposition C (Exact-Quota Positive-Floor & Hypergeometric Evasion Coverage).** Under deployed same-rate `fedpatrol`, every non-pursued flow $i \in \text{rem}_k$ receives identical patrol inclusion probability $\pi_i = \bar b_k = m_{\text{cov}} / |\text{rem}_k| \ge \rho \bar b_k > 0$, and pairwise dependent rounding draws **exactly** $m_{\text{cov}}$ flows uniformly without replacement. Therefore, any campaign injecting $M$ evading flows that escape both the alert threshold ($s_i < \tau_{k,t}$) and deterministic pursuit has exact detection (inspection) probability:
$$\Pr(\text{at least one inspected}) = 1 - \frac{\binom{|\text{rem}_k| - M}{m_{\text{cov}}}}{\binom{|\text{rem}_k|}{m_{\text{cov}}}} \ge 1 - \left(1 - \bar b_k\right)^M,$$
with zero budget violation (`maxViol = 0.0000`) on every window regardless of burst size or model evasion.

---

## 7. Complete Zero-Ambiguity Algorithms & Numerical Specifications

```text
ALGORITHM 1: FEDERATED-SCALER & FEDERATED-CODEBOOK (One-Shot Setup on boot_ben Only)
Inputs: site bootstrap benign pools {X_{k,boot}}_{k=1}^K, n_centroids M_C=32, local_k=24, band_q=0.95, mode in {'input','embedding'}
1. Federated RobustScaler (NO raw rows leave any site):
   a. Site k computes n_k = |X_{k,boot}|, med_k = median(X_{k,boot}), iqr_k = q75(X_{k,boot}) - q25(X_{k,boot}).
   b. Server sets w_k = n_k / sum_j n_j, med = sum_k w_k * med_k, iqr = sum_k w_k * iqr_k.
   c. Replace entries with iqr_j < 1e-6 by 1.0. Transform: scale(X) = clip((X - med) / iqr, -10.0, 10.0).
2. If mode == 'embedding', replace X_{k,boot} by penultimate embeddings h_0(scale(X_{k,boot})) from Round-0 Stage1Net.
3. Each site k (if len >= 4) runs MiniBatchKMeans(n_clusters=min(local_k, max(2, len//5)), n_init=3, batch_size=min(256, len))
   and uploads (cluster_centers_, non_empty_counts).
4. Server runs KMeans(n_clusters=min(M_C, total_centers), n_init=5) with sample_weight=counts -> centroids mu_0..mu_{M_C-1}.
5. Compute nearest-centroid Euclidean distance d(x) across bootstrap pools; R = quantile(dists, band_q=0.95).
6. Cell assignment for any flow x: c(x) = argmin_j ||z(x) - mu_j||_2 + M_C * I[min_j ||z(x) - mu_j||_2 > R]  in {0..C-1}, C = 2*M_C.
```

```text
ALGORITHM 2: DUAL-SIGNAL-PURSUIT (Exact Inclusion Probability pi_i = 1.0)
Inputs: logits s[0..N-1], threshold tau_k, cells c[0..N-1], hot_mask[0..C-1], ood_dist[0..N-1],
        integer quota m_pur, h_cap=0.35, mode='priority_clustered',
        logits s_own[0..N-1] and embeddings h_own[0..N-1] of the site's own model, spread_share=0.67
1. If m_pur <= 0 or N == 0: return all-False mask. If m_pur >= N: return all-True mask.
2. n_hot_max = round(h_cap * m_pur); mask = zeros(N, bool).
3. If n_hot_max > 0 and any(hot_mask):
   hot_cand = {i : s[i] < tau_k AND hot_mask[c[i]] == True}.
   Select up to n_hot_max indices from hot_cand with highest logits s[i].
4. rem = m_pur - sum(mask). If rem > 0:
   avail = {i : mask[i] == False}.
   b_score = -|s[avail] - tau_k|.
   If mode == 'boundary_ood':
     mad_z(v) = clip((v - median(v)) / (1.4826 * median(|v - median(v)|) + 1e-4), -5.0, 5.0).
     prio = 0.60 * mad_z(b_score) + 0.40 * mad_z(ood_dist[avail]) + 0.60 * mad_z(s_own[avail] - s[avail]).
   Elif mode == 'top_score': prio = s[avail].
   Else ('boundary'):        prio = b_score.
   n_spread = round(spread_share * rem).
   Select top `rem - n_spread` indices in `avail` by descending `prio`.
5. If n_spread > 0, over the flows still not selected:
   Cluster h_own * sigmoid(-|s_own|) into n_spread groups with k-means.
   Take the flow with the smallest |s| from each group in turn until n_spread flows are chosen.
6. Return mask (exact count == min(m_pur, N)).
```

*Latent Mahalanobis OOD distance (strictly on disjoint `thr_ben` embeddings $H_{\text{val}}$):*
$$\mu_h = \mathrm{mean}(H_{\text{val}}), \quad v_h = \mathrm{var}(H_{\text{val}}), \quad \epsilon_h = \max(0.05 \cdot \mathrm{median}(v_h), 10^{-3}), \quad d_{\text{OOD}}(x) = \sqrt{\frac{1}{32}\sum_{j=1}^{32}\frac{(h_j(x) - \mu_{h,j})^2}{v_{h,j} + \epsilon_h}}.$$

```text
ALGORITHM 3: COORDINATE-LOG-ESCAPE (Primary Solver; ~10.25 KiB/client/round for C=64, I=20)
Inputs: Laplace-smoothed profiles q_kc = (cnt_kc + 0.5)/(sum_j cnt_kj + 0.5*C) strictly on non-pursued flows,
        patrol budgets bbar_k = m_cov_k / |rem_k|, beta_risk=4.0, sigma=min(0.5, 2.0/K), M=10.0, rho=0.30, steps I=20
1. rmin_k = clip(rho * bbar_k, 0, 1); cap = -log(max(1 - sigma, 1e-12)); p0 = (1/C) * 1_C.
2. Initialize r_k = clip(bbar_k * 1_C, rmin_k, 1.0); best_J = -1e18.
3. For i = 0 .. I-1:
   a. Site k computes c_k = phi_saturating(r_k; sigma, M) and sends c_k to server.
   b. Server clips c_k to [0, cap] and sums Phi = sum_k c_k.
   c. Server computes z = -beta_risk * Phi, z_max = max(z), exp_z = p0 * exp(z - z_max), s = sum(exp_z),
      J = -(z_max + log(max(s, 1e-300))) / beta_risk,  p* = exp_z / max(s, 1e-300).
      (If beta_risk <= 1e-9: J = sum(p0 * Phi), p* = p0. If beta_risk >= 1e3: J = min(Phi), p* uniform on argmin ties.)
   d. If J > best_J: best_J = J; best_r = copy(r); best_p = copy(p*).
   e. Server broadcasts price p* (C float32).
   f. Each site solves closed-form best_response_saturating(p*, q_k, bbar_k, sigma, M, rmin_k):
        50-step bisection on m_k in [-80, 80] returning feasible upper bound `hi`.
   g. g = 1.0 if i == 0 else 2.0 / (i + 2.0); r_k = (1 - g) * r_k + g * s_k.
4. Evaluate final iterate r once more; return best (r*, p*, J*).
```

*(Ablation variants share identical interface: `entropic` replaces step 3c with $J_\tau$ and price $p^* \odot e^{-\Phi}$; `mixture` uses $J_\theta$ with MWU $\tilde p$ step $2/\sqrt{1+i}$ and price $((1-\theta)p^0 + \theta\tilde p)\odot e^{-\Phi}$; `linear` solves the exact HiGHS LP $\max t$ s.t. $\sum_k r_{kc} \ge t$, $\sum_c q_{kc} r_{kc} \le \bar b_k$; `uncoord` invokes Algorithm 3 separately per site with $K=1$.)*

```text
ALGORITHM 4: RESCALE-TO-EXACT-QUOTA & DEPENDENT-ROUNDING-EXACT-QUOTA
Part A — Water-Filling Rescaler (probs p[0..n-1], integer target m, floor rmin_floor):
1. If n == 0 or m <= 0: return zeros(n). If m >= n: return ones(n).
2. lo_f = min(rmin_floor, m / n); p = clip(p, 1e-12, +inf).
3. lo = 0.0; hi = max(1.0 / min(p), 1e6); if sum(clip(hi*p, lo_f, 1.0)) < m: hi = 1e12.
4. Repeat 60 times: mid = 0.5*(lo+hi); if sum(clip(mid*p, lo_f, 1.0)) < m: lo = mid else hi = mid.
5. out = clip(0.5*(lo+hi)*p, lo_f, 1.0); diff = m - sum(out).
6. If |diff| > 1e-9: slack = (1 - out) if diff > 0 else (out - lo_f); out = clip(out + diff*slack/sum(slack), lo_f, 1.0).
Part B — Randomized Pairwise Dependent Rounding (pi[0..n-1], RNG):
1. frac = random_permutation({i : 1e-12 < pi[i] < 1 - 1e-12}).
2. While len(frac) >= 2: pop i, j; u=pi[i], v=pi[j]; A=min(1-u,v), D=min(u,1-v);
   if A+D > 1e-12: with prob D/(A+D) set (pi[i],pi[j])=(u+A,v-A) else (u-D,v+D);
   push back whichever of i, j remains strictly in (1e-12, 1-1e-12).
3. If len(frac) == 1: round residual entry i to 1 with prob pi[i]. Return (pi >= 0.5).
```

### 7.1 Concrete Model, Buffer, Conformal Calibration, Hot-Cell & Aggregation Specs

- **`Stage1Net` Architecture ($P(d) = 128d + 4{,}609$ floats):**
  `Linear(d, 128) -> LayerNorm(128) -> SiLU -> Dropout(0.10) -> Linear(128, 32) -> LayerNorm(32) -> SiLU -> Linear(32, 1)`.
  Penultimate embedding $h(x) \in \mathbb{R}^{32}$; scalar logit $s(x) \in \mathbb{R}$.
- **Split-Conformal Threshold (`calibrate_device_threshold`):** On disjoint benign validation logits `s_val_ben` of length $n$:
  $$q = \operatorname{clip}\!\left(\frac{\lceil (1 - \alpha_{\text{FPR}})(n + 1) \rceil}{n},\ 0,\ 1\right), \qquad \tau_{\text{det},k} = \mathrm{quantile}(s_{\text{val,ben}}, q).$$
- **`HotCellTracker`:** `mal_counts *= 0.95`, `ben_counts *= 0.95`; for each active site add `clip(cnt, 0.0, 1.0)` (deployed `site_cap_1_min_2`; earlier PoC used `5.0`).
  `mode='count'` (default): `hot = (mal_counts >= 2.0)` (earlier PoC used `1.0`). `mode='lift'`: `hot = (mal_counts >= 2.0) & (mal/(mal+ben+1e-6) >= 0.25)`.
- **`VerdictBuffer` (`cap_total = 5000`):** Split 50/50 into `cap_mal = 2500` (keep most recent 2500 rows, FIFO) and `cap_ben = 2500` (on overflow keep `1250` most recent + `1250` uniform without-replacement sample from older benign rows). Stores `(x, y, pi)`. Round-0 pre-seed per site: up to `120` `boot_ben` + up to `40` balanced known attacks (`max(1, 40 // |known_fams|)` per known family), all with `pi = 1.0`.
- **Local Training (`local_train_buffer`, default):** `AdamW(lr=1e-3, weight_decay=1e-4)`, `epochs=4`, `batch_size=128`, `clip_grad_norm_(5.0)`. Sample weight $sw_i = w_{\text{ipw},i} \cdot w_{\text{cls},i}$ where $w_{\text{cls},i} = \min(\sqrt{n_{\text{neg}}/n_{\text{pos}}}, \text{pos\_cap})$ on positives (`pos_cap = 2.0`), $1.0$ on negatives; if `ipw_eta > 0`, $w_{\text{ipw},i} = \operatorname{clip}(\pi_i^{-\eta}, 0.1, 50.0)$ normalized to mean `1.0`. Optional FedProx term $\frac{\mu_{\text{prox}}}{2}\|\theta - \theta_t\|_2^2$.
- **Server Aggregation (`aggregate_updates`):** Sample-weighted `FedAvg` with $w_k = |X_k^t| / \sum_{j\text{ active}}|X_j^t|$. Adaptive median-norm clipping (for $K \ge 3$ and `clip_mult=2.0`): compute $\Delta_k = \theta_k - \theta_t$, $\text{cap} = \max(2.0 \cdot \mathrm{median}(\|\Delta_k\|_2), 10^{-6})$, scale any $\Delta_k$ with $\|\Delta_k\|_2 > \text{cap}$ by $\text{cap} / (\|\Delta_k\|_2 + 10^{-12})$. Optional coordinate-wise trimmed mean drops `f_trim = floor(alpha_trim * K)` extremes on each side when $K \ge 5$.

```text
ALGORITHM 6: FEDPATROL CLOSED-LOOP EXECUTION
Setup (once, strictly on boot_ben + known_fams):
  S1. Fit federated RobustScaler (Alg. 1 Step 1) across all K sites.
  S2. Train Round-0 Stage1Net theta_0 via FedAvg (3 local epochs, lr=1.5e-3, bs=128, clip_mult=0.0).
      (Each site gets boot_ben + balanced known-attack bootstrap slice, 40% of each known family.)
  S3. Fit one-shot FederatedCodebook (Alg. 1 Steps 2-6, M_C=32 -> C=64).
  S4. Pre-seed local VerdictBuffer (cap=5000) with <=120 boot_ben and <=40 balanced known attacks.
  S5. Initialize server HotCellTracker(C=64, discount=0.95, h_min=1.0, mode='count').

For round t = 0 .. T-1:
  For each active site k in parallel:
    1. Forward pass on disjoint thr_ben -> tau_{det,k} (alpha_fpr=0.05) and OOD stats (mu_h, var_h).
    2. Forward pass on arrival window X_k^t -> logits s_t, embeddings h_t, d_OOD, cells c_t.
    3. B_k = floor(b_k * |X_k^t|); m_cov = round(kappa * B_k); m_pur = B_k - m_cov.
    4. Pursuit mask pm <- Alg. 2 (pi_i = 1.0). Non-pursued pool rem = ~pm.
    5. Compute Laplace profile q_k on c_t[rem] and bbar_k = m_cov / max(|rem|, 1).
  Set r_kc = bbar_k for every cell c. (planned_patrol runs Alg. 3 across active sites instead.)
  For each active site k in parallel:
    6. pi_rem <- Alg. 4A(r_k[c_t[rem]], m_cov, rho * bbar_k); pick <- Alg. 4B(pi_rem).
    7. Query Stage-2 oracle on (pm U rem[pick]) — EXACTLY B_k flows; push (x, y, pi) to VerdictBuffer.
    8. Compute per-cell counts (mal, ben) from inspected flows (upload uint16[2, C] to server).
    9. Train local_epochs=4 with local_train_buffer (or optional PD-PDR plugin); upload theta_k^{t+1}.
       Train the site's own model on the same buffer, starting from its own last weights; keep it at the site.
  Server updates HotCellTracker (clip_max=5.0) and runs aggregate_updates (clip_mult=2.0) -> theta_{t+1}.
  (Audit only: log unbiased HT missed-malware estimate from known pi_i.)
```

---

## 8. Complete Frozen Configuration & Hyperparameter Reference

Exact contents of `poc/configs/final_v4.json` (`sha256: ac64edbaddeb6f29`) plus ablation/stress/journal flags:

| Config Key | Symbol | Frozen Value | Type | Valid Range | Status | Rationale |
|---|---|---:|---|---|---|---|
| `rounds` | $T$ | `20` | int | `>= 10` | Protocol | Full campaign horizon |
| `window_size` | $N_k^t$ | `300` | int | `100–2000` | Protocol | Realistic edge window |
| `budget` | $b_k$ | `0.05` | float | `(0, 0.5]` | Protocol | 5% Stage-2 capacity cap |
| `budget_hetero` | — | `false` | bool | `bool` | Journal toggle | When `true`: `linspace(0.7, 1.3, K) * b` |
| `alpha_fpr` | $\alpha_{\text{FPR}}$ | `0.05` | float | `(0, 0.2]` | Protocol | Conformal benign FPR target |
| `n_centroids` | $M_C$ | `32` | int | `8–64` | Frozen | Gives `C = 64` core/outer cells |
| `codebook_mode` | — | `"input"` | str | `input \| embedding` | Frozen | Avoids drift; PoC-C selected |
| `kappa` | $\kappa$ | `0.15` | float | `[0, 1]` | Development | Share of the budget for patrol (`0.50` in the proof of concept) |
| `opinion_weight` | — | `0.60` | float | `>= 0` | Development | Weight of the second opinion in pursuit |
| `spread_share` | — | `0.67` | float | `[0, 1]` | Development | Share of ranked pursuit spread over clusters (`0.33` in earlier dev) |
| `rho` | $\rho$ | `0.30` | float | `(0, 1)` | Frozen | Positive patrol floor for E3 & HT |
| `sigma_factor` | — | `2.0` | float | `(0, K/2]` | Frozen | $\sigma = \min(0.5, \text{factor}/K)$ |
| `M` | $M$ | `10.0` | float | `1–50` | Frozen | Campaign horizon inside $\phi$ |
| `coord_mode` | — | `"uniform"` | str | `uniform \| log_escape \| entropic \| mixture \| linear \| uncoord` | Development | Same rate for every cell (`log_escape` in the proof of concept) |
| `beta_risk` | $\beta$ | `4.0` | float | `[0, inf)` | Frozen (dev) | Best E1/E2 balance in PoC-A |
| `tau` | $\tau$ | `6.0` | float | `(0, inf)` | Ablation | Used only if `coord_mode='entropic'` |
| `theta` | $\theta$ | `0.50` | float | `[0, 1]` | Ablation | Used only if `coord_mode='mixture'` |
| `coord_steps` | $I$ | `20` | int | `10–60` | Frozen | 10.25 KiB total coord payload |
| `h_cap` | $h_{\text{cap}}$ | `0.35` | float | `[0, 1]` | Development | Max hot-cell share of Pursuit (`0.50` in PoC) |
| `hot_discount` | $\gamma_{\text{hot}}$ | `0.95` | float | `(0, 1]` | Frozen | Counts halve in ≈ 13.5 rounds, but with `h_min = 1.0` a cell with a single malicious verdict stays hot for one round only (`0.95 < 1.0`). `n` verdicts keep it hot for about `1 + ln(n)/0.0513` rounds |
| `hot_min` | $h_{\min}$ | `1.0` | float | `>= 0.5` | Frozen | Min discounted mal count |
| `hot_mode` | — | `"count"` | str | `count \| lift` | Frozen (dev) | `lift` hurt `ton_net` E2 (`0.240`) |
| `hot_lift_thr` | — | `0.25` | float | `(0, 1)` | Ablation | Used only if `hot_mode='lift'` |
| `pursuit_mode` | — | `"boundary_ood"` | str | `boundary \| boundary_ood \| top_score` | Frozen (dev) | PoC-C: `-5.3/-5.9 pp` miss on `ton_net` |
| `learner` | — | `"buffer"` | str | `buffer \| buffer_ipw \| pdpdr \| pdpdr_replay` | Frozen (dev) | Default; `pdpdr` is optional plug-in |
| `pos_cap` | — | `2.0` | float | `[1, 10]` | Frozen (dev) | Fixes `LayerNorm` logit saturation |
| `ipw_eta` | $\eta$ | `0.0` | float | `[0, 1]` | Ablation | Used only if `learner='buffer_ipw'` |
| `kappa_logit` | $\kappa_z$ | `0.25` | float | `> 0` | Plugin | `PD-PDR` proximal anchor |
| `replay_weight` | — | `0.25` | float | `(0, 1)` | Plugin | `pdpdr_replay` mix weight |
| `use_imputer` | — | `true` | bool | `bool` | Plugin | 3-regime residual imputer |
| `local_epochs` | $E$ | `4` | int | `1–5` | Frozen | `3` used in `PD-PDR` ablations |
| `lr` | — | `0.001` | float | `(1e-4, 5e-3)` | Frozen | `AdamW`, `weight_decay=1e-4` |
| `buffer_cap` | — | `5000` | int | `500–20000` | Frozen | Split `2500` mal / `2500` ben |
| `clip_mult` | — | `2.0` | float | `0 \| >= 1.0` | Frozen | Adaptive median-norm clip |
| `use_sharing` | — | `true` | bool | `bool` | Frozen | `false` in `A2_no_sharing` |
| `flows_per_fam` | — | `3` | int | `1–10` | Protocol | `×5` during ST-2 burst rounds |
| `confirm_seeds` | — | `[101..110]` | list | disjoint from `[1,2,3]` | Protocol | 10 untouched confirmation seeds |

---

## 9. Datasets, Exact Preprocessing Pipelines, Gate G0/G1/G2 & Journal-Scale Extensions

All raw datasets are read **in place, read-only** from `data/raw` (zero raw copying, zero physical IoT devices required). All loaders apply `signed_log1p(x) = sign(x) * log1p(|x|)` (mapping NaN/±inf to `0`), strip all identifiers (IPs, MACs, timestamps, checksums, payloads, raw ports, URIs, topics, flow IDs), execute **exact float32 byte-view row deduplication preserving chronological order BEFORE splitting**, and partition each site's benign stream into **disjoint `20% boot_ben | 15% thr_ben | 45% stream_ben | 20% test_ben`**.

### 9.1 Mandatory Gate G0 / G1 / G2 Pre-Flight Audit (`poc/src/audit_data.py`)

Before running experiments on any dataset (existing or newly added):
- **Gate G0 (Leakage & Hygiene):** Univariate ROC-AUC of every feature on balanced `2000 benign + 2000 attack` sample must satisfy `max(auc, 1-auc) < 0.995` (zero single-feature shortcut leaks). Report exact `dup_rate_mean` and chronological flag.
- **Gate G1 (Heterogeneity Dividend):** On benign `stream_ben` profiles ($M_C=32, C=64, b=0.05, \rho=0.30, M=10$), compute pairwise total variation `mean_TV`, coordinated vs. uncoordinated objective ratio $D_{\text{uncoord}} = J_{\text{coord}} / J_{\text{uncoord}}$ and vs. uniform $D_{\text{unif}} = J_{\text{coord}} / J_{\text{unif}}$ across $\tau \in \{3, 6, 12, 100\}$ with 25-resample bootstrap 95% CIs. **Deployment rule:** Use `FedPatrol` as primary method where `mean_TV >= 0.50` and `D_min > 1.15`; classify low-TV datasets as boundary-condition tests.
- **Gate G2 (Campaign Coherence & Band Split):** On native multi-site families, compute $H = \text{across}/\text{within}$ using dot-product histogram similarity $\langle h_i, h_j \rangle$, plus `core_band_frac` (distance $\le R$) vs. `outer_band_frac` (distance $> R$).

### 9.2 Exact Column-Level Specifications of the 4 Verified Public IoT Datasets

Artifact: `poc/results/data_audit_g0.json`. **Zero single-feature leaks (`AUC >= 0.995`) on all 4 datasets.**

| Dataset | Partition & Exact Sites | Feats $d$ | Dup Rate | Chron. | `mean_TV` | G1 Minimax $D$ [95% CI] | Role |
|---|---|---:|---:|---|---:|---:|---|
| **`gotham2025`** | 12 genuine emulated device types (78 CSVs): `iotsim-air-quality`, `iotsim-building-monitor`, `iotsim-city-power`, `iotsim-combined-cycle`, `iotsim-combined-cycle-tls`, `iotsim-cooler-motor`, `iotsim-domotic-monitor`, `iotsim-hydraulic-system`, `iotsim-ip-camera-museum`, `iotsim-ip-camera-street`, `iotsim-predictive-maintenance`, `iotsim-stream-consumer` | 23 | 0.9898* | Yes | **0.8524** | **1.4635** [1.4417, 1.4512] | Primary multi-device benchmark |
| **`nbaiot`** | 9 genuine physical IoT devices (**NO pooling**): `Danmini_Doorbell`, `Ecobee_Thermostat`, `Ennio_Doorbell`, `Philips_B120N10_Baby_Monitor`, `Provision_PT_737E_Security_Camera`, `Provision_PT_838_Security_Camera`, `Samsung_SNH_1011_N_Webcam`, `SimpleHome_XCS7_1002_WHT_Security_Camera`, `SimpleHome_XCS7_1003_WHT_Security_Camera` | 115 | 0.0074 | Yes | **0.7223** | **1.3505** [1.2825, 1.3065] | Real-hardware control (saturated) |
| **`ton_net`** | Natural top-8 `src_ip` hosts (`host_192.168.1.{152,195,190,180,193,194,184}`, `host_172.17.0.5`) **or** synthetic Dirichlet($\alpha$) over 16 `MiniBatchKMeans` modes (`ST-1`) | 40 | 0.5581 | No | **0.6353** | **1.2498** [1.2141, 1.2366] | Primary camouflage & sweep |
| **`edge_iiot`** | 10 genuine sensor normal CSVs (`Distance`, `Flame_Sensor`, `Heart_Rate`, `IR_Receiver`, `Modbus`, `Soil_Moisture`, `Sound_Sensor`, `Temperature_and_Humidity`, `Water_Level`, `phValue`) + 14 attack CSVs | 30 | 0.9189* | Yes | **0.2950** | **1.0757** [1.0000, 1.0043] | Low-heterogeneity boundary test |

*\*Packet-level CSVs contain high identical-header duplicate rates before dedup; exact row dedup ran before splitting. Full journal expansion adds 10s flow aggregation on `Gotham2025` (§9.3).*

**Exact Feature Schemas:**
- **`gotham2025` (23 features):** Numeric (`signed_log1p`): `frame.len`, `ip.ttl`, `ip.proto`, `ip.tos`, `tcp.window_size_value`, `tcp.window_size_scalefactor`, `tcp.pdu.size` (7); Hex-parsed `signed_log1p`: `tcp.flags`, `ip.flags` (2); Top-14 one-hot `frame.protocols` stacks (14). Dropped: `frame.time`, `eth.src/dst`, `ip.src/dst`, checksums, `tcp.options`, raw ports.
- **`nbaiot` (115 features):** All 115 Kitsune damped incremental traffic statistics (`signed_log1p`). Caps: `max_ben_per_dev=4000`, `max_atk_per_file=1200`.
- **`ton_net` (40 realized features):** Numeric (`signed_log1p`): `duration`, `src_bytes`, `dst_bytes`, `missed_bytes`, `src_pkts`, `src_ip_bytes`, `dst_pkts`, `dst_ip_bytes`, `dns_qclass`, `dns_qtype`, `dns_rcode`, `http_trans_depth`, `http_request_body_len`, `http_response_body_len`, `http_status_code` (15); Top-28 one-hot dummies of `proto`, `service`, `conn_state` (25 realized after dedup). Caps: `max_ben_per_site=3500`, `max_atk_per_fam=6000`.
- **`edge_iiot` (30 realized features):** Drops 26 exact ID/payload/port columns (`frame.time`, `ip.src_host`, `ip.dst_host`, `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `icmp.checksum`, `icmp.transmit_timestamp`, `http.file_data`, `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `tcp.ack_raw`, `tcp.checksum`, `tcp.options`, `tcp.payload`, `tcp.seq`, `tcp.srcport`, `tcp.dstport`, `udp.port`, `udp.stream`, `dns.qry.name`, `mqtt.msg`, `mqtt.topic`, `mbtcp.trans_id`, `Attack_label`, `Attack_type`) + any column containing `checksum`. Hex-parsed: `tcp.flags`, `mqtt.conack.flags`, `mqtt.conflags`, `mqtt.hdrflags`. Binary nonzero flags: `http.request.method`, `http.request.version`, `mqtt.protoname`. Prunes columns with global `std <= 1e-6`. Caps: `max_ben_per_sensor=3500`, `max_atk_per_fam=4000`.

**Exact Disjoint Family Splits (Loader Definition vs. Realized Under PoC Row Caps):**
- **`gotham2025`:**
  - *Defined in `data_v4.py`:* `known: [TCP Scan, Mirai UDP Flooding]` | `val_novel: [File Download, Reporting]` | `test_novel: [Telnet Brute Force, Ingress Tool Transfer, C&C Communication]`.
  - *Realized in G0 / PoC under `max_rows_per_type=45000`:* `known: [TCP Scan]` | `val_novel: [File Download]` | `test_novel: [Telnet Brute Force, Ingress Tool Transfer]`. Native G2 coherence: `TCP Scan` (`H=0.973`, core `0.162`), `Telnet Brute Force` (`H=0.973`, core `0.150`), `Ingress Tool Transfer` (`H=0.912`, core `0.272`). *(Full flow-aggregated loader in §9.3 lifts the 45k cap to restore all families.)*
- **`nbaiot`:**
  - *Defined in `data_v4.py`:* `known: [gafgyt_junk, gafgyt_tcp, mirai_ack, mirai_syn]` | `val_novel: [gafgyt_scan, mirai_udpplain]` | `test_novel: [gafgyt_combo, gafgyt_udp, mirai_scan, mirai_udp]`.
  - *Realized in G0 / PoC:* `known: [gafgyt_junk, mirai_ack, mirai_syn]` | `val_novel: [gafgyt_scan, mirai_udpplain]` | `test_novel: [gafgyt_combo, mirai_scan, mirai_udp]`. Native G2 coherence: `H = 0.555–1.000` (`gafgyt_scan` core `0.162`; others `0.005–0.010` core).
- **`ton_net`:**
  - *All realized:* `known: [ddos, dos, scanning, xss]` | `val_novel: [backdoor, injection]` | `test_novel: [ransomware, password, mitm]`. Core-band masses: `password` `0.848`, `mitm` `0.728`, `injection` `0.566`, `ddos` `0.342`, `dos` `0.340`, `xss` `0.167`, `scanning` `0.133`, `ransomware` `0.044`, `backdoor` `0.005`.
- **`edge_iiot`:**
  - *All realized:* `known: [DDoS_UDP_Flood, DDoS_ICMP_Flood, DDoS_TCP_SYN_Flood, DDoS_HTTP_Flood, Port_Scanning]` | `val_novel: [SQL_injection, Uploading, Vulnerability_scanner]` | `test_novel: [Ransomware, Backdoor, Password, XSS, MITM]`. Core-band masses: `Password` `0.267`, `DDoS_HTTP_Flood` `0.159`, `OS_Fingerprinting` `0.135`, `Uploading` `0.039`, `XSS` `0.032`, `SQL_injection` `0.006`, `Vulnerability_scanner` `0.001`; all other families (including `Backdoor`, `MITM`, `Ransomware`) `0.000` core (`100%` outer band).

### 9.3 Journal-Scale Data Extensions (Planned Full Implementation)

1. **`Gotham2025` 10-Second Bidirectional Flow Aggregator (`gotham2025-flow10s`):**
   - **Grouping Key (dropped before modeling):** Canonical bidirectional 5-tuple `(min(ip.src, ip.dst), max(ip.src, ip.dst), min(sport, dport), max(sport, dport), ip.proto)` plus 10s tumbling time bucket `floor(frame.time_epoch / 10.0)`.
   - **Direction:** `fwd` defined by packet matching the first observed `(ip.src, sport)` in the flow window; `bwd` otherwise.
   - **Aggregated Features (≥24, all numeric `signed_log1p`):** `flow_duration`, `pkt_count_{fwd,bwd,tot}`, `byte_count_{fwd,bwd,tot}`, `pkt_len_{mean,std,min,max}`, `fwd_bwd_pkt_ratio`, `fwd_bwd_byte_ratio`, `iat_{mean,std,max}`, `tcp_flag_counts_{SYN,ACK,FIN,RST,PSH,URG}`, `ip_ttl_mean`, `win_size_mean`, plus top-protocol indicator flags.
   - **Labeling Rule:** `y = 1` if any packet in the flow window is non-`Benign`; `family` = majority malicious label within the window (`Benign` if `y = 0`).
   - **Partition Modes:** `K = 12` device-type federation (primary) and `K = 40–78` individual device-CSV federation (scale-up).
   - **Acceptance Check:** Pass G0 (`max single-feature AUC < 0.995`), verify `dup_rate_mean < 0.15` (down from `0.9898`), and confirm full family preservation (`Mirai UDP Flooding`, `Reporting`, `C&C Communication`).
2. **`IoT-PRISM 1.3` (`arXiv:2612.10484`):**
   - **Status (2026-12-24): blocked.** The data is not in `data/raw`, and it cannot be rebuilt from what is there: `CICIoT2023` and `CICIoMT2024` are present only as CSV files, and `CIC IIoT 2025` is absent. No loader is implemented and no result covers this dataset. The studies use the other four datasets until it is available.
   - Rebuilt packet-capture flows from `CICIoT2023`, `CICIoMT2024`, and `CIC IIoT 2025` eliminating known `CICFlowMeter` extraction defects.
   - Strip all IPs/MACs/timestamps/ports/flow IDs; deduplicate before splitting; partition by natural device/segment role; define disjoint `known / val_novel / test_novel` family splits; run full Gate G0/G1/G2 audit before running any simulation.

---

## 10. Complete Experimental Methodology: Adversaries, Baselines, Ablations, Stress Tests & Metrics

### 10.1 Stream & Campaign Schedule (Identical Paired Realizations per Seed)

For each `(dataset, seed)`:
- Active victims per novel family: `n_victims = max(1, min(K // 2, 4 if K >= 8 else 2))`, drawn uniformly without replacement.
- Campaign onset round: `start_r ~ Uniform{2, ..., max(3, T // 3) - 1}`.
- Flow injection rate per active victim per round: `flows_per_fam = 3` (`×5 = 15` during ST-2 burst rounds `r in {4, 5, 6, 7}`, accompanied by a `30%` known-attack flood shrinking benign rows to `max(40, win_size - n_kf)`).
- Strict dev vs. confirmation isolation: `beta_risk`, `pursuit_mode`, `hot_mode`, `pos_cap`, and `learner` were frozen solely on `seeds [1, 2, 3]` and `val_novel_fams`, then locked into `poc/configs/final_v4.json` before evaluating untouched `seeds [101..110]` on `test_novel_fams`.

### 10.2 Exact Adversary Specifications (`E1`, `E2`, `E3`)

- **`E1` (Opportunistic Novel Malware):** Injects unmodified real records from each active novel family at victim sites.
- **`E2` (Symmetric Policy-Aware Record-Selection Camouflage):** Every method exposes its exact analytical/empirical per-cell inspection rate vector $r_{k,\text{cell}}^t \in [0,1]^C$ each round. The simulator computes aggregate credit $\Phi_c^{\text{round}} = \sum_{k\text{ active}} \phi(r_{k,\text{cell}}^t; \sigma, M)$ and updates a symmetric `0.5/0.5` EMA: `last_agg_credit = 0.5 * prev + 0.5 * curr` (initialized to `curr` at $r=0$). On round $r$, the adversary sorts each active family's real records by ascending `last_agg_credit[cell]` and samples strictly from the bottom `max(25, ceil(0.15 * n_fam))` real malicious records.
- **`E3` (Score-Aware Boundary-Hugging Ray Evader):** For every injected novel flow with current Stage-1 logit $s > \tau_{\text{det},k} - 0.15$, runs an **8-step binary search** along $(1-\alpha)x_{\text{mal}} + \alpha x_{\text{ben}}$ ($\alpha \in [0, 0.90]$, $x_{\text{ben}}$ drawn uniformly from site $k$'s `thr_ben`) to find the minimal $\alpha$ placing its logit strictly below $\tau_{\text{det},k} - 0.15$. Cell IDs are recomputed after perturbation.
- **Informed boundary evader:** The same search against the higher of the two logits given by the shared model and by the model trained at the site, for methods that keep such a model (FedPatrol, uncoordinated patrol, LoGo and KAFAL). For the others it equals E3.

### 10.3 Complete Specification of All 14 Federated/Local Comparators + 2 Centralized References

All methods share identical `Stage1Net`, Round-0 $\theta_0$, `RobustScaler`, `VerdictBuffer` (`pos_cap=2.0`, except exact legacy `b5_condefer_v31`), disjoint `thr_ben` conformal thresholds, and exact integer quota $B_k$ (except `b5_condefer_v31` and `r3_oracle_full`):

| ID | Method | Exact Inspection Selection Rule | E2 Cell-Rate $r_{k,\text{cell}}$ | Training Rule |
|---|---|---|---|---|
| `FP` | **`fedpatrol`** | Pursuit (`Alg. 2`) + uniform patrol `bbar` + `Alg. 4`. The PoC used `Alg. 3` for the patrol rates | Uniform `bbar` | `VerdictBuffer` + `FedAvg` |
| none | `planned_patrol` (study code only) | Same as `FP`, but the patrol rates come from `COORDINATE-LOG-ESCAPE` (`Alg. 3`). Shows what planning together adds | Exact $r_{kc}$ from Alg. 3 | `VerdictBuffer` + `FedAvg` |
| `P1` | `p1_local_rare_share` | Pursuit (`Alg. 2`) + single-site $K=1$ `best_response_saturating` (`p = 1/C`) + `Alg. 4` | Exact local $r_{kc}$ | `VerdictBuffer` + `FedAvg` |
| `P2` | `p2_random_share` | Pursuit (`Alg. 2`) + uniform patrol `bbar = m_cov / n_rem` + `Alg. 4B` | Uniform `bbar` | `VerdictBuffer` + `FedAvg` |
| `B1` | `b1_mohr_weinshall` | Pursuit (`Alg. 2`) + one-time cell weights `1 / (1 + server_cell_visits)` + floor `0.05 * bbar` + `Alg. 4` | Empirical cell mean (floor `0.05 * bbar`) | `VerdictBuffer` + `FedAvg` |
| `B2` | `b2_logo_stream` | PoC: local `MiniBatchKMeans` on `h_x` of the shared model (`nc = min(B_k, max(2, min(16, n//10)))`), round-robin by uncertainty. **Study code follows the paper:** `KMeans` with one cluster per inspection on the gradient embedding `h_x * (1 - p_ŷ)` of a model trained only at the site, then the flow the shared model is least certain about in each cluster | Empirical cell mean (empty floor `0.0`) | `VerdictBuffer` + `FedAvg` |
| `B3` | `b3_kafal_stream` | Top-$B_k$ by `KL(p_loc || p_glb) + 0.5 * H(p_glb)` (`p` clipped `[1e-5, 1-1e-5]`) | Empirical cell mean (empty floor `0.0`) | `VerdictBuffer` + `FedAvg` |
| `B4` | `b4_nood_local` | Score `u = 0.50*bz + 0.35*oz + 0.15*sz`, `p_raw = sigmoid(2*u)`, floor `rho*bbar` + `Alg. 4` | Empirical cell mean (floor `rho*bbar`) | `VerdictBuffer` + `FedAvg` |
| `B5` | `b5_condefer_v31` | Legacy Stream-CRC: `pi = pi_min + (1-pi_min)*sigmoid(6*(s - lam))`, `pi_min = 0.30 * b_k`, 240-point grid; Bernoulli draw (expected budget only!). **Study code (`conformal_deferral`):** same inspection rule, trained like the other methods | Empirical cell mean (floor `pi_min`) | Exact legacy `OCV-FedDR` on `Stage1Net`, `lr=0.004`, `ipw_clip=50.0`, $\hat\mu=0.9p+0.05$, HT $\beta_k^*$ |
| `B6` | `b6_k0_top_rand` | `round(0.70 * B_k)` highest logits + random remainder | Empirical cell mean (floor `m_rnd / len(rem)`) | `VerdictBuffer` + `FedAvg` |
| `B7` | `b7_det_cascade` | Top-$B_k$ highest logits (deterministic) | Empirical cell mean (empty floor `0.0`) | `VerdictBuffer` + `FedAvg` |
| `R1` | `r1_local_only` | Same as `P1`, **no hot-cell sharing, no FL** | Exact local $r_{kc}$ | Local `VerdictBuffer` only |
| `R2` | `r2_static_fl` | Zero inspections (frozen $\theta_0$) | All zeros | None |
| `R3` | `r3_oracle_full` | Inspect `100%` of every window (`pi = 1.0`) | All ones | `VerdictBuffer` + `FedAvg` |
| `R4` | `r4_cent_mlp` | Centralized `Stage1Net` matched total labels `K*T*floor(b*N)` (`8%` novel, `12%` known, `80%` benign + `boot_ben`), 6 epochs `lr=1.5e-3`, `bs=256` | N/A | Centralized reference |
| `R5` | `r5_cent_hgb` | Centralized `HistGradientBoostingClassifier(max_iter=120, lr=0.08)` on exact same pooled labels as `R4` | N/A | Tabular tree reference |

### 10.4 Ablation Variants (`A1–A7`) & Stress Tests (`ST-1..ST-5`)

- **Ablations (on `gotham2025` & `ton_net`, E1 & E2, 5 seeds):**
  `A1_uncoord` (`coord_mode='uncoord'`), `A2_no_sharing` (`use_sharing=False`), `A3_linear_credit` (`coord_mode='linear'`), `A4_mixture_th05` (`coord_mode='mixture', theta=0.5`), `A5_kappa_0.0` (`kappa=0.0`), `A5_kappa_1.0` (`kappa=1.0`), `A6_pdpdr_cur` (`learner='pdpdr', local_epochs=3`), `A6_pdpdr_replay` (`learner='pdpdr_replay', local_epochs=3`), `A6_buf_ipw05` (`learner='buffer_ipw', ipw_eta=0.5`), `A7_fedprox` (`fedprox_mu=0.02`).
- **Stress Tests (on `ton_net`, 5 seeds):**
  - `ST-1`: Dirichlet heterogeneity sweep $\alpha \in \{0.1, 0.5, 2.0, 50.0\}$ ($K=8$, E2) comparing `FP`, `P1`, `P2` plus measured G1 `D_min`.
  - `ST-2`: Non-exchangeable burst wave (`2% -> 35% -> 5%`, rounds 4–7, E2) comparing `FP`, `P1`, `B5`, `B7`.
  - `ST-3`: Byzantine clients (`dishonest_frac` = `0.20, 0.30`, E2) claiming `10×` fake credit and adding `+5.0` false malicious counts on random cell `(k*7+r) % C`. *(Implementation note: on `ton_net` with $K=8$, Python `round(0.20 * 8) == round(0.30 * 8) == 2`, so both settings inject exactly `2/8 = 25%` corrupt sites. The full journal suite MUST specify explicit integer counts $f \in \{1, 2, 3\}$ or use $K \ge 12$.)*
  - `ST-4`: Delayed & noisy Stage-2 oracle (E1): `oracle_delay in {1, 3}`, `oracle_noise in {0.05, 0.10}` (symmetric label flip).
  - `ST-5`: Client dropout (`dropout_frac = 0.30`, E2) and tight budget sweep (`b in {0.02, 0.03, 0.05, 0.10}`, E2) comparing `FP`, `P1`, `P2`.

### 10.5 Exact Evaluation Metrics & Statistical Protocol

**Implemented PoC Metrics (all reported in `v4_confirm_results.json`):**
- `missed_frac` *(primary, lower is better)*: fraction of all injected novel-family stream flows that are **neither alerted** ($s_i \ge \tau_{\text{det},k}$) **nor inspected** ($A_i = 1$).
- `novel_insp_frac`: fraction of injected novel flows selected for Stage-2 inspection.
- `mean_disc_delay`: mean rounds from family `start_r` to first inspection (`T = 20` if never inspected).
- `fpr05` / `fpr01`: realized benign FPR on `test_ben` using `thr_ben` split-conformal thresholds ($\alpha \in \{0.05, 0.01\}$).
- `novel_tpr05` / `novel_tpr01`: operational mean per-family novel TPR using `thr_ben` conformal thresholds.
- `novel_tpr_match05` / `novel_tpr_match01`: matched-FPR mean per-family novel TPR evaluated at the exact 95th / 99th percentile of `test_ben` (for apples-to-apples ranking comparisons independent of calibration drift).
- `worst_fam_tpr05`: minimum `novel_tpr_match05` across all evaluated novel families.
- `auc_novel` / `prauc_novel`: mean per-family ROC-AUC and Average Precision on `test_ben` vs. novel family.
- `known_tpr05`: matched-FPR TPR@5% on holdout known families (catastrophic-forgetting regression check).
- `evader_tpr05`: matched-FPR TPR@5% on E3-perturbed novel holdout flows (`<=300`/family).
- `realized_budget_mean` / `max_budget_violation`: mean realized $A/N$ and $\max_{k,t} \max(0, \text{realized} - b_k)$.
- `kb_coord_per_client_round` / `kb_model_per_client_round` / `client_ms_per_round`: exact communication (KiB) and single-core CPU runtime (ms).

**Two Mandatory New Journal-Scale Metrics (Resolving `r1_local_only` Critique):**
1. **Attacked-Site vs. Unexposed-Peer (Never-Attacked Site) Novel TPR@5%:** For each novel family $f$ with victim set $\mathcal{V}_f \subset \{1,\dots,K\}$, separately report `TPR_attacked(f)` evaluated only on $k \in \mathcal{V}_f$ and `TPR_unexposed(f)` evaluated only on $k \notin \mathcal{V}_f$ using each site's own `thr_ben` conformal threshold. (Exposes that standalone `r1_local_only` remains blind on unexposed sites where `FedPatrol` propagates protection.)
2. **1-Epoch Personalized Scoring Protocol (`FedPatrol+Pers`):** At evaluation, each site clones global $\theta_T$, executes 1 local `AdamW(lr=5e-4)` epoch on its own `VerdictBuffer` (`pos_cap=2.0`), re-calibrates $\tau_k$ on disjoint `thr_ben`, and reports both attacked-site and unexposed-peer TPR@5% (directly answering Noura & Salman 2026a).

**Formal Confirmatory Hypotheses (`30` paired seeds in journal suite; `10` in verified PoC):**
- **H1 (Camouflage Resilience):** Under E2 on high-heterogeneity datasets (`mean_TV >= 0.50`, `D_min > 1.15`), `FedPatrol` achieves lower `missed_frac` than `B1–B7` and `P2` (Holm-adjusted Wilcoxon $p_{\text{holm}} < 0.05$).
- **H2 (Hard Budget & Burst Immunity):** Across all scenarios including ST-2 (`35%` flood), `max_budget_violation == 0.0000` (exact), eliminating `ConDefer-FL v3.1` overshoots.
- **H3 (Heterogeneity Dividend Trend):** Under `ST-1` Dirichlet sweep, `FedPatrol`'s `missed_frac` advantage over uniform/random `P2` peaks at high heterogeneity ($\alpha = 0.1$) and narrows toward zero near IID ($\alpha = 50.0$).
- **H4 (Collaborative Peer Protection):** On unexposed never-attacked peer sites, `FedPatrol` (and `FedPatrol+Pers`) substantially outperforms `r1_local_only` on novel-family TPR@5%.

**Statistical Tests:** Paired differences (`FedPatrol` vs. each comparator), `10,000`-resample paired bootstrap 95% CIs, two-sided Wilcoxon signed-rank test with **Holm–Bonferroni FWER correction**, and **Cliff's $\delta$** effect size.

---

## 11. Verified Experimental Evidence (Observed PoC Results Only)

### 11.1 Exploratory Development PoCs (`seeds [1,2,3]`, `val_novel_fams` — `poc/results/POC_DEV_SUMMARY.md`, `265.5s`)

- **PoC-A (Objective Selection — Balanced E1/E2 `missed_frac`):** `log_esc_b4` ($\beta=4.0$) beat Audit 2's mixture $J_\theta$ (`mixture_th_0.5`), bounded-escape entropic $J_\tau$ (`entropic_tau_12`), `P1`, and `P2` on **all 3 dev datasets**: `ton_net` `0.150` (vs `P1 0.158`, `P2 0.173`, `mix 0.174`, `ent 0.167`), `edge_iiot` `0.049` (vs `P1 0.055`, `P2 0.095`, `mix 0.050`, `ent 0.053`), `gotham2025` `0.063` (vs `P1 0.073`, `P2 0.075`, `mix 0.071`).
- **PoC-C (Pursuit Upgrade):** Upgrading Pursuit from boundary-only to **Boundary + Latent OOD (`pur_boundary_ood`)** slashed `ton_net` missed malware by **`-5.3 pp` E1 / `-5.9 pp` E2** (`0.150 -> 0.097`, `0.171 -> 0.112`; TPR `0.155 -> 0.459`) and cut `edge_iiot` E1 delay **`4.11 -> 1.56` rounds** (`E2 0.097 -> 0.081`).
- **PoC-B (Learner Paradox Diagnosis):** Harsh 50/50 class reweighting saturated `LayerNorm`-bounded `Stage1Net` benign logits on `ton_net` (`buffer_unw` TPR collapsed to `0.003–0.155`). Switching to calibrated mild `pos_cap = 2.0` stabilized all methods identically before confirmation.

### 11.2 Primary Confirmatory Results (`seeds [101..110]`, `test_novel_fams` — `poc/results/v4_confirm_results.json`, `1166.66s`)

#### Scenarios E1 (Opportunistic) & E2 (Policy-Aware Camouflage) — 10 Paired Seeds (`r2`, `r3`: 5 seeds)

| Dataset / Scen | `FP` | `P1` | `P2` | `B1` | `B2` | `B3` | `B4` | `B5` | `B6` | `B7` | `R1` | `R2` | `R3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gotham2025` E1** miss ↓ | **0.021** | 0.020 | 0.024 | 0.020 | 0.034 | 0.043 | 0.064 | 0.131 | 0.060 | 0.054 | 0.017 | 0.075 | 0.000 |
| `gotham2025` E1 TPR@5% | 0.710 | 0.725 | 0.704 | 0.724 | 0.761 | 0.710 | 0.731 | 0.708 | 0.719 | 0.723 | 0.957 | 0.666 | 0.762 |
| **`gotham2025` E2** miss ↓ | **0.032** | 0.033 | 0.023 | 0.042 | 0.072 | 0.072 | 0.156 | 0.202 | 0.145 | 0.128 | 0.028 | 0.068 | 0.000 |
| `gotham2025` E2 TPR@5% | 0.701 | 0.704 | 0.706 | 0.720 | 0.761 | 0.710 | 0.735 | 0.482 | 0.767 | 0.749 | 0.951 | 0.666 | 0.810 |
| **`ton_net` E1** miss ↓ | **0.163** | 0.182 | 0.196 | 0.172 | 0.193 | 0.341 | 0.358 | 0.234 | 0.317 | 0.312 | 0.052 | 0.446 | 0.000 |
| `ton_net` E1 TPR@5% | 0.344 | 0.242 | 0.183 | 0.291 | 0.450 | 0.248 | 0.089 | 0.762 | 0.364 | 0.359 | 0.893 | 0.271 | 0.613 |
| **`ton_net` E2** miss ↓ | **0.146** | 0.143 | 0.204 | 0.159 | 0.184 | 0.282 | 0.353 | 0.319 | 0.357 | 0.350 | 0.036 | 0.452 | 0.000 |
| `ton_net` E2 TPR@5% | 0.362 | 0.237 | 0.194 | 0.263 | 0.395 | 0.186 | 0.059 | 0.595 | 0.296 | 0.330 | 0.888 | 0.271 | 0.564 |
| **`edge_iiot` E1** miss ↓ | **0.049** | 0.049 | 0.058 | 0.057 | 0.068 | 0.065 | 0.102 | 0.116 | 0.074 | 0.072 | 0.052 | 0.138 | 0.000 |
| `edge_iiot` E1 TPR@5% | 0.913 | 0.915 | 0.912 | 0.916 | 0.914 | 0.890 | 0.897 | 0.749 | 0.893 | 0.882 | 0.939 | 0.617 | 0.947 |
| **`edge_iiot` E2** miss ↓ *(low-het.)* | **0.145** | 0.137 | 0.079 | 0.081 | 0.031 | 0.201 | 0.066 | 0.250 | 0.241 | 0.228 | 0.139 | 0.176 | 0.000 |
| **`nbaiot` E1 / E2** miss ↓ *(ctrl)* | **0.000/0.000** | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | .003/.005 | 0/0 | 0/0 | 0/0 | .005/.009 | 0/0 |

*All exact-quota methods achieved **`maxViol = 0.0000`** (`budget = 0.049–0.050`). Legacy `B5` (`b5_condefer_v31`) violated budgets by `maxViol = 0.0341–0.0485` (and `0.0866` under ST-2). `FedPatrol` coordination overhead: **`10.25 KiB` (`10.2 KB` rounded) / client / round**; average client round runtime: **`14.0–16.7 ms`**. Centralized matched-label references (`5` seeds): `gotham2025` `R4` TPR@5%=`0.9225` / AUC `0.9885`, `R5` `0.9967` / `0.9983`; `ton_net` `R4` `0.8853` / `0.9810`, `R5` `0.9844` / `0.9960`.*

#### Scenario E3 (Score-Aware Boundary-Hugging Evader) — 5 Paired Confirmation Seeds (`missed_frac` / `evader_tpr05`)

| Dataset | `FP` | `P1` | `P2` | `B4` | `B5` | `B6` | `B7` | `R1` | `R3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gotham2025` E3** | **0.127** / 0.015 | 0.125 / 0.021 | 0.118 / 0.023 | 0.460 / 0.024 | 0.807 / 0.014 | 0.488 / 0.018 | 0.397 / 0.023 | 0.070 / 0.755 | 0.000 / 0.559 |
| **`ton_net` E3** | **0.311** / 0.011 | 0.344 / 0.006 | 0.343 / 0.009 | 0.637 / 0.000 | 0.737 / 0.065 | 0.699 / 0.000 | 0.662 / 0.000 | 0.165 / 0.737 | 0.000 / 0.240 |
| **`edge_iiot` E3** | **0.205** / 0.870 | 0.202 / 0.853 | 0.221 / 0.864 | 0.619 / 0.884 | 0.872 / 0.072 | 0.618 / 0.875 | 0.587 / 0.758 | 0.326 / 0.578 | 0.000 / 0.833 |
| **`nbaiot` E3** | **0.240** / 1.000 | 0.227 / 1.000 | 0.257 / 1.000 | 0.459 / 1.000 | 0.436 / 1.000 | 0.263 / 0.983 | 0.233 / 1.000 | 0.188 / 0.962 | 0.000 / 1.000 |

### 11.3 Full Holm–Bonferroni Paired Wilcoxon Statistics (`missed_frac`; positive = `FedPatrol` wins)

| Dataset / Scen | Comparator | `miss_diff` | 95% Bootstrap CI | `p_holm` | Cliff's $\delta$ | `tpr05_diff` |
|---|---|---:|---|---:|---:|---:|
| **`gotham2025` E2** | `b1_mohr_weinshall` | `+0.0105` | `[+0.0060, +0.0161]` | `0.0235` | `+0.210` | `-0.0187` |
| **`gotham2025` E2** | `b2_logo_stream` | `+0.0406` | `[+0.0216, +0.0580]` | `0.0391` | `+0.710` | `-0.0602` |
| **`gotham2025` E2** | `b3_kafal_stream` | `+0.0404` | `[+0.0212, +0.0604]` | `0.0235` | `+0.500` | `-0.0095` |
| **`gotham2025` E2** | `b4_nood_local` | `+0.1241` | `[+0.0957, +0.1525]` | `0.0195` | `+1.000` | `-0.0340` |
| **`gotham2025` E2** | `b5_condefer_v31` | `+0.1699` | `[+0.1423, +0.2023]` | `0.0195` | `+1.000` | `+0.2192` |
| **`gotham2025` E2** | `b6_k0_top_rand` | `+0.1134` | `[+0.0842, +0.1404]` | `0.0195` | `+1.000` | `-0.0657` |
| **`gotham2025` E2** | `b7_det_cascade` | `+0.0958` | `[+0.0696, +0.1214]` | `0.0195` | `+1.000` | `-0.0481` |
| **`ton_net` E1** | `p1_local_rare_share` | `+0.0197` | `[+0.0065, +0.0322]` | `0.1113` | `+0.140` | `+0.1017` |
| **`ton_net` E1** | `p2_random_share` | `+0.0332` | `[+0.0171, +0.0471]` | `0.0683` | `+0.220` | `+0.1610` |
| **`ton_net` E1** | `b3_kafal_stream` | `+0.1786` | `[+0.1282, +0.2332]` | `0.0195` | `+0.940` | `+0.0959` |
| **`ton_net` E1** | `b4_nood_local` | `+0.1948` | `[+0.1476, +0.2426]` | `0.0195` | `+0.940` | `+0.2552` |
| **`ton_net` E1** | `b6_k0_top_rand` | `+0.1543` | `[+0.1147, +0.1984]` | `0.0195` | `+0.860` | `-0.0201` |
| **`ton_net` E1** | `b7_det_cascade` | `+0.1493` | `[+0.1016, +0.2039]` | `0.0195` | `+0.800` | `-0.0147` |
| **`ton_net` E2** | `p2_random_share` | `+0.0578` | `[+0.0273, +0.0875]` | `0.0391` | `+0.500` | `+0.1681` |
| **`ton_net` E2** | `b2_logo_stream` | `+0.0382` | `[+0.0150, +0.0598]` | `0.0820` | `+0.320` | `-0.0329` |
| **`ton_net` E2** | `b3_kafal_stream` | `+0.1355` | `[+0.0811, +0.1857]` | `0.0196` | `+0.760` | `+0.1757` |
| **`ton_net` E2** | `b4_nood_local` | `+0.2066` | `[+0.1503, +0.2602]` | `0.0195` | `+1.000` | `+0.3030` |
| **`ton_net` E2** | `b5_condefer_v31` | `+0.1729` | `[+0.1145, +0.2377]` | `0.0195` | `+1.000` | `-0.2328` |
| **`ton_net` E2** | `b6_k0_top_rand` | `+0.2109` | `[+0.1477, +0.2822]` | `0.0195` | `+0.960` | `+0.0659` |
| **`ton_net` E2** | `b7_det_cascade` | `+0.2038` | `[+0.1429, +0.2691]` | `0.0195` | `+0.940` | `+0.0322` |
| **`ton_net` E2** | `r1_local_only` | `-0.1096` | `[-0.1504, -0.0712]` | `0.0195` | `-0.780` | `-0.5262` |
| **`edge_iiot` E1** | `b4_nood_local` | `+0.0530` | `[+0.0357, +0.0703]` | `0.0195` | `+0.980` | `+0.0159` |
| **`edge_iiot` E1** | `b5_condefer_v31` | `+0.0677` | `[+0.0491, +0.0879]` | `0.0195` | `+1.000` | `+0.1639` |
| **`edge_iiot` E2** *(boundary)* | `b3_kafal / b5 / b6 / b7` | `+0.0559` to `+0.1051` | all `> 0` | `0.0195` | `>= +0.86` | `>= +0.001` |
| **`edge_iiot` E2** *(boundary)* | `b2_logo / b4_nood / p2_rand` | `-0.1142 / -0.0792 / -0.0661` | all `< 0` | `0.0195` | `-1.000` | `-0.024` to `-0.011` |

*(Non-significant pairs omitted for space are retained verbatim in `poc/results/v4_confirm_results.json`.)*

### 11.4 Ablations (`A1–A7`, 5 Confirmation Seeds) & Stress Tests (`ST-1..ST-5`, 5 Confirmation Seeds)

| Ablation | `gotham2025` E1 (miss / TPR) | `gotham2025` E2 (miss / TPR) | `ton_net` E1 (miss / TPR) | `ton_net` E2 (miss / TPR) | Takeaway |
|---|---:|---:|---:|---:|---|
| **`FedPatrol` (Full)** | **0.021 / 0.710** | **0.032 / 0.701** | **0.163 / 0.344** | **0.146 / 0.362** | Locked reference |
| `A1_uncoord` | 0.019 / 0.715 | 0.046 / 0.690 | 0.176 / 0.397 | 0.165 / 0.359 | Hurts E2 on both (`+1.4 / +1.9 pp`) |
| `A2_no_sharing` | 0.018 / 0.719 | 0.052 / 0.698 | 0.171 / 0.466 | 0.170 / 0.419 | Hurts E2 on both (`+2.0 / +2.4 pp`) |
| `A3_linear_credit` | 0.023 / 0.712 | 0.032 / 0.704 | 0.201 / 0.206 | 0.169 / 0.176 | Collapses `ton_net` TPR (`-13.8 / -18.6 pp`) |
| `A4_mixture_th05` | 0.017 / 0.714 | 0.026 / 0.706 | 0.201 / 0.298 | 0.152 / 0.278 | Worse than $\widetilde{J}_\beta$ on `ton_net` (`+3.8 pp` E1 miss, `-8.4 pp` E2 TPR) |
| `A5_kappa_0.0` | 0.022 / 0.719 | 0.024 / 0.719 | 0.153 / 0.191 | 0.151 / 0.201 | Collapses `ton_net` TPR (`-15.3 / -16.1 pp`) |
| `A5_kappa_1.0` | 0.051 / 0.716 | 0.074 / 0.691 | 0.275 / 0.334 | 0.284 / 0.315 | Nearly `2×` worse miss on both! |
| `A6_pdpdr_cur` | 0.027 / 0.753 | 0.037 / 0.599 | **0.131 / 0.755** | **0.117 / 0.812** | **Strong optional plug-in** on `ton_net` (`+45 pp` TPR!) |
| `A6_pdpdr_replay` | 0.019 / 0.715 | 0.045 / 0.708 | 0.178 / 0.300 | 0.177 / 0.257 | Dominated |
| `A6_buf_ipw05` | 0.017 / 0.718 | 0.044 / 0.706 | 0.160 / 0.377 | 0.172 / 0.374 | No gain over unweighted buffer |
| `A7_fedprox` | 0.018 / 0.712 | 0.049 / 0.696 | 0.167 / 0.420 | 0.162 / 0.427 | Slightly worse E2 miss (`+1.6–1.7 pp`) |

**Stress Tests (`ton_net`, 5 confirmation seeds):**
- **`ST-1` Dirichlet Heterogeneity Sweep (E2):**
  | $\alpha$ | `mean_TV` | $D_{\min}$ ($\beta=4$ / minimax) | `FP` miss | `P1` miss | `P2` miss |
  |---:|---:|---:|---:|---:|---:|
  | **0.1** (high het.) | 0.8086 | 1.0336 / **1.4354** | **0.050** | 0.067 | 0.105 (`-5.5 pp` vs P2!) |
  | **0.5** | 0.5763 | **1.7843** / 1.1521 | **0.087** | 0.098 | 0.100 |
  | **2.0** | 0.3365 | **1.9926** / 1.0000 | 0.115 | 0.144 | **0.101** |
  | **50.0** (near-IID) | 0.0943 | 1.5409 / 1.0000 | **0.132** | 0.201 | 0.139 |
- **`ST-2` Burst Wave (`2% -> 35% -> 5%`, E2):** `FP` `miss=0.261, budget=0.0492, maxViol=0.0000` | `P1` `miss=0.258, maxViol=0.0000` | `B5` (`v3.1`) `miss=0.279, budget=0.0535, maxViol=0.0866` | `B7` `miss=0.424, maxViol=0.0000`.
- **`ST-3` Byzantine (`dishonest_frac=0.20` and `0.30`, both `2/8` corrupt sites on `ton_net`, E2):** `FP` `miss=0.152, tpr05=0.409, maxViol=0.0000` vs. `P1` `miss=0.204, tpr05=0.217`.
- **`ST-4` Delayed & Noisy Oracle (E1):** `delay_1`: `0.182` (AUC `0.899`), `delay_3`: `0.220` (AUC `0.875`), `noise_5pct`: `0.203` (AUC `0.897`), `noise_10pct`: `0.220` (AUC `0.889`), all `maxViol=0.0000`.
- **`ST-5` Dropout & Tight Budgets (E2):** `dropout_30pct`: `FP miss=0.165, tpr05=0.283, maxViol=0.0000`. Budgets: `0.02` (`FP 0.227 / P1 0.188 / P2 0.324`), `0.03` (`FP 0.168 / P1 0.169 / P2 0.275`), `0.05` (`FP 0.168 / P1 0.154 / P2 0.218`), `0.10` (`FP 0.099 / P1 0.096 / P2 0.137`).

### 11.5 Verified Fresh-Seed Production Development Evidence (`seeds 31–40`, `results/validation_*/`)

All 7 validation studies executed with the consolidated production code (`src/fedpatrol/`, commit `afe6d97`) on fresh development seeds `31–40` (`6,060` total runs, `0` missing runs, **`0.0000` maximum budget violation** across every exact-budget method). Confirmation seeds `201–230` (test families) remain untouched.

#### Detection Study (`validation_detection`, 4 datasets × 4 attacks = 16 scenarios, 10 seeds each)

| Method | `missed_malware` ↓ | `matched_det` ↑ | `novel_det` ↑ | `FPR` (Gotham) | `known_det` ↑ | `nbaiot` `inf_bnd` ↓ | Paired vs. `fedpatrol` (`W–L`, raw $p<0.05$) |
|---|---:|---:|---:|---:|---:|---:|---|
| `full_inspection` | 0.0000 | 0.9824 | 0.9766 | 0.0567 (0.0954) | 0.9761 | 0.0000 | upper bound |
| `planned_patrol` | 0.0505 | 0.9635 | 0.9601 | 0.0534 (0.0852) | 0.9736 | 0.1940 | 4W–8L–4T (0 sig W / 0 sig L) |
| **`fedpatrol` (Ours)** | **0.0513** | **0.9678** | **0.9643** | **0.0535 (0.0857)** | **0.9731** | **0.1994** | reference |
| `logo` | 0.0735 | 0.9682 | 0.9632 | 0.0581 (0.0994) | 0.9733 | 0.1802 | 13W–3L (9 sig W / 0 sig L) |
| `ifal` | 0.1034 | 0.9622 | 0.9571 | 0.0575 (0.0982) | 0.9741 | 0.2411 | 16W–0L (12 sig W / 0 sig L) |
| `cell_coverage` | 0.1319 | 0.9567 | 0.9513 | 0.0624 (0.1177) | 0.9745 | 0.2992 | 16W–0L (15 sig W / 0 sig L) |
| `local_patrol` | 0.1321 | 0.9567 | 0.9511 | 0.0601 (0.1074) | 0.9756 | 0.3098 | 16W–0L (10 sig W / 0 sig L) |
| `random_patrol` | 0.1524 | 0.9482 | 0.9415 | 0.0604 (0.1094) | 0.9768 | 0.3220 | 16W–0L (16 sig W / 0 sig L) |
| `celest` | 0.1809 | 0.9691 | 0.9659 | 0.0574 (0.0967) | 0.9722 | 0.2985 | 14W–2L (14 sig W / 0 sig L) |
| `fedmads` | 0.2157 | 0.9245 | 0.9199 | 0.0599 (0.1069) | 0.9762 | 0.4051 | 16W–0L (16 sig W / 0 sig L) |
| `kafal` | 0.2324 | 0.9223 | 0.9167 | 0.0601 (0.1115) | 0.9770 | 0.4234 | 16W–0L (15 sig W / 0 sig L) |
| `score_ranking` | 0.2411 | 0.9252 | 0.9215 | 0.0590 (0.1090) | 0.9744 | 0.4140 | 16W–0L (15 sig W / 0 sig L) |
| `score_and_random` | 0.2682 | 0.9273 | 0.9238 | 0.0586 (0.1059) | 0.9744 | 0.4384 | 16W–0L (16 sig W / 0 sig L) |
| `novelty_sampling` | 0.2913 | 0.9273 | 0.9225 | 0.0600 (0.1136) | 0.9780 | 0.6118 | 16W–0L (16 sig W / 0 sig L) |
| `conformal_deferral` | 0.2968 | 0.9218 | 0.9179 | 0.0583 (0.1072) | 0.9749 | 0.5782 | 16W–0L (16 sig W / 0 sig L) |
| `static_model` | 0.5054 | 0.7737 | 0.7469 | 0.0552 (0.0864) | 0.9363 | 0.8358 | lower bound |
| `centralized_network` / `trees` | — | 0.9961 / 0.9992 | 0.9873 / 0.9991 | 0.0440 / 0.0297 | 0.9952 / 0.9996 | — | centralized refs |

*Holm-adjusted ($p_{\text{holm}} < 0.05$) `missed_malware` counts vs. `fedpatrol` across the 16 scenarios:* `logo` `6W/0L`, `ifal` `8W/0L`, `celest` `12W/0L`, `kafal` `12W/0L`, `fedmads` `13W/0L`, `local_patrol` `10W/0L`, `cell_coverage` `10W/0L`, `random_patrol` `10W/0L`, `score_ranking` `12W/0L`, `score_and_random` `13W/0L`, `conformal_deferral` `14W/0L`, `novelty_sampling` `15W/0L`, `planned_patrol` `0W/0L`. On `matched_detection`, 3 near-saturated N-BaIoT micro-losses are Holm-significant at $\le 0.0008$ (`ifal` `0.9999 vs 0.9997`, `score_ranking` `0.9999 vs 0.9997`, `cell_coverage` `0.9984 vs 0.9976`).

*Per-dataset `fedpatrol` summary (`31–40`, mean over 4 attacks):* `ton_iot` `miss=0.0798, match=0.9154, fpr=0.0470` (aligned `informed_boundary` rose `0.1018 → 0.1621`, while `logo` also rose `0.1272 → 0.1530`); `nbaiot` `miss=0.0834, match=0.9988, fpr=0.0369` (`informed_boundary` gap to `logo` narrowed 66% from `+0.0570` to `+0.0192`); `edge_iiot` `miss=0.0212, match=1.0000, fpr=0.0444`; `gotham` `miss=0.0207, match=0.9571, fpr=0.0857` (`boundary` `miss=0.0139`, down 75% vs. `0.0563` on `21–30`).

#### Paired Component Ablations (`validation_components`, `ton_iot` + `gotham` × `{opportunistic, camouflage, boundary}`, 6 scenarios, `31–40`)

- **Local-manifold OOD vs. `global_ood`:** `0.0295` vs. `0.0329` (`6W–0L`, `−0.0034` missed malware).
- **Eval-only HT calibration vs. `fixed_threshold`:** identical `missed_malware` (`0.0295`) and `matched_det` (`0.9630`), lower mean FPR (`0.0668` vs. `0.0749`; Gotham `0.0862` vs. `0.1016`, `−1.54 pp`), and `+0.0022` `novel_detection`.
- **Unified `PRIORITY_CLUSTERED` vs. `doubt_spreading`:** mixed across the 6 scenarios (`0.0295` vs. `0.0287`, `3W–3L`, `1` raw sig W / `0` sig L; Gotham `−43%` from `0.0116 → 0.0066`, TON-IoT `+0.0067` from `0.0457 → 0.0524`), while reducing N-BaIoT `informed_boundary` gap vs. `logo` by 66%.
- **Second opinion vs. `no_second_opinion`:** `0.0295` vs. `0.1489` (`6W–0L`, `6/6` raw $p < 0.05$, `3/6` Holm-adjusted at `0.0352`, `+0.0857` `matched_det`).
- **Hot-cell sharing vs. `no_sharing`:** `0.0295` vs. `0.0358` (`6W–0L`, `1` raw sig W).
- **Coordinated patrol vs. `coordinated_patrol`:** `0.0295` vs. `0.0293` (`2W–2L–2T`, `0` sig W / `0` sig L), `+0.0106` `matched_det`.

#### Robustness, Budgets, Heterogeneity, Learners & Scaling Highlights (`31–40`, `fedpatrol`)

- **Robustness:** `bursts` `miss=0.0732, fpr=0.0618` (`maxViol=0.0000`); `wrong_verdicts=0.10` `miss=0.0470, fpr=0.0510` (vs. `0.0730` on `11–20` `planned_patrol` + fixed threshold; note different seed cohort and patrol rule); `dropout=0.30` `miss=0.0530, fpr=0.0698`; `verdict_delay=1/3` `miss=0.0232/0.0336`; `dishonest_sites=0/1/2/3` `miss=0.0160/0.0216/0.0236/0.0258` (vs. `0.0216/0.0120/0.0138/0.0187` on `11–20` `planned_patrol`; FPR improved `0.072–0.078 → 0.068–0.069`).
- **Budgets (`0.02–0.10`, `mixed_budgets`):** `miss=0.0379` down to `0.0087` (`mixed=0.0195`), `matched_det` `0.9613–0.9798` (`+2.6` to `+4.0 pp` vs. `11–20` `planned_patrol`).
- **Heterogeneity (`conc=0.1, 0.5, 2, 50`):** `miss=0.0297, 0.0579, 0.0397, 0.0575` (`conc=2, 50` cut `~40–49%` vs. `11–20` `planned_patrol`: `0.0784, 0.0954`).
- **Learners:** `unchanged` `miss=0.0295, match=0.9630` vs. `proximal_learner` `miss=0.0413, match=0.9050`.
- **Scaling (`K=8, 12, 40, 65`):** `miss=0.0005, 0.0022, 0.0003, 0.0013` (`K=65` `fpr=0.0512`).

#### Honest Caveats & Operational Note

1. **Gotham post-stream IP camera shift:** Mean FPR (`0.0857`) cannot reach `0.05` causally because `iotsim-ip-camera-museum` (`0.048 → 0.046 → 0.332`) and `iotsim-ip-camera-street` (`0.048 → 0.041 → 0.293`) remain calibrated during the stream and shift only in the held-out test split.
2. **Edge-IIoTset secondary status:** High raw packet duplication and `uses_mqtt` leak / non-TCP `size=0` limit its weight relative to TON-IoT, N-BaIoT, and Gotham.
3. **DuckDB worker memory clamp (resolved):** `configs/runtime.yaml` keeps `worker_memory_gib: 2` (`RLIMIT_DATA`) and `query_memory_gib: 3`, and `configure_query_db` now clamps DuckDB's `memory_limit` to `min(query_memory_gib, rlimit_gib / 2)` (`1.0 GiB` inside a `2 GiB` worker) with `preserve_insertion_order = true`, verified end-to-end on `ton_iot` and `nbaiot` without OOM.
4. **Confirmation split:** All `31–40` results above (and PoC-07/PoC-08 `4–10` results below) are development results on validation families; untouched confirmation seeds `201–230` (test families) remain reserved for final single-shot confirmation.

#### Priority 1 Additions: PoC-07 (`site_cap_1_min_2`) & PoC-08 (Risk Auditing & `local_only`, dev seeds `4–10`)

- **PoC-07 Byzantine hot-cell quorum (`378` runs, `outputs/pocs/poc_07_byzantine_quorum.json`):** `site_cap_1_min_2` (`largest_site_count=1, fewest_malicious=2`) cuts `byz_all` (`dishonest_sites=1..3`) `missed_malware` from `0.0248` (`d1=0.0221, d2=0.0246, d3=0.0277`) to **`0.0188`** (`d1=0.0184, d2=0.0184, d3=0.0197`, **−24.2%**, `19W–5L–18T`), while clean `missed_malware` stays within the `0.001` gate (`0.0686 → 0.0693`, `+0.0007`) and `matched_detection` improves slightly (`0.9633 → 0.9641`, `max_viol=0.0000`). `quorum_2_sites` was rejected (clean `0.0707`, `+0.0022 > 0.001` gate).
- **PoC-08 Operational risk auditing & exposure split (`448` runs, `outputs/pocs/poc_08_audit_and_unexposed.json`):**
  - *Quiet-malware risk-audit bias (Prop. A):* `fedpatrol` `true_q=0.00162, est_q=0.00157` (**−3.0%**, `quiet_err=0.0005`, naive inspected-set FPR err `0.1320`, HT FPR err `0.0036`) vs. `logo` (**−37.8%**, naive `0.2267`), `ifal` (**−50.8%**, naive `0.1842`), `celest` (**−67.1%**, naive `0.4598`), `fedmads` (**−82.3%**, naive `0.4912`), `kafal` (**−84.8%**, naive `0.6155`), and `score_ranking` (**−85.3%**, naive `0.7381`). Note: `fpr_err_ht` is tiny (`0.0001–0.0012`) on deterministic selectors that inspect nearly all alerted flows; the positivity failure manifests sharply on *un-alerted quiet malware* (`−37.8%` to `−85.3%`) and naive inspected-set FPR (`0.18–0.74`).
  - *Honest `attacked_site_tpr` vs. `unexposed_peer_tpr` (`fedpatrol` vs. standalone `local_only`):* Overall `fedpatrol` `miss=0.0665, match=0.9596, att=0.9622, unexp=0.9581` vs. `local_only` `miss=0.0557, match=0.9758, att=0.9918, unexp=0.9598`. `fedpatrol` leads on `unexposed_peer_tpr` in `ton_iot` (`0.8820 vs 0.8745`, `+0.75 pp`), `nbaiot` (`0.9989 vs 0.9927`, `+0.62 pp`), and `edge_iiot` (`1.0000 vs 0.9853`, `+1.47 pp`), while `local_only` leads on `gotham` (`0.9866 vs 0.9515`, `−3.51 pp`) and on `attacked_site_tpr` overall (`0.9918 vs 0.9622`). This confirms that collaborative sharing helps unexposed peers on 3/4 datasets, while standalone local specialization remains a strong baseline when attacks are local.

---

## 12. Full Journal-Scale Implementation Matrix, Verification Suite & Feasibility

### 12.1 Planned Full-Scale Confirmatory Matrix *(Distinguished from Observed PoC Results)*

| Experiment Block | Datasets | Conditions | Seeds | Primary Outputs |
|---|---|---|---:|---|
| **Core Confirmatory (H1, H2)** | `gotham2025-flow10s`, `ton_net`, `iot_prism_1.3`, `edge_iiot` (boundary), `nbaiot` (ctrl) | `E1`, `E2`, `E3`; all 13+2 methods + `FedPatrol+Pers` | `30` paired | `missed_frac`, `TPR_attacked`, `TPR_unexposed`, `maxViol`, Holm-Wilcoxon |
| **Heterogeneous Budgets** | `gotham2025-flow10s`, `ton_net` | `budget_hetero=True` (`[0.7, 1.3] * b`), `E2` | `15` paired | Exact per-site budget compliance & `missed_frac` |
| **Scale-Up Sweep** | `gotham2025-flow10s` | $K \in \{8, 12, 40, 78\}$ individual device CSVs, `E2` | `10` paired | `missed_frac`, `TPR_unexposed`, `kb_coord`, `client_ms` |
| **Explicit Byzantine Sweep** | `gotham2025-flow10s` ($K=12$), `ton_net` ($K=8$) | Exact integer $f \in \{0, 1, 2, 3\}$ + `30%` | `10` paired | `missed_frac`, `tpr05` vs. unclipped credit ablation |
| **High-Shift `PD-PDR` Plugin** | `gotham2025-flow10s`, `ton_net`, `iot_prism_1.3` | `buffer` vs. `pdpdr_cur`, `E1/E2/E3` | `10` paired | `missed_frac`, `TPR@5%`, AUC, numerical stability |

### 12.2 Manuscript Table (`T1–T6`) & Figure (`F1–F6`) Mapping

- **T1:** Dataset hygiene, Gate G0/G1/G2 summary (`dup_rate`, `mean_TV`, `D_min` [95% CI], native $H$, core/outer mass).
- **T2:** Primary 30-seed E1 & E2 comparison across 5 datasets + centralized refs (`R4`, `R5`) with bold best federated & Holm significance markers.
- **T3:** Attacked-site vs. unexposed-peer TPR@5% (comparing `FedPatrol`, `FedPatrol+Pers`, `P1`, `P2`, `R1`).
- **T4:** Full component ablations (`A1–A7` + `PD-PDR` plug-in).
- **T5:** Stress tests summary (`ST-2` burst maxViol, `ST-3` integer Byzantine $f$, `ST-4` delay/noise, `ST-5` dropout).
- **T6:** Communication payload (`KiB/client/round`) & client wall-clock runtime across $K \in \{8, 12, 40, 78\}$.
- **F1:** Framework architecture diagram + camouflage asymmetry intuition graphic.
- **F2:** Heterogeneity Dividend curve (`ST-1` $\alpha$ sweep: `mean_TV` vs. `D_min` vs. `missed_frac` gap over `P2`, confirming Theorem 2).
- **F3:** Per-round realized inspection fraction during `ST-2` burst wave (`FedPatrol` flat at `0.050` vs. `ConDefer-FL v3.1` spiking to `0.137`).
- **F4:** Budget trade-off curves (`b in {0.02, 0.03, 0.05, 0.10}`: `missed_frac` vs. `b`).
- **F5:** E3 boundary-evader missed fraction & detection delay across methods.
- **F6:** Scale-up plot ($K=8\text{–}78$: coordination `KiB` constant at `10.25 KiB`, `client_ms`, `TPR_unexposed`).

### 12.3 Complete Verification & Mathematical Property Test Suite

**15 Existing Passing Tests (`pytest -q poc/tests/`):**
- `test_fedpatrol.py` (11): `test_best_response_matches_scipy`, `test_theorem2_uniform_optimal_iff_identical_profiles`, `test_entropic_smooth_monotone_in_tau`, `test_proposition3_linear_value_equals_np_power`, `test_dependent_rounding_exact_quota_and_marginals`, `test_propositions_4_and_5_credit_clip_and_attention_only`, `test_pdpdr_bounded_below_and_unbiased_at_theta_t`, `test_ht_missed_malware_audit_unbiased`, `test_pursuit_before_patrol_and_e2_policy_aware`, `test_federated_codebook_and_conformal_threshold_noleak`, `test_log_escape_game_concavity_and_pareto`.
- `test_condefer.py` (4 legacy v3.1 parity): `test_stream_crc_total_budget_and_floor`, `test_ocv_dr_unbiased_and_variance_dominance`, `test_boundary_evader_queries_model_and_evades_det_gate`, `test_ht_weighted_beta_star_reduces_variance`.

**10 Mandatory New Tests for Full Implementation:**
1. Federated vs. pooled `RobustScaler` privacy check (zero raw row transfer) & tolerance parity.
2. Zero-leakage assertion verifying disjoint indices across `boot_ben / thr_ben / stream_ben / test_ben` and disjoint families across `known / val_novel / test_novel`.
3. `Gotham2025` 10s bidirectional flow aggregator correctness (symmetry of canonical 5-tuple, flag counts, majority malicious label, `dup_rate < 0.15`, zero single-feature AUC `>= 0.995`).
4. `TPR_attacked` vs. `TPR_unexposed` unit test confirming `r1_local_only` unexposed peers receive zero novel gradient updates.
5. `FedPatrol+Pers` 1-epoch personalization non-leakage check (`thr_ben` recalibrated strictly after local update, never touching `test_ben`).
6. Heterogeneous budget (`budget_hetero=True`) exact integer quota test (`maxViol == 0.0000` per site).
7. $K = 78$ coordination payload (`10.25 KiB/client/round`), memory, and convergence smoke test.
8. Cross-run deterministic seed reproducibility test (identical JSON outputs across two invocations).
9. Explicit integer Byzantine client count test ($f \in \{1, 2, 3\}$) verifying exact corrupted-site count and Prop. 4/5 bounds.
10. `E2` symmetric credit computation audit verifying every comparator produces a valid $r_{k,\text{cell}}^t \in [0,1]^C$.

### 12.4 Computational Feasibility & Parallelism Settings

- **Measured workstation baseline:** Ryzen 5 7600, 35 GiB RAM, single-threaded CPU workers (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`) with Python `multiprocessing` `spawn` context (required to prevent PyTorch fork autograd deadlocks and BLAS thrashing). Zero GPU required.
- **Measured timings:** `2.0–3.3 s` per 20-round simulation on 1 CPU core (`14.0–16.7 ms` per active client round); full 4-dataset × 10-seed confirmation + ablations + ST-1..ST-5 completed in **`1166.66 s` (~19.4 min)** across 6 cores.
- **Projected full 30-seed journal matrix:** ~`1.5–2.5 hours` wall-clock on 6–10 CPU cores.

### 12.5 Honest Limitations, Remaining Risks & Mitigations

1. **Low-Heterogeneity Boundary (`Edge-IIoTset` E2):** When cross-site diversity is low (`mean_TV = 0.2950`, `D_min = 1.0757`) and attacks sit largely in the outer band (`0.000` core for `Backdoor`/`MITM`/`Ransomware`), `b2_logo_stream` (`0.031`) and `p2_random_share` (`0.079`) beat `FedPatrol` (`0.145`). *Mitigation:* Gate `G1` deployment rule (`mean_TV >= 0.50`, `D_min > 1.15`).
2. **Local-Only Personalization Advantage (`r1_local_only`):** Consistent with Noura & Salman (2026a), `r1_local_only` excels on sites that already observed an attack. *Mitigation:* Journal suite adds `TPR_unexposed` (never-attacked peers) + 1-epoch `FedPatrol+Pers` (§10.5).
3. **Packet-Level Duplication in `Gotham2025` / `Edge-IIoTset`:** High raw packet dup rates (`0.9898` / `0.9189`). *Mitigation:* `gotham2025-flow10s` bidirectional aggregator + `IoT-PRISM 1.3` (§9.3).
4. **High-Shift Learner Trade-Off:** Default `VerdictBuffer` is stable across all datasets; `PD-PDR` plug-in surged on `ton_net` E2 (`0.117` miss / `0.812` TPR) while slightly dipping on `gotham2025` E2 (`0.599` TPR vs. `0.701`). *Mitigation:* Documented optional plug-in, benchmarked head-to-head across the full matrix.
5. **Privacy of Coverage Credits:** Clipped per-cell credits reveal coarse traffic mix. Secure aggregation (Bonawitz et al. 2017) hides individual credits from the server but requires lightweight range proofs to preserve Proposition 4's clipping bound.
6. **Feature-Space `E3` Evasion:** `E3` perturbs tabular features along a ray toward benign rather than mutating live ELF binaries or PCAPs; live problem-space evasion remains outside software-only scope.

### 12.6 Realistic Implementation Roadmap & Acceptance Criteria

- **Week 1:** Implement federated `RobustScaler` everywhere, `gotham2025-flow10s` aggregator, and `IoT-PRISM 1.3` ingestion; pass G0/G1/G2 audits and tests 1–3.
- **Week 2:** Implement `TPR_attacked` / `TPR_unexposed`, `FedPatrol+Pers`, explicit integer Byzantine $f$, and $K \in \{8, 12, 40, 78\}$ scale-up; pass tests 4–10.
- **Week 3:** Execute full 30-seed confirmatory matrix (§12.1) and generate Tables T1–T6 & Figures F1–F6 (§12.2).
- **Week 4:** Draft manuscript targeting *IEEE IoTJ* (primary) or *IEEE TIFS / TDSC*; repeat arXiv/naming overlap check prior to submission.
- **Acceptance Criteria:** Reproducible deterministic results matching PoC parity on unchanged splits; H1–H4 evaluated honestly with Holm–Bonferroni CIs; zero hard-budget violations (`maxViol == 0.0000`); zero leakage; `25/25` unit/property tests passing.

---

## 13. Verified Scientific References

All 20 arXiv entries below are API-verified with valid PDFs stored locally under `literature/` (`literature/index.yaml`, `literature/references.bib`):

1. **Mohr, L., & Weinshall, D. (2026).** *Coordination on a Budget: Federated Active Learning with Few Labels.* `arXiv:2608.18634` (`literature/2608.18634.pdf`).
2. **Noura, H. N., & Salman, O. (2026a).** *When does federated intrusion detection help? Personalisation and robust aggregation under cross-testbed heterogeneity.* `arXiv:2612.13972` (`literature/2612.13972.pdf`).
3. **Noura, H. N., & Salman, O. (2026b).** *IoT-PRISM: CICIoT2023, CICIoMT2024 and CIC IIoT 2025 Rebuilt from Their Packet Captures.* `arXiv:2612.10484` (`literature/2612.10484.pdf`).
4. **Zong, C.-C., & Huang, S.-J. (2026).** *Federated Active Learning Under Extreme Non-IID and Global Class Imbalance (FairFAL).* `arXiv:2603.10341` (`literature/2603.10341.pdf`).
5. **Belarbi, O., Spyridopoulos, T., Anthi, E., Rana, O., Carnelli, P., & Khan, A. (2025).** *Gotham Dataset 2025: A Reproducible Large-Scale IoT Network Dataset for Intrusion Detection and Security Research.* `arXiv:2502.03134` (`literature/2502.03134.pdf`).
6. **Sun, Y., Li, X., Lin, T., & Zhang, J. (2024).** *Learn How to Query from Unlabeled Data Streams in Federated Learning (LeaDQ).* `arXiv:2412.08138` (`literature/2412.08138.pdf`).
7. **Zrnic, T., & Candès, E. J. (2024).** *Active Statistical Inference.* `arXiv:2403.03208` (`literature/2403.03208.pdf`).
8. **Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. (2023).** *Conformal PID Control for Time Series Prediction.* `arXiv:2307.16895` (`literature/2307.16895.pdf`).
9. **Kim, S., Bae, S., Song, H., & Yun, S.-Y. (2023).** *Re-thinking Federated Active Learning based on Inter-class Diversity (LoGo).* `arXiv:2303.12317` (`literature/2303.12317.pdf`).
10. **Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2022).** *Conformal Risk Control.* `arXiv:2208.02814` (`literature/2208.02814.pdf`).
11. **Feldman, S., Ringel, L., Bates, S., & Romano, Y. (2022).** *Achieving Risk Control in Online Learning Settings.* `arXiv:2205.09095` (`literature/2205.09095.pdf`).
12. **Verma, R., & Nalisnick, E. (2022).** *Calibrated Learning to Defer with One-vs-All Classifiers.* `arXiv:2202.03673` (`literature/2202.03673.pdf`).
13. **Gibbs, I., & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* `arXiv:2106.00170` (`literature/2106.00170.pdf`).
14. **Farquhar, S., Gal, Y., & Rainforth, T. (2021).** *On Statistical Bias In Active Learning: How and When To Fix It (LURE).* `arXiv:2101.11665` (`literature/2101.11665.pdf`).
15. **Arp, D., Quiring, E., Pendlebury, F., et al. (2022).** *Dos and Don'ts of Machine Learning in Computer Security.* `arXiv:2010.09470` (`literature/2010.09470.pdf`).
16. **Mozannar, H., & Sontag, D. (2020).** *Consistent Estimators for Learning to Defer to an Expert.* `arXiv:2006.01862` (`literature/2006.01862.pdf`).
17. **Byrd, J., & Lipton, Z. C. (2019).** *What is the Effect of Importance Weighting in Deep Learning?* `arXiv:1812.03372` (`literature/1812.03372.pdf`).
18. **Mirsky, Y., Doitshman, T., Elovici, Y., & Shabtai, A. (2018).** *Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection.* `arXiv:1802.09089` (`literature/1802.09089.pdf`).
19. **Trapeznikov, K., Saligrama, V., & Castanon, D. (2012).** *Multi-Stage Classifier Design.* `arXiv:1205.4377` (`literature/1205.4377.pdf`).
20. **Dudík, M., Langford, J., & Li, L. (2011).** *Doubly Robust Policy Evaluation and Learning.* `arXiv:1103.4601` (`literature/1103.4601.pdf`).

**8 Additional Verified Recent Entries in `literature/references.bib` (28 total entries with the 20 arXiv PDFs above):** Cao et al. (*KAFAL*, ICCV 2023, `arXiv:2211.13579`); Zong, Jin, & Huang (*IFAL*, IJCAI 2025, `doi:10.24963/ijcai.2025/812`); Tang et al. (*FedMADS*, `arXiv:2612.09536`, 2026); Ongun et al. (*CELEST*, `arXiv:2205.11459`, 2022); Wang et al. (*FALCON*, IEEE TMC 2026, `doi:10.1109/TMC.2026.3684501`); Zhang & Yang (*UBR*, IEEE ICTAI 2024, `doi:10.1109/ICTAI62512.2024.00127`); Qiao et al. (*PW-OCP / DR-OCP*, `arXiv:2609.30811`, NeurIPS 2026); Li & Cui (*PFC-FedIDS*, PRICAI 2026).

**Additional Foundational Works Cited in Prose (not stored in `literature/references.bib`):** Sekar et al. (*cSamp*, USENIX NSDI 2008); Kodialam & Lakshman (IEEE INFOCOM 2003); Bonawitz et al. (*Practical Secure Aggregation*, ACM CCS 2017); Aouedi et al. (*METALS*, IEEE ISCC 2024); Deville & Tillé (*Biometrika* 1998); Rubin (*Biometrika* 1976); Meidan et al. (*N-BaIoT*, IEEE Pervasive Computing 2018); Moustafa (*TON-IoT*, IEEE TII 2021); Ferrag et al. (*Edge-IIoTset*, IEEE Access 2022).
