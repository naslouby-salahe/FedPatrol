# FedPatrol manuscript plan

**Working title**
Federated IoT malware detection under exact local inspection quotas

**Question**
Can sites sharing a model and limited cell statistics miss fewer novel flows than independent sites and competing allocation policies at the same inspection cost? A useful answer also quantifies false alarms, coverage of rare families and the reliability of estimates from selective inspection.

**Editorial decision**
Hold the abstract's numerical claims until a frozen evaluation is complete. Use the current [publication guide](../../results/README.md). For each quoted number retain the split, input manifest, table, dataset, attack, condition, method, measure and seed range. Cite the underlying CSV even if the graphic appears in print. Keep signed losses and failed checks in the supplement.

## Method and scope

Describe the information each site has before selection, how shared scores, local evidence and verdict memory rank candidates, how patrol samples the remainder, and when delayed verdicts enter training. Give pseudocode for integer allocation, the randomized exchange when the patrol share rounds to zero, and inclusion probabilities. State when a flow has zero chance of inspection. Prove the quota identity and state the support assumptions of the audit estimator. Describe model updates, cell reports and their trust assumptions. Keeping traffic local offers no formal privacy guarantee.

Count a novel flow as missed when it is neither alerted nor confirmed. This measure and the audit are retrospective. They credit eventual reported verdicts even when delivery falls after the final round. Discovery and learning depend on arrival time. Report its share of novel stream traffic separately from held-out detection. Explain the site threshold and the one-sided extra correction when estimated FPR exceeds the target. This calibration changes the evaluation threshold only. FedPatrol and planned patrol use feedback. The other policies use fixed calibration. Include the fixed-threshold FedPatrol ablation to assess this asymmetry. Matched detection uses held-out benign scores as an operating-point diagnostic. Include actual FPR and the strict 1% operating point. Quantile ties can change the achieved rate. Distinguish the 5% inspection budget from the 5% FPR target.

For each site-window estimate benign mass in alerted and quiet traffic by subtracting inverse-probability weighted reported positives from the respective observed group sizes. Preserve the original complementary estimator. For the projected variant, floor each mass at zero before accumulating site totals. Divide accumulated alerted benign mass by accumulated total benign mass with the configured denominator floor. Report mean absolute site error and the original quiet-malware error. Projection can introduce bias. No unbiasedness claim applies to ratios, clipped estimates, corrupted reports or unsupported traffic.

### Score-assisted audit

Within each site-window let $A$ be the alert set and $S$ the inspected set. Define $q_i$ as one when the pre-inspection model logit exceeds its alert threshold by more than four and zero otherwise. The estimated positive total among alerts is

$$
\widehat{P}_A=\sum_{i\in A} q_i + \sum_{i\in A\cap S} \frac{y_i-q_i}{\max(\pi_i,\epsilon)}.
$$

Here $y_i$ is the reported verdict and $\pi_i$ the conditional inspection probability. Subtract this total from the alert count and clip to the interval from zero to the alert count. Divide by window size. Use the projected estimator for quiet benign mass. Accumulate the two masses within site before taking a ratio. Retain all three FPR audit errors against the simulator truth. Use identical inspection decisions for these comparisons. The estimator has no effect on alerting, training or threshold updates.

Cite the [survey regression literature](https://www150.statcan.gc.ca/n1/pub/12-001-x/2022001/article/00003-eng.pdf) for model-assisted estimation. The implementation uses fixed predictions and a residual correction. It fits no survey regression. With positive support, correct conditional inclusion probabilities, no active floor and faithful verdicts, inverse weighting recovers the residual total in conditional expectation. This argument concerns the unprojected total only. The score margin was chosen during development. Report performance under wrong verdicts and low budgets, where rare residuals or lack of support can dominate the estimate.

## Decision rules and controls

For each participating site with a whole patrol slot and both verdict classes in its pre-round buffer, compute the log ratio of distance to the nearest benign and malicious examples, using the configured smoothing and clipping. A quiet flow produces an additional alert only if this value strictly exceeds its maximum on the local benign calibration pool. Ties do not qualify. For the remaining candidates compute the minimum Euclidean distance to benign bootstrap and calibration flows and the minimum distance to malicious examples in the pre-round buffer. Add the configured distance floor to each minimum. Retain the alert only if the first smoothed distance exceeds half the second. This check adds two nearest-neighbour searches on the proposed alerts only. Reusing a calibration pool and overlapping buffers precludes an independent-test interpretation. Count each additional alert, each additional false alarm and each newly covered novel flow. Deduct flows already confirmed when counting incremental novel coverage. The number of alerts can exceed the inspection quota. Include the cost of triaging false alarms.

### Reassigning model alerts within a site and window

For each participating site rank novelty by the empirical fraction $p$ of current window scores at or below the flow's novelty. Ties receive the upper rank. Give flows with inspection probability below one a bonus $2\operatorname{clip}((p-0.975)/0.025,0,1)$ on their model margin. Keep every additional memory alert and every model alert with certain inspection. Fill the remaining model alert slots by descending adjusted margin among the remaining flows, resolving ties in original flow order. This uses the inclusion probabilities available before the inspection draw. The program passes only these probabilities from the selection record into the ranking function. The inspection mask and verdicts play no part in the ranking.

Report exchanges and both directions of error. Count unresolved novel promotions minus unresolved novel displacements for incremental coverage and promoted minus displaced benign alerts for incremental false alarms. Add the corresponding memory counts for the joint effect relative to model-only alerts. The reassignment preserves the number of alerts exactly in each participating window. It can change the audit and subsequent deployment calibration. Use the no-reassignment arm for that comparison.

### Deployment scoring

For deployment let $z$ denote the final shared logit and $u$ the initial logit. The checkpoint score is $z + w \exp(-|u|) \operatorname{clip}(u-z,-c,c)$. The configured share is $w=0.5$ and the bound is $c=1$. Recompute the threshold with the same scoring function on local calibration rows. This requires one additional forward pass and retention of the initial checkpoint. It does not require a second model transmission per round. Describe memory search costs in terms of buffer size and flow dimension. Avoid claims about measured inference latency from the logical communication model.

Each site then adds a bounded local distance term to the checkpoint score. Let $d_5$ be Euclidean distance to the fifth-nearest row of the local benign bootstrap set after applying the same feature scaler as the model. With $L=2$ and share $s=1$, the addition is

$$
s\min\{L,\log(\max(1,d_5))\}\operatorname{clip}(z+L,0,1).
$$

This contribution vanishes for $z\leq -2$, for distances at most one, and for sites with fewer than five reference rows. Apply it to calibration, benign evaluation, known and novel flows, and the fixed diagnostic workload. No evaluated flow enters the reference pool. The same input can receive different scores at different sites. Report site-specific and pooled operating points separately. Charge the local storage for the benign pool and the cost of the distance search. Exact brute-force search over $B$ reference flows of dimension $p$ takes order $Bp$ work per eligible query. Avoid extrapolating latency from model size alone.

For target $t$ and complementary audit estimate $e$, compute the previous rate $r$ by clipping $t-[(e-t)+\max(e-t,0)]$ to the configured interval. At positive targets the curved rule subtracts $0.5\max(t-r,0)^2/t$ from $r$ and enforces the lower bound again. When no verdict history exists, use the nominal rate. The distance score and feedback adjustments apply to deployment evaluation only. Neither changes the online inspection policy. A gain in matched detection therefore cannot explain a reduction in online misses.

Compare model-only alerts, no reassignment, no checkpoint correction, no distance correction, linear asymmetric feedback, symmetric feedback and fixed calibration separately. The two score ablations each leave the other correction in place. For comparisons with fixed-calibration policies, report `common_threshold_detection` and `common_threshold_fpr`. Policies share the threshold rule in this comparison while their learned scores still differ. The evader diagnostic uses a fixed workload based on the unadjusted detector. It cannot establish robustness to an attacker adaptive to the new score.

## Comparator provenance for Table 2

Describe the five literature baselines as inspection policies adapted to the shared simulator. Give the binary score inputs, update rule and quota rounding. Separate the choice of inspections from detector changes. A result against an adapted selector supports a claim about that implementation under the study budget. It cannot establish superiority over the authors' complete systems.

| Source | What FedPatrol evaluates | Limit on interpretation |
|---|---|---|
| [LoGo](https://arxiv.org/abs/2303.12317) | Cluster local embeddings weighted by uncertainty. Select from clusters by the shared score's distance to the decision boundary. | The simulator supplies the local model, traffic windows and learning schedule. |
| [KAFAL](https://openaccess.thecvf.com/content/ICCV2023/papers/Cao_Knowledge-Aware_Federated_Active_Learning_with_Non-IID_Data_ICCV_2023_paper.pdf) | Rank binary local-to-shared KL divergence plus weighted shared entropy. | This proxy omits KAFAL's knowledge-compensatory update. |
| [CELEST](https://arxiv.org/abs/2205.11459) | Spend part of the quota on high shared scores. Fill remaining slots by local anomaly scores among unselected flows. | The original system addresses HTTP threats. The experiment uses prepared IoT feature vectors. |
| [FedMADS](https://arxiv.org/abs/2612.09536) | Add KL divergence on normalized local and shared hidden representations to predictive cross-entropy. | The common neural detector replaces the original explainable rule model. Cite the linked manuscript unless formal proceedings are verified. |
| [IFAL](https://ijcai.org/proceedings/2025/0812.pdf) | Combine entropy-adjusted prediction disagreement with shared uncertainty and diversify by local embedding clusters. | This is a binary implementation of the selection principle. |

For each comparison report supported inspection probability, missed malware, active false alarms, measured seeds and matched detection. Deterministic selectors can have excellent apparent audit error while excluding most traffic from inspection. Distinguish the local-only model from local patrol. Separate unrestricted inspection and centralized access from the equal-budget ranking.

## Proposed main tables

| ID | Question and evidence | Editorial check |
|---|---|---|
| T1 | Which traffic and families were available? Use `dataset_summary`, `gate_diagnostics`, split roles in the study config and family support from `detection_families`. | Show sites, dimensions, duplicates, leakage checks and known, validation and test counts. Keep Edge-IIoTset secondary because the MQTT indicator nearly separates classes. |
| T2 | Who receives which information and budget? Use `experimental_settings`, baseline settings and `detection_runs`. | Give supervision, sharing, inspection access and update rules for each method. Separate full inspection, static and centralized references from quota-matched competitors. Conformal deferral targets an expected budget and can overspend in individual windows. Report its violations separately. Label adaptations and verify original citations. |
| T3 | How often is malware missed? Use `primary_endpoints`, then `detection_summary` for precision and intervals. | Show all 12 primary dataset by attack cells. Include FedPatrol, LoGo, planned patrol and local only. Give matched detection alongside achieved FPR. Include all methods in S1. |
| T4 | Where is the gain reliable? Use `detection_comparisons` for FedPatrol against LoGo, planned patrol, local only, random and local patrol. | Report mean paired differences in percentage points, 95% intervals, adjusted probabilities and direction. Include both audit errors, the projected alternative, site and matched detection. |
| T5 | Which components matter? Use `components_summary` and `components_comparisons`. | Separate memory, discount, coordination, local opinion, learner, patrol and threshold effects. Report the distance, checkpoint and feedback ablations alongside model-only alerts. Show regressions by scenario. |
| T6 | What does deployment cost? Use `budgets_runs`, `budgets_rounds`, `scaling_summary` and `robustness_comparisons`. | Report largest violation, unsupported share, delay, undiscovered fraction, extra alerts, incremental catches, false alarms and model versus coordination KiB. Distinguish simulated traffic from measured runtime. |

## Proposed main figures

| ID | Panels from the publication catalog | Reading order |
|---|---|---|
| F1 | `system_overview`, `inspection_pipeline`, `calibration_mechanism` | Trace one round, local versus shared state and evaluation-only feedback. |
| F2 | `missed_malware_overview`, `paired_missed_malware`, `round_misses` | Show absolute risk, paired effects and how misses accumulate. Exclude rounds without a novel denominator. |
| F3 | `operating_fpr`, `matched_detection_overview`, `paired_matched_detection`, `detection_tradeoff` | Separate improved ranking from a more permissive alarm threshold. |
| F4 | `risk_audit_error`, `audit_projection`, `stream_false_alarms`, `budget_compliance` | Show both original audit errors, the projected and score-assisted estimates and inspection cost. |
| F5 | `ablation_paired_deltas`, `budget_curves`, `budget_matched_detection` | Identify mechanism and operating range. Show the 1% budget even if performance deteriorates. |
| F6 | `verdict_delay_and_noise`, `byzantine_robustness`, `communication_and_delay` | Locate failure conditions and communication costs. |

## Supplement and reviewer checks

Each study exports runs, missing combinations, summaries, comparisons, family counts, site audits and round counts when records exist. Use the split index for exact filenames. Data tables include diagnostics beyond those selected for typesetting.

| ID | Comparisons and figures |
|---|---|
| S1 | All 19 detection methods, all four scenarios and Edge-IIoTset separately. Include local and random patrol, cell coverage, KAFAL, CELEST, FedMADS, IFAL, novelty sampling, conformal deferral and score baselines. Show `site_threshold_detection`, `paired_novel_detection`, `matched_at_one_percent`, `known_family_detection`, `precision_recall_area` and ranking quality. |
| S2 | Show `seed_distributions`, `seed_ecdf`, `win_loss_matrix`, `weakest_family`, `exposure_split`, `undiscovered_families` and `evasion_detection`. Report site-family denominators and actual versus matched positive counts. Count repeated benign and known support once per site and run. Use hits at both nominal matched rates, tie counts and available evader denominators. Exposure denotes scheduled campaign membership for a site and family. The weakest-family statistic averages the minimum matched family detection rate at each site. |
| S3 | Report every component variant, `ablation_missed_malware`, `ablation_detection_fpr` and `learner_comparison`. The learner study covers TON-IoT and Gotham in three scenarios. |
| S4 | Show `mixed_budgets`, both budget audit curves and `heterogeneity_curves`. Compare 1%, 2%, 3%, 5% and 10% budgets. Concentration varies on TON-IoT only. |
| S5 | Compare retrospective misses with `missed_at_horizon`, which includes unalerted novel positives still awaiting delivery. Show `byzantine_quorum`, `robustness_wrong_verdicts`, `robustness_verdict_delay`, `bursts_and_dropout` and `robustness_fpr_control`. These stress tests use camouflage. Avoid extrapolation to other scenarios. |
| S6 | Report `scaling_curves` at 8, 12, 40 and 65 Gotham sites. For hardware claims measure repeated uncached runs under identical worker and thread limits. Record hardware, package versions, peak memory and elapsed time separately. Cached operation logs cannot establish per-method speedups. |
| S7 | Archive `dataset_overview`, `gate_diagnostics`, `gate_features`, `gate_families`, `study_coverage`, `reproducibility_manifest`, `figure_points`, `figure_labels` and the catalog. Range tags contain lower and upper endpoints. Tradeoff tags identify the method. Round indices start at zero in CSV and one on plots. Difference consecutive cumulative counts to recover increments. During dropout, novel outcomes include all sites. Eligible and unsupported flow counts cover participating sites. Absent flows are separate. |

## Reconstructing operational metrics

Use `operator_workload` for pooled counts and `site_operating_points` for within-site checks. For each dataset and scenario show the distribution of held-out minus stream FPR across sites. Keep the same site and seed when subtracting. Inspect the highest-FPR sites alongside their benign support and detection. Do not select a threshold from evaluation rows. The calibration routine uses an interpolated quantile at a corrected and capped probability. Avoid claiming an exact finite-sample coverage guarantee, particularly under temporal shift or adaptive feedback.

The audits CSV contains site sums of within-window shares. For stream FPR divide false alerts by true benign mass per site and average over sites with positive benign mass. For each FPR audit estimate divide the numerator by the larger of the denominator and the configured floor times the number of active rounds, then clip the result to the unit interval. Reconstruct quiet-window MAE by dividing accumulated absolute error by active windows. Distinguish this from the absolute error of the overall quiet mean, where errors of opposite sign can cancel. Identify deterministic policies and report zero-probability flows. Audit errors for such policies are descriptive and do not validate design-based inference.

For active sites, report false alarms per 1,000 flows as 1,000 times the sum of `active_false_positives` divided by the sum of `eligible`. For pooled FPR use `active_benign` as denominator. For alert precision divide the difference between `active_alerts` and `active_false_positives` by `active_alerts`. Leave zero-denominator rates undefined. Repeat for absent sites with the corresponding `absent_` counts. Report the missed fraction for the same population using its missed and novel counts. A pooled rate generally differs from the site mean. The equal inspection budget leaves triage workload unconstrained.

Report site totals and round totals separately. The data do not identify their joint distribution. The rounds CSV provides per-round totals across sites. Additional false positives refer to benign flows, while additional novel catches exclude already confirmed flows. The remainder includes known malware and redundant alarms on confirmed novel flows. Report the two denominators separately. A change in held-out FPR can have a different sign from the change in stream FPR.

## Checks before interpreting component effects

Explain that “No hot-cell sharing” disables hot-cell exchange while retaining shared model training. Removing verdict memory affects both ranking and additional alarms. “No verdict memory” retains reassignment, while “Model alerts alone” retains memory in inspection ranking. Their difference mixes both effects. Compare “No alert reassignment” with “Model alerts alone” descriptively to isolate the extra memory alarms. The planned checkpoint and distance ablations remove one correction at a time. [PoC 16](../pocs/poc_16_deployment/README.md) also removes both corrections for a raw model diagnostic.

Report overlap counts before discussing generalization. [PoC 17](../pocs/poc_17_overlap/README.md) removes exact prepared benign test vectors found in any site's trainable pools. Give the number of rows and sites retained and compare both FPR and matched detection on common sites. Feature compression can map distinct events to the same vector. Keep pilot sensitivities separate from study estimates.

## Statistical and release decisions

- Use seeds as paired replications within dataset and scenario. Report outcome counts separately. Avoid treating sites, rounds, flows or reused seeds as independent replications. Describe the average across cells explicitly if used.
- The contrast is reference minus comparator. Negative differences favor FedPatrol for misses and errors. Higher detection is better. Report the realized FPR next to any detection gain. Lower FPR alone does not imply a smaller deviation from target.
- Use the configured 10,000 bootstrap resamples and paired signed-rank tests. Report `nonzero_pairs` after configured rounding alongside the seed count. The smallest attainable two-sided signed-rank probability is $2^{1-n}$ for $n>0$ nonzero pairs. With ten pairs and 26 planned component comparisons, the smallest first-step adjusted probability is 0.05078. With nine pairs it is 0.10156. The development component study therefore cannot reject any contrast at a Holm-adjusted 5% level. Report estimates and uncertainty regardless of sign. Treat a nonsignificant test as inconclusive unless a separate equivalence design supports a stronger claim. Holm adjustment covers planned contrasts within a measure and scenario in each study. It does not cover the entire manuscript. Use paired differences as the main effect and Cliff's delta as a distributional description. Name missed malware as the primary outcome before confirmation.
- No pooling of pilot and study estimates. Check the full plan, every missing count, support, quotas, all gate reports and matching digests. Missing gate output requires investigation. A partial summary or a plot is insufficient evidence of completeness.
- Distinguish previously explored families from genuinely untouched families. Some test families informed past exploration. New random seeds alone cannot justify claims about independently unseen families. Independent temporal or external validation would be needed for stronger transportability claims.
- Freeze scientific settings and method before any separately authorized confirmation. Report negative findings and uncertainty even if the selected approach loses. This plan supports an empirical paper on constrained detection. It does not establish journal acceptance, real-time performance or a universal advantage.
