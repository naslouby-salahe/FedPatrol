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

## Proposed main tables

| ID | Question and evidence | Editorial check |
|---|---|---|
| T1 | Which traffic and families were available? Use `dataset_summary`, `gate_diagnostics`, split roles in the study config and family support from `detection_families`. | Show sites, dimensions, duplicates, leakage checks and known, validation and test counts. Keep Edge-IIoTset secondary because the MQTT indicator nearly separates classes. |
| T2 | Who receives which information and budget? Use `experimental_settings`, baseline settings and `detection_runs`. | Give supervision, sharing, inspection access and update rules for each method. Separate full inspection, static and centralized references from quota-matched competitors. Conformal deferral targets an expected budget and can overspend in individual windows. Report its violations separately. Label adaptations and verify original citations. |
| T3 | How often is malware missed? Use `primary_endpoints`, then `detection_summary` for precision and intervals. | Show all 12 primary dataset by attack cells. Include FedPatrol, LoGo, planned patrol and local only. Give matched detection alongside achieved FPR. Include all methods in S1. |
| T4 | Where is the gain reliable? Use `detection_comparisons` for FedPatrol against LoGo, planned patrol, local only, random and local patrol. | Report mean paired differences in percentage points, 95% intervals, adjusted probabilities and direction. Include both audit errors, the projected alternative, site and matched detection. |
| T5 | Which components matter? Use `components_summary` and `components_comparisons`. | Separate memory, discount, coordination, local opinion, learner, patrol and threshold effects. Include symmetric feedback and fixed calibration. Show regressions by scenario. |
| T6 | What does deployment cost? Use `budgets_runs`, `budgets_rounds`, `scaling_summary` and `robustness_comparisons`. | Report largest violation, unsupported share, delay, undiscovered fraction and model versus coordination KiB. Distinguish simulated traffic from measured runtime. |

## Proposed main figures

| ID | Panels from the publication catalog | Reading order |
|---|---|---|
| F1 | `system_overview`, `inspection_pipeline`, `calibration_mechanism` | Trace one round, local versus shared state and evaluation-only feedback. |
| F2 | `missed_malware_overview`, `paired_missed_malware`, `round_misses` | Show absolute risk, paired effects and how misses accumulate. Exclude rounds without a novel denominator. |
| F3 | `operating_fpr`, `matched_detection_overview`, `paired_matched_detection`, `detection_tradeoff` | Separate improved ranking from a more permissive alarm threshold. |
| F4 | `risk_audit_error`, `audit_projection`, `budget_compliance` | Show both original audit errors, the projected sensitivity check and inspection cost. |
| F5 | `ablation_paired_deltas`, `budget_curves`, `budget_matched_detection` | Identify mechanism and operating range. Show the 1% budget even if performance deteriorates. |
| F6 | `verdict_delay_and_noise`, `byzantine_robustness`, `communication_and_delay` | Locate failure conditions and communication costs. |

## Supplement and reviewer checks

Each study exports runs, missing combinations, summaries, comparisons, family counts and round counts when records exist. Use the split index for exact filenames. Data tables include diagnostics beyond those selected for typesetting.

| ID | Comparisons and figures |
|---|---|
| S1 | All 19 detection methods, all four scenarios and Edge-IIoTset separately. Include local and random patrol, cell coverage, KAFAL, CELEST, FedMADS, IFAL, novelty sampling, conformal deferral and score baselines. Show `site_threshold_detection`, `paired_novel_detection`, `matched_at_one_percent`, `known_family_detection`, `precision_recall_area` and ranking quality. |
| S2 | Show `seed_distributions`, `seed_ecdf`, `win_loss_matrix`, `weakest_family`, `exposure_split`, `undiscovered_families` and `evasion_detection`. Report site-family denominators and actual versus matched positive counts. Count repeated benign support once per site and run. Exposure denotes scheduled campaign membership for a site and family. The weakest-family statistic averages the minimum matched family detection rate at each site. |
| S3 | Report every component variant, `ablation_missed_malware`, `ablation_detection_fpr` and `learner_comparison`. The learner study covers TON-IoT and Gotham in three scenarios. |
| S4 | Show `mixed_budgets`, both budget audit curves and `heterogeneity_curves`. Compare 1%, 2%, 3%, 5% and 10% budgets. Concentration varies on TON-IoT only. |
| S5 | Show `byzantine_quorum`, `robustness_wrong_verdicts`, `robustness_verdict_delay`, `bursts_and_dropout` and `robustness_fpr_control`. These stress tests use camouflage. Avoid extrapolation to other scenarios. |
| S6 | Report `scaling_curves` at 8, 12, 40 and 65 Gotham sites. For hardware claims measure repeated uncached runs under identical worker and thread limits. Record hardware, package versions, peak memory and elapsed time separately. Cached operation logs cannot establish per-method speedups. |
| S7 | Archive `dataset_overview`, `gate_diagnostics`, `study_coverage`, `reproducibility_manifest`, `figure_points`, `figure_labels` and the catalog. Range tags contain lower and upper endpoints. Tradeoff tags identify the method. Round indices start at zero in CSV and one on plots. Difference consecutive cumulative counts to recover increments. During dropout, novel outcomes include all sites. Eligible and unsupported flow counts cover participating sites. Absent flows are separate. |

## Statistical and release decisions

- Use seeds as paired replications within dataset and scenario. Report outcome counts separately. Avoid treating sites, rounds, flows or reused seeds as independent replications. Describe the average across cells explicitly if used.
- The contrast is reference minus comparator. Negative differences favor FedPatrol for misses and errors. Higher detection is better. Report the realized FPR next to any detection gain. Lower FPR alone does not imply a smaller deviation from target.
- Use the configured 10,000 bootstrap resamples and paired signed-rank tests. Holm adjustment covers planned contrasts within a measure and scenario in each study. It does not cover the entire manuscript. Use paired differences as the main effect and Cliff's delta as a distributional description. Name missed malware as the primary outcome before confirmation.
- No pooling of pilot and study estimates. Check the full plan, every missing count, support, quotas, all gate reports and matching digests. Missing gate output requires investigation. A partial summary or a plot is insufficient evidence of completeness.
- Distinguish previously explored families from genuinely untouched families. Some test families informed past exploration. New random seeds alone cannot justify claims about independently unseen families. Independent temporal or external validation would be needed for stronger transportability claims.
- Freeze scientific settings and method before any separately authorized confirmation. Report negative findings and uncertainty even if the selected approach loses. This plan supports an empirical paper on constrained detection. It does not establish journal acceptance, real-time performance or a universal advantage.
