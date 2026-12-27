# FedPatrol evidence

Run `make results` from the repository root. Open `validation/index.html` locally. The index reports study coverage first, links to available figures and numerical tables, and lists unavailable assets. A successful render can still be incomplete. Validation supports development only.

1. Check `study_coverage`, the individual missing-run files, dataset gates and `reproducibility_manifest`. Keep the manifest with any exported assets.
2. Use `primary_endpoints` for orientation. Quote full-precision study summaries and paired comparisons from the same build. Blank entries mean insufficient or unavailable data.
3. Use `figure_points` and `figure_labels` for plotted data, and the per-study runs, families, audits and rounds for independent calculations. The catalog defines drawings and captions.
4. In site_operating_points, the maximum site FPR and its gap from the equal-site mean repeat for each site, separately for held-out and online data. Online rates use ratios of summed window shares. Only sites with positive benign mass enter the online summaries. `run_stream_sites` counts them. With zero sites both online summaries read `not measured`. The worst online and held-out sites can differ. Count each run once when summarizing these columns. Never combine development pilots, archived results and current study estimates.

In each rounds CSV, `novel`, `missed` and `inspected_novel` accumulate through the indexed round. The `round_` columns give increments and rates for that round alone. Both rates use that round's novel flow count and read `not measured` when it is zero. Inspection and alerting can overlap. Use the final cumulative counts for run totals. Quota, inspection and alert-change counts already describe individual rounds.

For detection runs with prepared arrays, `site_operating_points` counts benign test vectors matching bootstrap, calibration or stream vectors after scaling. Any-site counts include same-site matches. The unmatched FPR bounds hold the detector and threshold fixed and exclude all any-site matches. They describe possible rates given the aggregate false-positive count, not sampling uncertainty. Bounds read `not measured` without remaining support. Feature collisions alone do not establish repeated events. Other study layouts are outside this diagnostic.

With n benign calibration scores the rank spacing is 1/(n+1). A value of 1 in `target_below_rank_step` means even the smallest positive rank step exceeds the site's target. For flagged rows, the finite threshold falls just above the largest calibration score. The check uses the configured nominal rate when feedback is absent. Exceedances remain possible. A zero flag does not establish false-alarm control under drift or adaptive calibration.

## Paired comparisons

Differences are reference minus comparator on the same seeds. A negative difference favors the reference for missed malware. The detection matrix shows percentage points. Comparison CSVs retain fractional rates and the marginal Cliff's delta, which compares all cross-seed pairs. The table shows the paired mean difference with a pointwise 95% bootstrap interval. Holm correction applies to signed-rank p-values within each study, dataset, attack and measure. The intervals are unadjusted and need not agree with the adjusted test.

With k nonzero pairs, the minimum exact two-sided p-value is min(1, 2^(1-k)). With m planned contrasts and n seeds, even the smallest first Holm step cannot be below min(1, m × 2^(1-n)). The CSV reports both bounds. In ten-seed development runs, neither the 28-contrast component family nor the 50-contrast robustness family can reject at 5%. This says nothing about equivalence.

Each study record carries the exact seed list, methods, scenarios and conditions in its plan. Reporting and resumption both check this plan, the experiment source digest, scientific settings and prepared manifests. Changing only a planned confirmation seed count leaves the validation plan unchanged. A filtered run refuses to overwrite incompatible or unreadable records. Regenerate an incompatible study with `make experiments EXP=<study>` after reviewing the reason for invalidation.

## Selector comparisons

LoGo, KAFAL, CELEST, FedMADS and IFAL denote adaptations to the same binary stream and inspection quota. Comparisons quantify the implemented selectors within this learner and data protocol. They do not reproduce the full training systems or the published scores.

| Selector | Ranking or allocation used here |
| --- | --- |
| LoGo | Group flows by local uncertainty and select uncertain shared predictions within groups. |
| KAFAL | Rank by binary local-to-shared KL divergence plus weighted shared entropy. |
| CELEST | Reserve part of the quota for high shared scores and allocate the remainder by anomaly score. |
| FedMADS | Combine local-to-shared embedding divergence with binary prediction cross-entropy. |
| IFAL | Combine disagreement and shared entropy, then spread selections across local embedding clusters. |

## Rendering

LaTeX tables use `booktabs`. Tables longer than one preview page also use `longtable` and need a single-column layout.

The catalog defines 50 figures and 61 tables. The index lists how many datasets have current gate records. Gate reports missing a source or manifest digest are omitted. When a summary has completed runs but zero measured seeds, the endpoint was unavailable. Use the reported measured count as the denominator.

Generated directories are local and replaceable. The source records live in `outputs/studies/<split>/`. A later authorized confirmation publication belongs in its own directory.

For alert workload use the active and absent counts in each study's audits CSV. The audit numerator and denominator fields are sums of window shares. The additional alert counts are integers. In comparisons, `nonzero_pairs` counts the paired differences that enter the signed-rank test after rounding. The audit projection figure compares the original, projected and score-assisted estimates.

For alert reassignment, count each exchange once using `swapped_alerts`. Subtract displaced from promoted false positives and from promoted novel catches. Add the respective extra-alert counts to obtain the net change from model-only alerts on the same trajectory. The novel counts exclude confirmed flows. Check these identities on matched runs and keep any negative differences.

Two tables under `tables/reproducibility/` summarize the records that are present. Join by study, dataset, attack, setting, level, method and seed. Unswept settings use `none` throughout. In a study-specific CSV the file name supplies the study.

- `operator_workload.csv` pools site counts within each run with inspection evidence. The two per-flow false alarm measures use all flows in their respective populations. Multiply by 1,000 for alarms per thousand flows. Pooled FPR uses only benign flows. Precision uses alerts. Empty denominators are marked `not measured`. Net counts use the same trajectory as the model alert decision.
- `site_operating_points.csv` counts benign support once per site, averages detection equally across families and reports held-out FPR minus stream FPR. Centralized references lack a stream. A large gap warrants a distribution check before interpreting the deployment threshold.

PDF and LaTeX previews show measured summaries and available comparisons. CSV summaries retain the planned cells. Use the missing-run files and coverage table to identify gaps. Signed point differences alone do not establish statistical significance.
