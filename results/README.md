# FedPatrol evidence

Run `make results` from the repository root. Open `validation/index.html` locally. The index reports study coverage first, links to available figures and numerical tables, and lists unavailable assets. A successful render can still be incomplete. Validation supports development only.

1. Check `study_coverage`, the individual missing-run files, dataset gates and `reproducibility_manifest`. Keep the manifest with any exported assets.
2. Use `primary_endpoints` for orientation. Quote full-precision study summaries and paired comparisons from the same build. Blank entries mean insufficient or unavailable data.
3. Use `figure_points` and `figure_labels` for plotted data, and the per-study runs, families, audits and rounds for independent calculations. The catalog defines drawings and captions.
4. Follow the [manuscript plan](../docs/manuscript/README.md). Never combine development pilots, archived results and current study estimates.

LaTeX tables use `booktabs`. Tables longer than one preview page also use `longtable` and need a single-column layout.

The catalog defines 50 figures and 59 tables. The index lists how many datasets have current gate records. Gate reports missing a source or manifest digest are omitted. When a summary has completed runs but zero measured seeds, the endpoint was unavailable. Use the reported measured count as the denominator.

Generated directories are local and replaceable. The source records live in `outputs/studies/<split>/`. A later authorized confirmation publication belongs in its own directory.

For alert workload use the active and absent counts in each study's audits CSV. The audit numerator and denominator fields are sums of window shares. The additional alert counts are integers. In comparisons, `nonzero_pairs` counts the paired differences that enter the signed-rank test after rounding. The audit projection figure compares the original, projected and score-assisted estimates.

For alert reassignment, count each exchange once using `swapped_alerts`. Subtract displaced from promoted false positives and from promoted novel catches. Add the respective extra-alert counts to obtain the net change from model-only alerts on the same trajectory. The novel counts exclude confirmed flows. Check these identities on matched runs and keep any negative differences.
