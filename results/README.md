# FedPatrol evidence

Run `make results` from the repository root. Open `validation/index.html` locally. The index reports study coverage first, links to available figures and numerical tables, and lists unavailable assets. A successful render can still be incomplete. Validation supports development only.

1. Check `study_coverage`, the individual missing-run files, dataset gates and `reproducibility_manifest`. Keep the manifest with any exported assets.
2. Use `primary_endpoints` for orientation. Quote full-precision study summaries and paired comparisons from the same build. Blank entries mean insufficient or unavailable data.
3. Use `figure_points` and `figure_labels` for plotted data, and the per-study runs, families and rounds for independent calculations. The catalog defines drawings and captions.
4. Follow the [manuscript plan](../docs/manuscript/README.md). Never combine development pilots, archived results and current study estimates.

LaTeX tables use `booktabs`. Tables longer than one preview page also use `longtable` and need a single-column layout.

Generated directories are local and replaceable. The source records live in `outputs/studies/<split>/`. A later authorized confirmation publication belongs in its own directory.
