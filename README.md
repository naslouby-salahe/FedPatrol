# FedPatrol

FedPatrol trains a malware detector across IoT sites under exact per-window Stage-2 inspection quotas. Each site spends most of its budget on suspicious flows using a unified priority-clustered pursuit rule (combining the shared model, a local model kept strictly at the site, and local-manifold novelty distance) and the remaining share on a uniform same-rate patrol with a positive inclusion floor. For evaluation operating points, each site adjusts its split-conformal false-positive target using an eval-only, unclipped pooled complementary Horvitz–Thompson ratio-of-means estimator. Raw traffic, labels, local models, and propensities stay at the site.

## Status

The consolidated framework, faithful exact-budget baselines (`LoGo`, `KAFAL`, `CELEST`, `FedMADS`, `IFAL`, `planned_patrol`, `local_patrol`, `random_patrol`, `cell_coverage`, `novelty_sampling`, `conformal_deferral`, `score_and_random`, `score_ranking`, and zero-traffic standalone `local_only`), attacks (including aligned local-threshold `informed_boundary`), single-Byzantine-delayed hot-cell quorum (`site_cap_1_min_2`), exposure and operational risk-audit metrics (`attacked_site_detection`, `unexposed_peer_detection`, `fpr_audit_error`, `quiet_audit_error`), studies, and reporting are implemented and verified (`1,155` tests passing, `98.24%` branch coverage, all 10 quality gates green).

All seven validation studies (`detection`, `components`, `robustness`, `budgets`, `heterogeneity`, `learners`, `scaling`) have been run on fresh development seeds `31–40` (`6,060` runs total, `0` missing runs, `0.0000` maximum budget violation across all exact-budget methods), with Priority 1 additions (`poc_07` `site_cap_1_min_2` and `poc_08` risk auditing / `local_only` exposure split) verified on dev seeds `4–10` and `fedpatrol doctor` passing (including DuckDB `RLIMIT_DATA` worker memory clamping). Their published tables are in [`results/`](results) under `validation_*`. Untouched confirmation seeds `201–230` with test families have **not** been run.

Design decisions, proof-of-concept history (`docs/pocs/`), verified fresh-seed results, limitations, and rejected approaches are recorded in [`docs/research_log.yaml`](docs/research_log.yaml).

## Usage

```sh
make doctor
make prepare [DATASET=...]
make experiment [STUDY=...] [DATASET=...] [ATTACK=...] [FAMILIES=...]
make results [FAMILIES=...]
```

`make experiment` writes study outputs to `outputs/studies/`. `make results` reads `outputs/` and the declarative definitions in `configs/publication/` to build figures and tables atomically in `results/`.

## License

MIT, see [`LICENSE`](LICENSE).
