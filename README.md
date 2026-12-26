# FedPatrol

FedPatrol trains a collaborative IoT malware detector under a fixed inspection quota per site and traffic window. Pursuit ranks flows using the shared model, a local model and distance from known benign traffic. With whole patrol slots, pursuit also favors flows closer to previously inspected malicious examples than to benign examples at the same site. Patrol samples outside the shortlist. Sites exchange model updates and capped cell counts. Raw traffic, individual verdicts, local models and inspection probabilities stay at the site.

When a positive patrol allocation rounds to zero, a randomized exchange preserves a chance of inspection for every flow without spending an extra slot. A zero quota offers no coverage. Site thresholds use benign calibration data and an evaluation-only adjustment from inspected verdicts. The 5% false-positive rate is a target. Matched detection uses evaluation benign scores for comparison only.

## Evidence

Use the [publication guide](results/README.md) to locate the current evidence and the [manuscript plan](docs/manuscript/README.md) to map each claim to data. The [development log](docs/research_log.yaml) records the calibration pilot and rejected alternatives. The adjusted site threshold responds twice as strongly to an estimated overshoot. It affects evaluation only.

There is no complete study of this revision yet. Previous numbers, including those for Gotham, belong to earlier versions. Edge-IIoTset is secondary because a single feature nearly separates the classes.

Confirmation seeds 201–230 remain reserved. The original exploratory work used some of the same test families. New seeds alone do not establish independent family generalization.

## Usage

```sh
make doctor
make prepare [DATASET=...]
make experiment [STUDY=...] [DATASET=...] [ATTACK=...] [FAMILIES=...]
make results [FAMILIES=...]
```

The default split is validation. Unfiltered experiments run all studies. Study records live under `outputs/studies/<split>/`. Publication reads those records and `configs/publication/` and replaces only `results/<split>/`. Edits confined to the reporting package, publication catalog or display labels allow regeneration from existing records. Changes to simulation code, scientific settings or data require current records. The comparison CSV includes paired intervals, raw and Holm-adjusted probabilities, effect sizes and seed ranges. Missing runs are reported separately.

## License

MIT, see [LICENSE](LICENSE).
