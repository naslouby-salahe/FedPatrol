# FedPatrol

FedPatrol trains a collaborative IoT malware detector under a fixed inspection quota per site and traffic window. Pursuit ranks flows using the shared model, a local model and distance from known benign traffic. With whole patrol slots, pursuit also favors flows closer to previously inspected malicious examples than to benign examples at the same site. Patrol samples outside the shortlist. Sites exchange model updates and capped cell counts. Raw traffic, individual verdicts, local models and inspection probabilities stay at the site.

When a positive patrol allocation rounds to zero, a randomized exchange preserves a chance of inspection for every flow without spending an extra slot. A zero quota offers no coverage. Site thresholds use benign calibration data and an evaluation-only adjustment from inspected verdicts. The 5% false-positive rate is a target. Matched detection uses evaluation benign scores for comparison only.

## Evidence

At a 5% inspection budget, [PoC 11](docs/pocs/README.md#verdict-memory-replay) compared local verdict memory with the previous ranking across 42 development cases on TON-IoT, N-BaIoT and Gotham. Mean misses fell from 7.35% to 6.84% and Gotham misses from 4.81% to 3.87%. Matched detection rose from 94.60% to 94.87%, with gains on three of seven seed averages. Both audit errors fell. False positives rose from 5.48% to 5.52%. Gains came mainly from the informed-boundary scenario. Camouflage misses increased from 1.06% to 1.10%. These cases selected the method and cannot establish out-of-sample performance.

The seven [archived validation studies](results) contain 6,060 development runs on seeds 31–40. They predate the current hot-cell cap, standalone local model comparison, fractional patrol and verdict memory. Across the three primary datasets and four scenarios, FedPatrol missed 6.13% of novel malware versus 8.81% for LoGo and 6.02% for planned patrol. Matched detection was 95.71%, 95.75% and 95.19%, respectively. Edge-IIoTset is secondary because a single feature nearly separates the classes.

At a 1% inspection budget, the exchange missed more malware than rounding patrol away in seven of eight development cases. It preserved positive sampling probabilities and missed less or the same as always exchanging a slot. These small checks support the sampling property. They do not establish detection superiority. See the [research log](docs/research_log.yaml) and [reproduction instructions](docs/pocs/README.md).

Confirmation seeds 201–230 remain reserved. The original exploratory work used some of the same test families. New seeds alone do not establish independent family generalization.

## Usage

```sh
make doctor
make prepare [DATASET=...]
make experiment [STUDY=...] [DATASET=...] [ATTACK=...] [FAMILIES=...]
make results [FAMILIES=...]
```

The default split is validation. Unfiltered experiments run all studies. Study records live under `outputs/studies/<split>/`. Publication reads those records and `configs/publication/` and replaces only `results/<split>/`. Archived `validation_*` folders remain separate. After a source, data or study change, regenerate affected records before publishing. The comparison CSV includes paired intervals, raw and Holm-adjusted probabilities, effect sizes and seed ranges. Missing runs are reported separately.

## License

MIT, see [LICENSE](LICENSE).
