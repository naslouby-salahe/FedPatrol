# FedPatrol

FedPatrol trains a collaborative IoT malware detector under a fixed inspection quota per site and traffic window. Pursuit ranks flows using the shared model, a local model and distance from known benign traffic. With whole patrol slots, pursuit also favors flows closer to previously inspected malicious examples than to benign examples at the same site. Patrol samples uniformly outside the shortlist. The planned patrol comparator coordinates sampling rates across traffic cells. Sites exchange model updates and capped cell counts. Raw traffic, individual verdicts, local models and inspection probabilities stay at the site.

When a positive patrol allocation rounds to zero, a randomized exchange preserves a chance of inspection for every flow without spending an extra slot. A zero quota offers no coverage. Site thresholds use benign calibration data and an evaluation-only adjustment from inspected verdicts. The 5% false-positive rate is a target. Matched detection uses evaluation benign scores for comparison only.

FedPatrol and planned patrol also flag a previously quiet flow when two conditions hold. Its affinity to local malicious verdicts must exceed the maximum affinity among the site's benign calibration flows. Its nearest benign bootstrap or calibration example must also be more than half as far away as the nearest malicious verdict, after distance smoothing. This check uses the pre-round buffer only when verdict affinity is available for pursuit. It leaves the inspection mask unchanged. Its extra alerts can increase operator workload.

The same two policies can reassign an existing model alert to a highly novel flow in the current window. They preserve memory alerts, model alerts with certain inspection, the alert count and the inspection draw. The ranking uses inclusion probabilities without reading the sampled mask or verdicts.

At deployment, each site evaluates the final and initial shared models. The score moves toward the initial model by a bounded amount that decays with the magnitude of the initial logit. For flows above a low score cutoff, the site also uses distance to its fifth-nearest benign bootstrap example. The score increases with distance up to a fixed limit. Calibration flows and held-out traffic use the same adjustment. It does not change online training.

The audit estimates the false-positive rate from selectively inspected traffic. Compare the original estimator, a version that constrains benign counts to be nonnegative, and a score-assisted version that uses inspected verdicts to correct predictions. Each estimate uses the same inspection decisions.

## Comparison scope

All online methods start with the same scaler, codebook and averaged model trained from site bootstrap data and known malware. The `local_only` comparator updates models locally after this shared initialization. It also omits hot-cell exchange, verdict-based extra alerts and alert reassignment. A difference against it cannot isolate the effect of model aggregation. The `local_updates` component retains cell exchange and alert rules while disabling model aggregation after initialization. The `local_without_sharing` component disables both model aggregation and hot-cell exchange. All four combinations retain shared initialization and the same alert policy. The component comparisons estimate each effect with the other mechanism enabled and disabled. Planned patrol separately measures the effect of coordinated sampling.

The `online_feedback` component applies curved calibration to alerts using previously delivered verdicts while keeping inspection priorities fixed. The shared-model-only variant also removes verdict affinity and shortlist spreading.

## Evaluation

A stream miss is a novel flow that neither raises an alert nor receives a positive inspection verdict. The horizon measure also counts outstanding positive verdicts on quiet flows. During dropout, FedPatrol and planned patrol keep the last available model and can reassign existing alerts from local scores and novelty. Disconnected sites get zero inspection probability and no new verdicts. Swap counts include disconnected windows. Report their misses separately because the inspection audit only covers active sites.

Matched detection uses the largest whole number of benign alerts within the requested rate at each site. A tie crossing the cutoff excludes the entire tied group. For 138 benign examples, the 5% operating point permits six alerts. Report the attained rate alongside recall. Deployment and stream rates use independent operating rules and can exceed the nominal target.

Treat a seed as the paired unit within each dataset and attack. Holm adjustment applies to the planned contrasts within each scenario and measure. Summaries across datasets are descriptive. Attackers can adapt to different models and inspection histories, so paired policies may face different flows even with the same seed.

## Evidence

Validation seeds 31–40 support development. Check coverage and provenance before quoting results. Edge-IIoTset is secondary because one feature nearly separates the classes.

The splits hold out attack labels. In N-BaIoT, both Gafgyt and Mirai appear in every split through different behaviors. Gotham includes Mirai UDP flooding at initialization and Mirai TCP flooding in validation. Report detection of held-out behaviors separately from any claim about unseen malware lineages.

Confirmation seeds 201–230 remain reserved. The original exploratory work used some of the same test families. New seeds alone do not establish independent family generalization.

## Usage

Install Python 3.12 and uv, then run `make setup`. Place or link the raw datasets under `data/raw/` to match the four paths in `configs/study.yaml`. Brackets mark optional arguments.

Choose one EXP from `detection`, `components`, `heterogeneity`, `budgets`, `robustness`, `learners` and `scaling`. For example, `make experiments EXP=detection DATASET=nbaiot ATTACK=camouflage` selects one dataset and scenario across the configured seeds. Other dataset IDs are `ton_iot`, `edge_iiot` and `gotham`. Other attack IDs are `opportunistic`, `boundary` and `informed_boundary`. Reserve `FAMILIES=confirmation` for a frozen protocol.

```sh
make doctor
make data [DATASET=...]
make smoke
make test
make check
make experiments [EXP=...] [DATASET=...] [ATTACK=...] [SEED=...] [FAMILIES=...]
make results [FAMILIES=...]
```

`make smoke` uses temporary synthetic data to test preparation, resuming a study, and exporting a small set of tables and figures. `make test` runs the full test suite. `make check` also runs static and dependency checks.

The default split is validation. Unfiltered experiments run all studies. Add `SEED=31` to select one planned validation seed. The corresponding CLI form is `fedpatrol --seed 31 experiment`. A filtered run preserves other compatible outcomes and rejects stale records. To reproduce a complete split, run `make data`, `make experiments`, then `make results` without filters. Study records live under `outputs/studies/<split>/`. Publication reads those records and `configs/publication/` and replaces only `results/<split>/`. Edits confined to the reporting package, publication catalog or display labels allow regeneration from existing records. Changes to simulation code, scientific settings or data require current records. The comparison CSV includes paired intervals, raw and Holm-adjusted probabilities, effect sizes and seed ranges. Missing runs are reported separately.

## License

Cite the authors in [CITATION.cff](CITATION.cff) and the commit used. MIT, see [LICENSE](LICENSE).
