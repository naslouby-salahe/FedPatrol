import math
import sys
from collections import defaultdict
from collections.abc import (
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from functools import cache
from operator import itemgetter
from typing import Self

import numpy as np
from pydantic import model_validator

from fedpatrol.config import study_config
from fedpatrol.learning import (
    conformal_threshold,
    just_above,
)
from fedpatrol.runtime.logs import (
    stage,
    step,
)
from fedpatrol.types import (
    Attack,
    ComparisonDirection,
    ComparisonRule,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    DetectionThreshold,
    EffectSize,
    FalsePositiveRate,
    FamilyName,
    FamilySplit,
    FlowCount,
    FrozenRecord,
    InvalidValueError,
    ItemCount,
    Kibibytes,
    Measure,
    Measurement,
    MeasureVector,
    Method,
    MissedShareEstimate,
    Probability,
    ResampleCount,
    ResampleWeights,
    RoundDelay,
    RoundIndex,
    ScoreVector,
    Seed,
    Setting,
    Share,
    SiteIndex,
    StudyName,
)


class FamilyEvidence(FrozenRecord):
    site: SiteIndex
    family: FamilyName
    benign_count: FlowCount
    novel_count: FlowCount
    false_positives: FlowCount
    matched_false_positives: FlowCount
    detected: FlowCount
    matched: FlowCount
    target_rate: FalsePositiveRate | None
    exposed: Share | None
    strict_matched_false_positives: FlowCount
    strict_matched: FlowCount
    matched_benign_ties: FlowCount
    strict_matched_benign_ties: FlowCount
    known_count: FlowCount
    known_matched: FlowCount
    evader_count: FlowCount | None
    evader_matched: FlowCount | None


class RoundEvidence(FrozenRecord):
    index: RoundIndex
    novel: FlowCount
    missed: FlowCount
    inspected_novel: FlowCount
    inspected: FlowCount
    quota: FlowCount
    eligible: FlowCount
    unsupported: FlowCount
    absent: FlowCount
    extra_alerts: FlowCount
    extra_false_positives: FlowCount
    extra_novel_caught: FlowCount
    swapped_alerts: FlowCount
    promoted_false_positives: FlowCount
    displaced_false_positives: FlowCount
    promoted_novel_caught: FlowCount
    displaced_novel_caught: FlowCount


class DetectionQuality(FrozenRecord):
    families: tuple[FamilyEvidence, ...]
    false_positive_rate: Share
    fixed_false_positive_rate: Share
    fixed_novel_detection: Share
    strict_false_positive_rate: Share
    novel_detection: Share
    strict_novel_detection: Share
    matched_detection: Share
    strict_matched_detection: Share
    weakest_family_detection: Share
    ranking_quality: Share
    precision_quality: Share
    known_detection: Share
    evader_detection: Share | None
    pooled_matched_detection: Share
    attacked_site_detection: Share | None
    unexposed_peer_detection: Share | None


class AuditEvidence(FrozenRecord):
    site: SiteIndex
    site_rounds: ItemCount
    eligible: FlowCount
    unsupported: FlowCount
    ht_numerator: Measurement
    ht_denominator: Measurement
    projected_numerator: Measurement
    projected_denominator: Measurement
    assisted_numerator: Measurement
    assisted_denominator: Measurement
    false_alerts: Measurement
    true_benign: Measurement
    quiet_estimated: Measurement
    quiet_actual: Measurement
    quiet_absolute_error: Measurement
    active_benign: FlowCount
    active_alerts: FlowCount
    active_false_positives: FlowCount
    active_novel: FlowCount
    active_missed: FlowCount
    extra_alerts: FlowCount
    extra_false_positives: FlowCount
    extra_novel_caught: FlowCount
    swapped_alerts: FlowCount
    promoted_false_positives: FlowCount
    displaced_false_positives: FlowCount
    promoted_novel_caught: FlowCount
    displaced_novel_caught: FlowCount
    absent_flows: FlowCount
    absent_benign: FlowCount
    absent_alerts: FlowCount
    absent_false_positives: FlowCount
    absent_novel: FlowCount
    absent_missed: FlowCount


class InspectionQuality(FrozenRecord):
    audits: tuple[AuditEvidence, ...]
    rounds: tuple[RoundEvidence, ...]
    novel_flows: FlowCount
    horizon_missed_malware: Share
    stream_false_positive_rate: Share | None
    missed_malware: Share
    inspected_malware: Share
    discovery_delay: RoundDelay
    undiscovered_families: Share
    mean_inspected_share: Share
    mean_budget_violation: Share
    largest_budget_violation: Share
    fpr_audit_error: Share
    projected_fpr_audit_error: Share
    assisted_fpr_audit_error: Share
    quiet_audit_error: MissedShareEstimate
    coordination_kibibytes: Kibibytes
    model_kibibytes: Kibibytes


class RunCondition(FrozenRecord):
    setting: Setting
    level: Measurement | None

    @model_validator(mode="after")
    def only_swept_settings_have_a_level(self) -> Self:
        is_swept = self.setting in {
            Setting.CONCENTRATION,
            Setting.BUDGET,
            Setting.VERDICT_DELAY,
            Setting.WRONG_VERDICTS,
            Setting.DISHONEST_SITES,
            Setting.SITE_COUNT,
        }
        if is_swept == (self.level is None):
            raise ValueError(f"{self.setting} cannot have the level {self.level}")
        return self


class RunOutcome(FrozenRecord):
    dataset: Dataset
    method: Method
    attack: Attack
    condition: RunCondition
    families: FamilySplit
    seed: Seed
    detection: DetectionQuality
    inspection: InspectionQuality | None


@dataclass(frozen=True, slots=True)
class SiteScores:
    threshold_scores: ScoreVector
    test_scores: ScoreVector
    family_scores: Mapping[FamilyName, ScoreVector]
    known_scores: ScoreVector
    evader_scores: Mapping[FamilyName, ScoreVector]
    target_rate: FalsePositiveRate | None
    exposed_families: frozenset[FamilyName] | None


@dataclass(frozen=True, slots=True)
class _RankingQuality:
    ranking: Share
    precision: Share


def _alert_share(scores: ScoreVector, threshold: DetectionThreshold) -> Share:
    return Share(np.mean(scores >= threshold))


def _matched_threshold(test_scores: ScoreVector, rate: FalsePositiveRate) -> DetectionThreshold:
    count = len(test_scores)
    allowed = math.floor(rate * count)
    if allowed == count:
        return DetectionThreshold(-sys.float_info.max)
    index = count - allowed - 1
    below = np.partition(test_scores, index)[: index + 1]
    return just_above(DetectionThreshold(np.max(below)))


def _family_detection(
    families: Mapping[FamilyName, ScoreVector], threshold: DetectionThreshold
) -> MeasureVector:
    return np.array([_alert_share(scores, threshold) for scores in families.values()])


def _average(shares: Iterable[Share | np.float64]) -> Share:
    return Share(np.mean(np.array(list(shares))))


def _family_ranking(sorted_benign: ScoreVector, malicious: ScoreVector) -> _RankingQuality:
    levels, counts = np.unique(malicious, return_counts=True)
    below = sorted_benign.searchsorted(levels)
    through = sorted_benign.searchsorted(levels, side="right")
    positives = np.cumsum(counts[::-1])[::-1]
    precision = positives / (positives + len(sorted_benign) - below)
    return _RankingQuality(
        ranking=Share(np.average((below + through) / (2 * len(sorted_benign)), weights=counts)),
        precision=Share(np.average(precision, weights=counts)),
    )


def _site_rankings(site: SiteScores) -> list[_RankingQuality]:
    benign = np.sort(site.test_scores)
    return [_family_ranking(benign, scores) for scores in site.family_scores.values()]


def _pooled_matched_detection(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> Share:
    threshold = _matched_threshold(np.concatenate([site.test_scores for site in sites]), rate)
    families = sorted({family for site in sites for family in site.family_scores})
    pooled = {
        family: np.concatenate(
            [site.family_scores[family] for site in sites if family in site.family_scores]
        )
        for family in families
    }
    return _average(_family_detection(pooled, threshold))


def _require_scores(sites: Sequence[SiteScores]) -> None:
    if not sites:
        raise InvalidValueError("Detection cannot be measured without sites")
    for site in sites:
        needed = (site.test_scores, site.known_scores, *site.family_scores.values())
        if not all(
            np.isfinite(scores).all()
            for scores in (*needed, site.threshold_scores, *site.evader_scores.values())
        ):
            raise InvalidValueError("Detection requires finite scores")
        if not site.family_scores or not all(map(len, (*needed, *site.evader_scores.values()))):
            raise InvalidValueError("Every site needs test, known and novel family scores")


@dataclass(frozen=True, slots=True)
class _SiteAlerts:
    sites: tuple[SiteScores, ...]
    thresholds: tuple[DetectionThreshold, ...]

    @property
    def false_positives(self) -> Share:
        return _average(
            _alert_share(site.test_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        )

    @property
    def known_detection(self) -> Share:
        return _average(
            _alert_share(site.known_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        )

    @property
    def novel_by_site(self) -> list[MeasureVector]:
        return [
            _family_detection(site.family_scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
        ]

    @property
    def novel_detection(self) -> Share:
        return _average(shares.mean() for shares in self.novel_by_site)

    @property
    def evader_detection(self) -> Share | None:
        evaders = [
            _family_detection(site.evader_scores, threshold).mean()
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.evader_scores
        ]
        return _average(evaders) if evaders else None

    @property
    def attacked_detection(self) -> Share | None:
        values = [
            _alert_share(scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.exposed_families is not None
            for family, scores in site.family_scores.items()
            if family in site.exposed_families
        ]
        return _average(values) if values else None

    @property
    def unexposed_detection(self) -> Share | None:
        values = [
            _alert_share(scores, threshold)
            for site, threshold in zip(self.sites, self.thresholds, strict=True)
            if site.exposed_families is not None
            for family, scores in site.family_scores.items()
            if family not in site.exposed_families
        ]
        return _average(values) if values else None


def _at_own_thresholds(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> _SiteAlerts:
    thresholds = (conformal_threshold(site.threshold_scores, rate) for site in sites)
    return _SiteAlerts(tuple(sites), tuple(thresholds))


def _at_calibrated_thresholds(
    sites: Sequence[SiteScores], fallback: FalsePositiveRate
) -> _SiteAlerts:
    thresholds = (
        conformal_threshold(
            site.threshold_scores, fallback if site.target_rate is None else site.target_rate
        )
        for site in sites
    )
    return _SiteAlerts(tuple(sites), tuple(thresholds))


def _at_matched_thresholds(sites: Sequence[SiteScores], rate: FalsePositiveRate) -> _SiteAlerts:
    thresholds = (_matched_threshold(site.test_scores, rate) for site in sites)
    return _SiteAlerts(tuple(sites), tuple(thresholds))


def _benign_ties(scores: ScoreVector, threshold: DetectionThreshold) -> FlowCount:
    quantile = math.nextafter(threshold, -math.inf)
    return FlowCount(np.count_nonzero(np.equal(scores, quantile)).item())


def _family_evidence(
    own: _SiteAlerts, matched: _SiteAlerts, strict: _SiteAlerts
) -> tuple[FamilyEvidence, ...]:
    rows: list[FamilyEvidence] = []
    for index, site in enumerate(own.sites):
        threshold = own.thresholds[index]
        cutoff = matched.thresholds[index]
        exposed = site.exposed_families
        strict_cutoff = strict.thresholds[index]
        ties = _benign_ties(site.test_scores, cutoff)
        strict_ties = _benign_ties(site.test_scores, strict_cutoff)
        known = FlowCount(np.count_nonzero(site.known_scores >= cutoff).item())
        strict_false_positives = FlowCount(
            np.count_nonzero(site.test_scores >= strict_cutoff).item()
        )
        for family, scores in site.family_scores.items():
            evaders = site.evader_scores.get(family)
            rows.append(
                FamilyEvidence(
                    site=SiteIndex(index),
                    family=family,
                    benign_count=FlowCount(len(site.test_scores)),
                    novel_count=FlowCount(len(scores)),
                    false_positives=FlowCount(
                        np.count_nonzero(site.test_scores >= threshold).item()
                    ),
                    matched_false_positives=FlowCount(
                        np.count_nonzero(site.test_scores >= cutoff).item()
                    ),
                    detected=FlowCount(np.count_nonzero(scores >= threshold).item()),
                    matched=FlowCount(np.count_nonzero(scores >= cutoff).item()),
                    target_rate=site.target_rate,
                    exposed=None if exposed is None else Share(1 if family in exposed else 0),
                    strict_matched_false_positives=strict_false_positives,
                    strict_matched=FlowCount(np.count_nonzero(scores >= strict_cutoff).item()),
                    matched_benign_ties=ties,
                    strict_matched_benign_ties=strict_ties,
                    known_count=FlowCount(len(site.known_scores)),
                    known_matched=known,
                    evader_count=None if evaders is None else FlowCount(len(evaders)),
                    evader_matched=None
                    if evaders is None
                    else FlowCount(np.count_nonzero(evaders >= cutoff).item()),
                )
            )
    return tuple(rows)


@step
def measure_detection(sites: Sequence[SiteScores]) -> DetectionQuality:
    _require_scores(sites)
    rates = study_config().detection
    usual, strict = rates.false_positive_rate, rates.strict_false_positive_rate
    own = _at_calibrated_thresholds(sites, usual)
    fixed = _at_own_thresholds(sites, usual)
    own_strict = _at_own_thresholds(sites, strict)
    matched = _at_matched_thresholds(sites, usual)
    strict_matched = _at_matched_thresholds(sites, strict)
    rankings = [_site_rankings(site) for site in sites]
    return DetectionQuality(
        families=_family_evidence(own, matched, strict_matched),
        false_positive_rate=own.false_positives,
        fixed_false_positive_rate=fixed.false_positives,
        fixed_novel_detection=fixed.novel_detection,
        strict_false_positive_rate=own_strict.false_positives,
        novel_detection=own.novel_detection,
        strict_novel_detection=own_strict.novel_detection,
        matched_detection=matched.novel_detection,
        strict_matched_detection=strict_matched.novel_detection,
        weakest_family_detection=_average(shares.min() for shares in matched.novel_by_site),
        ranking_quality=_average(_average(each.ranking for each in site) for site in rankings),
        precision_quality=_average(_average(each.precision for each in site) for site in rankings),
        known_detection=matched.known_detection,
        evader_detection=matched.evader_detection,
        pooled_matched_detection=_pooled_matched_detection(sites, usual),
        attacked_site_detection=matched.attacked_detection,
        unexposed_peer_detection=matched.unexposed_detection,
    )


class Scenario(FrozenRecord):
    dataset: Dataset
    attack: Attack


class Treatment(FrozenRecord):
    method: Method
    condition: RunCondition


class Contrast(FrozenRecord):
    scenario: Scenario
    reference: Treatment
    comparator: Treatment


class StudyPlan(FrozenRecord):
    name: StudyName
    datasets: tuple[Dataset, ...]
    attacks: tuple[Attack, ...]
    conditions: tuple[RunCondition, ...]
    methods: tuple[Method, ...]
    families: FamilySplit
    seeds: tuple[Seed, ...]
    reference: Method
    comparison: ComparisonRule

    @model_validator(mode="after")
    def nothing_is_planned_twice(self) -> Self:
        for planned in (self.scenarios, self.treatments, self.seeds):
            if len(set(planned)) != len(planned):
                raise ConfigurationError(f"The {self.name} study plans the same runs twice")
        return self

    @model_validator(mode="after")
    def the_comparison_can_be_made(self) -> Self:
        if self.reference not in self.methods:
            raise ConfigurationError(f"The {self.name} study does not run {self.reference}")
        match self.comparison:
            case ComparisonRule.METHODS:
                patrols = {Method.LOCAL_PATROL, Method.RANDOM_PATROL}
                absent = patrols - set(self.methods)
                if absent and self.compared_pairs:
                    raise ConfigurationError(f"Every comparison must include {sorted(absent)}")
            case ComparisonRule.VARIANTS:
                if Setting.UNCHANGED not in {item.setting for item in self.conditions}:
                    raise ConfigurationError(f"The {self.name} study lacks the unchanged method")
        return self

    @property
    def scenarios(self) -> tuple[Scenario, ...]:
        return tuple(
            Scenario(dataset=dataset, attack=attack)
            for dataset in self.datasets
            for attack in self.attacks
        )

    @property
    def treatments(self) -> tuple[Treatment, ...]:
        return tuple(
            Treatment(method=method, condition=condition)
            for condition in self.conditions
            for method in self.methods
        )

    @property
    def compared_pairs(self) -> tuple[tuple[Treatment, Treatment], ...]:
        match self.comparison:
            case ComparisonRule.METHODS:
                return tuple(
                    (
                        Treatment(method=self.reference, condition=condition),
                        Treatment(method=method, condition=condition),
                    )
                    for condition in self.conditions
                    for method in study_config().statistics.comparators
                    if method in self.methods and method is not self.reference
                )
            case ComparisonRule.VARIANTS:
                nothing = RunCondition(setting=Setting.UNCHANGED, level=None)
                unchanged = Treatment(method=self.reference, condition=nothing)
                variants = tuple(
                    Treatment(method=self.reference, condition=condition)
                    for condition in self.conditions
                    if condition != nothing
                )
                main = tuple((unchanged, variant) for variant in variants)
                conditional = tuple(
                    (single, combined)
                    for combined in variants
                    if combined.condition.setting is Setting.LOCAL_WITHOUT_SHARING
                    for single in variants
                    if single.condition.setting in {Setting.LOCAL_UPDATES, Setting.NO_SHARING}
                )
                return main + conditional

    @property
    def contrasts(self) -> tuple[Contrast, ...]:
        return tuple(
            Contrast(scenario=scenario, reference=reference, comparator=comparator)
            for scenario in self.scenarios
            for reference, comparator in self.compared_pairs
        )


class Interval(FrozenRecord):
    lower: Measurement
    upper: Measurement


class MeasureSummary(FrozenRecord):
    scenario: Scenario
    treatment: Treatment
    measure: Measure
    seeds: tuple[Seed, ...]
    mean: Measurement | None
    deviation: Measurement | None
    interval: Interval | None


class PairedComparison(FrozenRecord):
    contrast: Contrast
    family_size: ItemCount
    nonzero_pairs: ItemCount
    measure: Measure
    seeds: tuple[Seed, ...]
    reference_mean: Measurement
    comparator_mean: Measurement
    difference: Measurement
    interval: Interval
    p_value: Probability
    adjusted_p_value: Probability
    cliffs_delta: EffectSize
    direction: ComparisonDirection


@dataclass(frozen=True, slots=True)
class _Pairs:
    contrast: Contrast
    reference: MeasureVector
    comparator: MeasureVector

    @property
    def differences(self) -> MeasureVector:
        return self.reference - self.comparator


def measured(outcome: RunOutcome) -> dict[Measure, Measurement | None]:
    detection, inspection = outcome.detection, outcome.inspection
    found = {
        Measure.FALSE_POSITIVE_RATE: detection.false_positive_rate,
        Measure.FIXED_FALSE_POSITIVE_RATE: detection.fixed_false_positive_rate,
        Measure.FIXED_NOVEL_DETECTION: detection.fixed_novel_detection,
        Measure.STRICT_FALSE_POSITIVE_RATE: detection.strict_false_positive_rate,
        Measure.NOVEL_DETECTION: detection.novel_detection,
        Measure.STRICT_NOVEL_DETECTION: detection.strict_novel_detection,
        Measure.MATCHED_DETECTION: detection.matched_detection,
        Measure.STRICT_MATCHED_DETECTION: detection.strict_matched_detection,
        Measure.WEAKEST_FAMILY_DETECTION: detection.weakest_family_detection,
        Measure.RANKING_QUALITY: detection.ranking_quality,
        Measure.PRECISION_QUALITY: detection.precision_quality,
        Measure.KNOWN_DETECTION: detection.known_detection,
        Measure.EVADER_DETECTION: detection.evader_detection,
        Measure.POOLED_MATCHED_DETECTION: detection.pooled_matched_detection,
        Measure.ATTACKED_SITE_DETECTION: detection.attacked_site_detection,
        Measure.UNEXPOSED_PEER_DETECTION: detection.unexposed_peer_detection,
    }
    if inspection is not None:
        found |= {
            Measure.NOVEL_FLOWS: inspection.novel_flows,
            Measure.MISSED_MALWARE: inspection.missed_malware,
            Measure.STREAM_FALSE_POSITIVE_RATE: inspection.stream_false_positive_rate,
            Measure.HORIZON_MISSED_MALWARE: inspection.horizon_missed_malware,
            Measure.INSPECTED_MALWARE: inspection.inspected_malware,
            Measure.DISCOVERY_DELAY: inspection.discovery_delay,
            Measure.UNDISCOVERED_FAMILIES: inspection.undiscovered_families,
            Measure.MEAN_INSPECTED_SHARE: inspection.mean_inspected_share,
            Measure.MEAN_BUDGET_VIOLATION: inspection.mean_budget_violation,
            Measure.LARGEST_BUDGET_VIOLATION: inspection.largest_budget_violation,
            Measure.FPR_AUDIT_ERROR: inspection.fpr_audit_error,
            Measure.PROJECTED_FPR_AUDIT_ERROR: inspection.projected_fpr_audit_error,
            Measure.ASSISTED_FPR_AUDIT_ERROR: inspection.assisted_fpr_audit_error,
            Measure.QUIET_AUDIT_ERROR: inspection.quiet_audit_error,
            Measure.COORDINATION_KIBIBYTES: inspection.coordination_kibibytes,
            Measure.MODEL_KIBIBYTES: inspection.model_kibibytes,
        }
    values = {measure: found.get(measure) for measure in Measure}
    return {
        measure: None if value is None else Measurement(value) for measure, value in values.items()
    }


def runs_by_scenario(
    outcomes: Sequence[RunOutcome],
) -> dict[Scenario, dict[Treatment, dict[Seed, RunOutcome]]]:
    splits = {outcome.families for outcome in outcomes}
    if len(splits) > 1:
        raise DataIntegrityError("Development and confirmation runs cannot be combined")
    runs: dict[Scenario, dict[Treatment, dict[Seed, RunOutcome]]] = {}
    for outcome in outcomes:
        scenario = Scenario(dataset=outcome.dataset, attack=outcome.attack)
        treatment = Treatment(method=outcome.method, condition=outcome.condition)
        seeds = runs.setdefault(scenario, defaultdict(dict))[treatment]
        if outcome.seed in seeds:
            raise DataIntegrityError(
                f"{treatment} has two runs for {scenario} with seed {outcome.seed}"
            )
        seeds[outcome.seed] = outcome
    return runs


@cache
def _resample_weights(size: ItemCount, resamples: ResampleCount, seed: Seed) -> ResampleWeights:
    generator = np.random.default_rng(seed)
    return generator.multinomial(size, np.full(size, 1 / size), size=resamples) / size


def bootstrap_interval(values: MeasureVector) -> Interval:
    if np.ptp(values) == 0:
        value = Measurement(np.min(values))
        return Interval(lower=value, upper=value)
    settings = study_config().statistics
    weights = _resample_weights(
        ItemCount(values.size), settings.resamples, settings.resampling_seed
    )
    tail = (1 - settings.confidence) / 2
    means = weights @ values
    lower, upper = map(float, np.quantile(means, [tail, 1 - tail]))
    return Interval(lower=Measurement(lower), upper=Measurement(upper))


def _summary(
    scenario: Scenario,
    treatment: Treatment,
    measure: Measure,
    runs: Mapping[Seed, Mapping[Measure, Measurement | None]],
) -> MeasureSummary:
    seeds = tuple(sorted(runs))
    found = [runs[seed][measure] for seed in seeds]
    values = np.array([value for value in found if value is not None], dtype=np.float64)
    if values.size not in {0, len(seeds)}:
        raise DataIntegrityError(f"{treatment} has {measure} for only some seeds of {scenario}")
    repeated = values.size > 1
    return MeasureSummary(
        scenario=scenario,
        treatment=treatment,
        measure=measure,
        seeds=seeds,
        mean=Measurement(np.mean(values)) if values.size else None,
        deviation=Measurement(np.std(values, ddof=1)) if repeated else None,
        interval=bootstrap_interval(values) if repeated else None,
    )


@stage
def summarize(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> tuple[MeasureSummary, ...]:
    if any(outcome.families is not plan.families for outcome in outcomes):
        raise DataIntegrityError(f"The {plan.name} study uses only {plan.families} runs")
    runs = runs_by_scenario(outcomes)
    return tuple(
        _summary(scenario, treatment, measure, readings)
        for scenario in plan.scenarios
        for treatment in plan.treatments
        for readings in [
            {seed: measured(run) for seed, run in runs.get(scenario, {}).get(treatment, {}).items()}
        ]
        for measure in Measure
    )


def _ranked_differences(differences: MeasureVector) -> MeasureVector:
    rounded = np.round(differences, study_config().statistics.tie_decimals)
    return rounded[rounded != 0]


def signed_rank_probability(differences: MeasureVector) -> Probability:
    changed = _ranked_differences(differences)
    if not changed.size:
        return Probability(1)
    absolute = np.abs(changed)
    ordered = np.sort(absolute)
    ranks = ordered.searchsorted(absolute) + ordered.searchsorted(absolute, side="right") + 1
    tail = min(ranks[changed > 0].sum(), ranks[changed < 0].sum())
    mass = np.zeros(tail + 1, dtype=np.float64)
    mass[0] = 1
    for rank in map(int, ranks):
        mass[rank:] += mass[:-rank]
        mass /= 2
    return Probability(min(1, 2 * mass.sum()))


def holm_adjusted(
    probabilities: Sequence[Probability], family_size: ItemCount
) -> tuple[Probability, ...]:
    if len(probabilities) > family_size:
        raise DataIntegrityError(f"{len(probabilities)} tests exceed a family of {family_size}")
    adjusted: dict[ItemCount, Probability] = {}
    largest = Probability(0)
    ranked = sorted(enumerate(probabilities), key=itemgetter(1))
    for rank, (position, probability) in enumerate(ranked):
        scaled = min(1, probability * (family_size - rank))
        largest = max(largest, Probability(scaled))
        adjusted[ItemCount(position)] = largest
    return tuple(adjusted[position] for position in sorted(adjusted))


def cliffs_delta(reference: MeasureVector, comparator: MeasureVector) -> EffectSize:
    return EffectSize(np.mean(np.sign(reference[:, None] - comparator[None, :])))


def is_lower_better(measure: Measure) -> bool:
    return measure not in {
        Measure.NOVEL_DETECTION,
        Measure.FIXED_NOVEL_DETECTION,
        Measure.STRICT_NOVEL_DETECTION,
        Measure.MATCHED_DETECTION,
        Measure.STRICT_MATCHED_DETECTION,
        Measure.POOLED_MATCHED_DETECTION,
        Measure.WEAKEST_FAMILY_DETECTION,
        Measure.KNOWN_DETECTION,
        Measure.EVADER_DETECTION,
        Measure.ATTACKED_SITE_DETECTION,
        Measure.UNEXPOSED_PEER_DETECTION,
        Measure.RANKING_QUALITY,
        Measure.PRECISION_QUALITY,
        Measure.INSPECTED_MALWARE,
    }


def _direction(difference: Measurement, measure: Measure) -> ComparisonDirection:
    if difference == 0:
        return ComparisonDirection.EQUAL
    if (difference < 0) == is_lower_better(measure):
        return ComparisonDirection.REFERENCE_BETTER
    return ComparisonDirection.REFERENCE_WORSE


def _paired_values(
    plan: StudyPlan, runs: Mapping[Seed, RunOutcome], measure: Measure
) -> MeasureVector:
    values: list[Measurement] = []
    for seed in plan.seeds:
        value = measured(runs[seed])[measure]
        if value is None:
            raise DataIntegrityError(f"{measure} was not measured in {runs[seed]}")
        values.append(value)
    return np.array(values, dtype=np.float64)


def _pairs(
    plan: StudyPlan,
    contrast: Contrast,
    runs: Mapping[Treatment, Mapping[Seed, RunOutcome]],
    measure: Measure,
) -> _Pairs:
    compared = (contrast.reference, contrast.comparator)
    for treatment in compared:
        absent = [f"{seed}" for seed in plan.seeds if seed not in runs.get(treatment, {})]
        if absent:
            raise DataIntegrityError(
                f"Runs are missing for {treatment} in {contrast.scenario}, seeds {absent}"
            )
    reference, comparator = (_paired_values(plan, runs[item], measure) for item in compared)
    return _Pairs(contrast, reference, comparator)


def _compared(
    plan: StudyPlan, measure: Measure, family: Sequence[_Pairs]
) -> Iterator[PairedComparison]:
    size = ItemCount(len(plan.compared_pairs))
    raw = [signed_rank_probability(pairs.differences) for pairs in family]
    for pairs, p_value, adjusted in zip(family, raw, holm_adjusted(raw, size), strict=True):
        difference = Measurement(np.mean(pairs.differences))
        yield PairedComparison(
            contrast=pairs.contrast,
            family_size=size,
            nonzero_pairs=ItemCount(len(_ranked_differences(pairs.differences))),
            measure=measure,
            seeds=plan.seeds,
            reference_mean=Measurement(np.mean(pairs.reference)),
            comparator_mean=Measurement(np.mean(pairs.comparator)),
            difference=difference,
            interval=bootstrap_interval(pairs.differences),
            p_value=p_value,
            adjusted_p_value=adjusted,
            cliffs_delta=cliffs_delta(pairs.reference, pairs.comparator),
            direction=_direction(difference, measure),
        )


@stage
def compare_treatments(
    plan: StudyPlan,
    outcomes: Sequence[RunOutcome],
    measure: Measure,
    withheld: Collection[Contrast],
) -> tuple[PairedComparison, ...]:
    if any(outcome.families is not plan.families for outcome in outcomes):
        raise DataIntegrityError(f"The {plan.name} study uses only {plan.families} runs")
    runs = runs_by_scenario(outcomes)
    comparisons: list[PairedComparison] = []
    for scenario in plan.scenarios:
        family = [
            _pairs(plan, contrast, runs.get(scenario, {}), measure)
            for contrast in plan.contrasts
            if contrast.scenario == scenario and contrast not in withheld
        ]
        comparisons.extend(_compared(plan, measure, family))
    return tuple(comparisons)
