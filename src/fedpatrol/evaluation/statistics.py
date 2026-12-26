from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from operator import itemgetter
from typing import Self

import numpy as np
from pydantic import model_validator

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunCondition, RunOutcome
from fedpatrol.runtime.logs import stage
from fedpatrol.types import (
    Attack,
    ComparisonDirection,
    ComparisonRule,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    EffectSize,
    FamilySplit,
    FrozenRecord,
    ItemCount,
    Measure,
    Measurement,
    MeasureVector,
    Method,
    Probability,
    ResampleCount,
    ResampleWeights,
    Seed,
    Setting,
    StudyName,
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
                return tuple(
                    (unchanged, Treatment(method=self.reference, condition=condition))
                    for condition in self.conditions
                    if condition != nothing
                )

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
            Measure.INSPECTED_MALWARE: inspection.inspected_malware,
            Measure.DISCOVERY_DELAY: inspection.discovery_delay,
            Measure.UNDISCOVERED_FAMILIES: inspection.undiscovered_families,
            Measure.MEAN_INSPECTED_SHARE: inspection.mean_inspected_share,
            Measure.MEAN_BUDGET_VIOLATION: inspection.mean_budget_violation,
            Measure.LARGEST_BUDGET_VIOLATION: inspection.largest_budget_violation,
            Measure.FPR_AUDIT_ERROR: inspection.fpr_audit_error,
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
    settings = study_config().statistics
    weights = _resample_weights(
        ItemCount(values.size), settings.resamples, settings.resampling_seed
    )
    tail = (1 - settings.confidence) / 2
    means = weights @ values
    return Interval(
        lower=Measurement(np.quantile(means, tail)),
        upper=Measurement(np.quantile(means, 1 - tail)),
    )


def _summary(
    scenario: Scenario, treatment: Treatment, measure: Measure, runs: Mapping[Seed, RunOutcome]
) -> MeasureSummary:
    seeds = tuple(sorted(runs))
    found = [measured(runs[seed])[measure] for seed in seeds]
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
    runs = runs_by_scenario(outcomes)
    return tuple(
        _summary(scenario, treatment, measure, runs.get(scenario, {}).get(treatment, {}))
        for scenario in plan.scenarios
        for treatment in plan.treatments
        for measure in Measure
    )


def signed_rank_probability(differences: MeasureVector) -> Probability:
    from scipy.stats import wilcoxon

    rounded = np.round(differences, study_config().statistics.tie_decimals)
    changed = rounded[rounded != 0]
    if not changed.size:
        return Probability(1)
    return Probability(wilcoxon(changed, alternative="two-sided", method="auto").pvalue)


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
        Measure.STRICT_NOVEL_DETECTION,
        Measure.MATCHED_DETECTION,
        Measure.STRICT_MATCHED_DETECTION,
        Measure.POOLED_MATCHED_DETECTION,
        Measure.WEAKEST_FAMILY_DETECTION,
        Measure.KNOWN_DETECTION,
        Measure.EVADER_DETECTION,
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
