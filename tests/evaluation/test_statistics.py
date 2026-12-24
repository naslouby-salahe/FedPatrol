import math
from itertools import product

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import (
    DetectionQuality,
    InspectionQuality,
    RunCondition,
    RunOutcome,
)
from fedpatrol.evaluation.statistics import (
    MeasureSummary,
    StudyPlan,
    bootstrap_interval,
    cliffs_delta,
    compare_treatments,
    holm_adjusted,
    is_lower_better,
    measured,
    signed_rank_probability,
    summarize,
)
from fedpatrol.types import (
    Attack,
    ComparisonDirection,
    ComparisonRule,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    ItemCount,
    Measure,
    Measurement,
    MeasureVector,
    Method,
    Probability,
    Seed,
    Setting,
)
from tests.support.outcomes import (
    COMPARED,
    UNCHANGED,
    planned_outcomes,
    run_outcome,
    small_plan,
    unchanged,
    uninspected,
)

PATROLS = (Method.LOCAL_PATROL, Method.RANDOM_PATROL)
MISSED = Measure.MISSED_MALWARE
NO_SHARING = RunCondition(setting=Setting.NO_SHARING, level=None)
PURSUIT_ONLY = RunCondition(setting=Setting.PURSUIT_ONLY, level=None)
SMALL_BUDGET = RunCondition(setting=Setting.BUDGET, level=Measurement(0.02))
LARGE_BUDGET = RunCondition(setting=Setting.BUDGET, level=Measurement(0.1))


def _changed(plan: StudyPlan, **changes: object) -> StudyPlan:
    return StudyPlan.model_validate({**dict(plan), **changes})


def _variant_plan() -> StudyPlan:
    return _changed(
        small_plan(Method.FEDPATROL, seeds=(1, 2, 3, 4, 5)),
        conditions=(NO_SHARING, UNCHANGED, PURSUIT_ONLY),
        comparison=ComparisonRule.VARIANTS,
    )


def _runs(missed: dict[Method, tuple[float, ...]]) -> list[RunOutcome]:
    return [
        run_outcome(method, seed, missed=value)
        for method, values in missed.items()
        for seed, value in enumerate(values, start=1)
    ]


def _sign_flip_probability(differences: tuple[float, ...]) -> float:
    sizes = [abs(value) for value in differences]
    ranks = [sum(other < size for other in sizes) + (sizes.count(size) + 1) / 2 for size in sizes]
    observed = abs(
        sum(rank if value > 0 else -rank for rank, value in zip(ranks, differences, strict=True))
    )
    totals = [
        abs(sum(sign * rank for sign, rank in zip(signs, ranks, strict=True)))
        for signs in product((-1, 1), repeat=len(ranks))
    ]
    return sum(total >= observed for total in totals) / len(totals)


def test_every_recorded_quantity_is_a_measure() -> None:
    recorded = {*DetectionQuality.model_fields, *InspectionQuality.model_fields}
    assert set(Measure) == recorded
    outcome = run_outcome(Method.FEDPATROL, 1)
    assert outcome.inspection is not None
    stored = {
        **outcome.detection.model_dump(),
        **outcome.inspection.model_dump(),
    }
    assert measured(outcome) == stored


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([0.01, 0.04, 0.03, 0.005], [0.03, 0.06, 0.06, 0.02]),
        ([0.5, 0.4], [0.8, 0.8]),
        ([0.9, 0.8, 0.7], [1, 1, 1]),
        ([0.02, 0.02, 0.02], [0.06, 0.06, 0.06]),
        ([0.03], [0.03]),
        ([], []),
    ],
)
def test_holm_matches_hand_computed_values(raw: list[float], expected: list[float]) -> None:
    adjusted = holm_adjusted([Probability(value) for value in raw], ItemCount(len(raw)))
    assert adjusted == pytest.approx(tuple(expected))


@pytest.mark.parametrize(
    ("reference", "comparator", "expected"),
    [([3, 4], [1, 3], 0.75), ([1, 2, 3], [2, 2, 2], 0), ([0, 0], [1, 2], -1), ([5], [5], 0)],
)
def test_cliffs_delta_matches_hand_counts(
    reference: list[float], comparator: list[float], expected: float
) -> None:
    first, second = np.array(reference, dtype=float), np.array(comparator, dtype=float)
    assert cliffs_delta(first, second) == pytest.approx(expected)
    assert cliffs_delta(second, first) == pytest.approx(-expected)


@pytest.mark.parametrize(
    ("differences", "expected"),
    [((1, 2, 3, 4, 5), 2 / 32), ((-1, 2, 3, 4, 5), 4 / 32), ((0, 0, 0), 1), ((0.2,), 1)],
)
def test_signed_rank_probability_matches_hand_counts(
    differences: tuple[float, ...], expected: float
) -> None:
    assert signed_rank_probability(np.array(differences, dtype=float)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "differences",
    [(1, 1, 2, -1, 3, 3), (0, 1, 1, 2, 0, 5), (-1, -1, 1, 1), (0.3, 0.1 + 0.2, -0.1, 0.4)],
)
def test_ties_and_zeros_use_the_exact_sign_flip_distribution(
    differences: tuple[float, ...],
) -> None:
    changed = tuple(round(value, 12) for value in differences if value)
    observed = signed_rank_probability(np.array(differences, dtype=float))
    assert observed == pytest.approx(_sign_flip_probability(changed))


def test_signed_rank_probability_agrees_with_the_library_without_ties() -> None:
    from scipy import stats

    differences = np.random.default_rng(5).normal(0.2, 1, 30)
    result = stats.wilcoxon(differences, alternative="two-sided", method="exact")
    assert signed_rank_probability(differences) == pytest.approx(result.pvalue)


def test_bootstrap_interval_agrees_with_direct_resampling() -> None:
    values = np.random.default_rng(3).normal(0.4, 0.1, 20)
    rows = np.random.default_rng(9).integers(0, 20, (40_000, 20))
    means: MeasureVector = np.mean(values[rows], axis=1)
    interval = bootstrap_interval(values)
    assert interval.lower == pytest.approx(np.quantile(means, 0.025), abs=2e-3)
    assert interval.upper == pytest.approx(np.quantile(means, 0.975), abs=2e-3)
    assert bootstrap_interval(values) == interval


def test_bootstrap_interval_of_equal_values_has_no_width() -> None:
    interval = bootstrap_interval(np.full(10, 0.3))
    assert (interval.lower, interval.upper) == pytest.approx((0.3, 0.3))


def test_a_comparison_reports_paired_numbers_and_wins_and_losses_alike() -> None:
    runs = _runs(
        {
            Method.FEDPATROL: (0.10, 0.20, 0.30, 0.40),
            Method.LOCAL_PATROL: (0.15, 0.27, 0.39, 0.51),
            Method.RANDOM_PATROL: (0.05, 0.13, 0.21, 0.29),
        }
    )
    first, second = compare_treatments(small_plan(seeds=(1, 2, 3, 4)), runs, MISSED, ())
    assert (first.contrast.comparator, second.contrast.comparator) == tuple(map(unchanged, PATROLS))
    assert first.seeds == (1, 2, 3, 4)
    assert first.difference == pytest.approx(-0.08)
    assert second.difference == pytest.approx(0.08)
    assert (first.p_value, first.adjusted_p_value) == pytest.approx((0.125, 0.25))
    assert first.cliffs_delta == pytest.approx(-0.25)
    assert first.interval.lower < -0.08 < first.interval.upper < 0
    assert first.direction is ComparisonDirection.REFERENCE_BETTER
    assert second.direction is ComparisonDirection.REFERENCE_WORSE


def test_more_detection_is_better_and_no_difference_is_equal() -> None:
    runs = [
        run_outcome(method, seed, detected=0.9 if method is Method.LOCAL_PATROL else 0.7)
        for method in COMPARED
        for seed in (1, 2, 3)
    ]
    first, second = compare_treatments(small_plan(), runs, Measure.NOVEL_DETECTION, ())
    assert first.direction is ComparisonDirection.REFERENCE_WORSE
    assert second.direction is ComparisonDirection.EQUAL
    assert (second.p_value, second.difference, second.cliffs_delta) == (1, 0, 0)
    assert is_lower_better(Measure.DISCOVERY_DELAY)
    assert is_lower_better(Measure.LARGEST_BUDGET_VIOLATION)


def test_the_order_of_the_runs_does_not_matter() -> None:
    runs = list(planned_outcomes(small_plan()))
    forward = compare_treatments(small_plan(), runs, MISSED, ())
    assert compare_treatments(small_plan(), runs[::-1], MISSED, ()) == forward


@pytest.mark.parametrize("dropped", [0, 4, 8])
def test_a_missing_pair_is_an_error(dropped: int) -> None:
    runs = list(planned_outcomes(small_plan()))
    del runs[dropped]
    with pytest.raises(DataIntegrityError, match="missing"):
        compare_treatments(small_plan(), runs, MISSED, ())


def test_repeated_mixed_or_unmeasured_runs_are_errors() -> None:
    first, *rest = planned_outcomes(small_plan())
    confirmed = first.model_copy(update={"families": FamilySplit.CONFIRMATION})
    for runs, reason in (
        ([first, first, *rest], "two runs"),
        ([confirmed, *rest], "uses only"),
        ([uninspected(first.method, first.seed), *rest], "not measured"),
    ):
        with pytest.raises(DataIntegrityError, match=reason):
            compare_treatments(small_plan(), runs, MISSED, ())


def _summary_of(plan: StudyPlan, runs: list[RunOutcome], method: Method) -> MeasureSummary:
    (found,) = [
        item
        for item in summarize(plan, runs)
        if (item.treatment, item.measure) == (unchanged(method), MISSED)
    ]
    return found


def test_a_summary_holds_the_sample_mean_and_deviation() -> None:
    plan = small_plan(seeds=(1, 2, 3, 4))
    runs = _runs({Method.FEDPATROL: (0.1, 0.2, 0.3, 0.6)})
    found = _summary_of(plan, runs, Method.FEDPATROL)
    assert found.mean == pytest.approx(0.3)
    assert found.deviation == pytest.approx(math.sqrt(0.14 / 3))
    assert found.interval is not None
    assert found.interval.lower < 0.3 < found.interval.upper
    assert len(summarize(plan, runs)) == len(COMPARED) * len(Measure)


def test_a_summary_keeps_methods_without_runs_and_measures_without_values() -> None:
    runs = [uninspected(Method.FEDPATROL, 1), run_outcome(Method.LOCAL_PATROL, 1)]
    plan = small_plan()
    absent = _summary_of(plan, runs, Method.RANDOM_PATROL)
    assert (absent.seeds, absent.mean) == ((), None)
    unmeasured = _summary_of(plan, runs, Method.FEDPATROL)
    assert (unmeasured.seeds, unmeasured.mean) == ((Seed(1),), None)
    single = _summary_of(plan, runs, Method.LOCAL_PATROL)
    assert (single.mean, single.deviation, single.interval) == (0.1, None, None)


def test_a_measure_present_for_only_some_seeds_is_an_error() -> None:
    runs = [uninspected(Method.FEDPATROL, 1), run_outcome(Method.FEDPATROL, 2)]
    with pytest.raises(DataIntegrityError, match="only some seeds"):
        summarize(small_plan(), runs)


def test_swapping_the_values_of_two_methods_reverses_the_comparison() -> None:
    better, worse, patrol = (0.1, 0.2, 0.25, 0.4), (0.15, 0.27, 0.39, 0.51), (0.3,) * 4
    plan = small_plan(seeds=(1, 2, 3, 4))
    forward, backward = (
        compare_treatments(plan, _runs(dict(zip(COMPARED, values, strict=True))), MISSED, ())[0]
        for values in ((better, worse, patrol), (worse, better, patrol))
    )
    assert backward.difference == pytest.approx(-forward.difference)
    assert backward.p_value == forward.p_value
    assert backward.cliffs_delta == pytest.approx(-forward.cliffs_delta)
    assert backward.interval.lower == pytest.approx(-forward.interval.upper, abs=2e-3)
    assert forward.direction is ComparisonDirection.REFERENCE_BETTER
    assert backward.direction is ComparisonDirection.REFERENCE_WORSE


def test_holm_corrects_within_each_dataset_and_attack() -> None:
    plan = small_plan(seeds=(1, 2, 3, 4, 5))
    wide = _changed(
        plan,
        datasets=(Dataset.TON_IOT, Dataset.GOTHAM),
        attacks=(Attack.CAMOUFLAGE, Attack.BOUNDARY),
    )
    alone = compare_treatments(plan, list(planned_outcomes(plan)), MISSED, ())
    together = compare_treatments(wide, list(planned_outcomes(wide)), MISSED, ())
    assert len(together) == 4 * len(PATROLS)
    for scenario in wide.scenarios:
        own = [item for item in together if item.contrast.scenario == scenario]
        assert [item.family_size for item in own] == [2, 2]
        assert [item.adjusted_p_value for item in own] == [item.adjusted_p_value for item in alone]
    assert alone[0].adjusted_p_value == pytest.approx(2 * alone[0].p_value)


def test_a_method_without_any_runs_is_an_error() -> None:
    runs = [run for run in planned_outcomes(small_plan()) if run.method is not Method.RANDOM_PATROL]
    with pytest.raises(DataIntegrityError, match="missing"):
        compare_treatments(small_plan(), runs, MISSED, ())


@pytest.mark.parametrize("absent", PATROLS)
def test_a_comparison_without_a_patrol_baseline_is_refused(absent: Method) -> None:
    others = [method for method in (*COMPARED, Method.LOGO) if method is not absent]
    with pytest.raises(ConfigurationError, match=absent):
        small_plan(*others)
    assert not small_plan(Method.FEDPATROL, Method.STATIC_MODEL).compared_pairs


def test_comparators_follow_the_declared_order_and_leave_out_the_bounds() -> None:
    declared = study_config().statistics.comparators
    plan = small_plan(Method.FULL_INSPECTION, *declared[::-1], Method.FEDPATROL)
    assert [comparator.method for _, comparator in plan.compared_pairs] == list(declared)
    assert all(reference == unchanged(Method.FEDPATROL) for reference, _ in plan.compared_pairs)


def test_variants_are_compared_with_the_unchanged_method() -> None:
    plan = _variant_plan()
    found = compare_treatments(plan, list(planned_outcomes(plan)), MISSED, ())
    assert [item.contrast.comparator.condition for item in found] == [NO_SHARING, PURSUIT_ONLY]
    assert all(item.contrast.reference.condition == UNCHANGED for item in found)
    assert [item.family_size for item in found] == [2, 2]
    assert [item.direction for item in found] == [
        ComparisonDirection.REFERENCE_WORSE,
        ComparisonDirection.REFERENCE_BETTER,
    ]


def test_variants_need_the_unchanged_method_and_a_study_needs_its_reference() -> None:
    with pytest.raises(ConfigurationError, match="lacks the unchanged"):
        _changed(_variant_plan(), conditions=(NO_SHARING,))
    with pytest.raises(ConfigurationError, match="does not run"):
        _changed(small_plan(), reference=Method.LOGO)


def test_methods_are_compared_within_their_own_condition() -> None:
    plan = _changed(small_plan(), conditions=(SMALL_BUDGET, LARGE_BUDGET))
    found = compare_treatments(plan, list(planned_outcomes(plan)), MISSED, ())
    pairs = [(item.contrast.reference, item.contrast.comparator) for item in found]
    assert all(reference.condition == comparator.condition for reference, comparator in pairs)
    assert [(item.condition, item.method) for _, item in pairs] == list(
        product((SMALL_BUDGET, LARGE_BUDGET), PATROLS)
    )
    assert {item.family_size for item in found} == {4}


def test_a_withheld_comparison_is_left_out_but_still_counted_by_holm() -> None:
    plan = small_plan(seeds=(1, 2, 3, 4, 5))
    runs = [run for run in planned_outcomes(plan) if run.method is not Method.RANDOM_PATROL]
    kept, withheld = plan.contrasts
    (found,) = compare_treatments(plan, runs, MISSED, (withheld,))
    assert found.contrast == kept
    assert found.family_size == 2
    assert found.adjusted_p_value == pytest.approx(2 * found.p_value)
    assert not compare_treatments(plan, [], MISSED, plan.contrasts)


def test_holm_counts_missing_tests_and_refuses_too_many() -> None:
    raw = [Probability(0.01), Probability(0.02)]
    assert holm_adjusted(raw, ItemCount(4)) == pytest.approx((0.04, 0.06))
    with pytest.raises(DataIntegrityError, match="exceed a family"):
        holm_adjusted(raw, ItemCount(1))


@pytest.mark.parametrize(
    "repeated",
    [
        {"seeds": (Seed(1), Seed(1))},
        {"methods": (*COMPARED, Method.FEDPATROL)},
        {"conditions": (UNCHANGED, UNCHANGED)},
        {"datasets": (Dataset.TON_IOT, Dataset.TON_IOT)},
    ],
)
def test_a_plan_that_repeats_runs_is_refused(repeated: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError, match="twice"):
        _changed(small_plan(), **repeated)
