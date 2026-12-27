import dataclasses
import math
from itertools import product

import numpy as np
import pytest
from pydantic import ValidationError

from fedpatrol.config import study_config
from fedpatrol.evaluation import (
    DetectionQuality,
    InspectionQuality,
    MeasureSummary,
    RunCondition,
    RunOutcome,
    SiteScores,
    StudyPlan,
    bootstrap_interval,
    cliffs_delta,
    compare_treatments,
    holm_adjusted,
    is_lower_better,
    measure_detection,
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
    FalsePositiveRate,
    FamilyName,
    FamilySplit,
    FlowCount,
    InvalidValueError,
    ItemCount,
    Kibibytes,
    Measure,
    Measurement,
    MeasureVector,
    Method,
    MissedShareEstimate,
    Probability,
    RoundDelay,
    Seed,
    Setting,
    Share,
)
from tests.support import (
    COMPARED,
    UNCHANGED,
    planned_outcomes,
    run_outcome,
    small_plan,
    unchanged,
    uninspected,
)

SWEPT = (
    Setting.CONCENTRATION,
    Setting.BUDGET,
    Setting.VERDICT_DELAY,
    Setting.WRONG_VERDICTS,
    Setting.DISHONEST_SITES,
    Setting.SITE_COUNT,
)


def _inspection() -> InspectionQuality:
    return InspectionQuality(
        audits=(),
        rounds=(),
        novel_flows=FlowCount(120),
        missed_malware=Share(0.25),
        horizon_missed_malware=Share(0.25),
        stream_false_positive_rate=Share(0.05),
        inspected_malware=Share(0.5),
        discovery_delay=RoundDelay(1.5),
        undiscovered_families=Share(0),
        mean_inspected_share=Share(0.05),
        mean_budget_violation=Share(0),
        largest_budget_violation=Share(0),
        fpr_audit_error=Share(0.01),
        projected_fpr_audit_error=Share(0.01),
        assisted_fpr_audit_error=Share(0.01),
        quiet_audit_error=MissedShareEstimate(0.002),
        coordination_kibibytes=Kibibytes(10.25),
        model_kibibytes=Kibibytes(80),
    )


def test_an_outcome_survives_being_stored_and_read_back() -> None:
    record = _inspection()
    assert InspectionQuality.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    "damage", [("0.25", "1.25"), ("0.25", "NaN"), ("missed_malware", "misses")]
)
def test_a_stored_outcome_with_a_bad_value_or_field_is_rejected(damage: tuple[str, str]) -> None:
    text = _inspection().model_dump_json().replace(*damage)
    with pytest.raises(ValidationError):
        _ = InspectionQuality.model_validate_json(text)


@pytest.mark.parametrize("setting", list(Setting))
def test_only_swept_settings_take_a_level(setting: Setting) -> None:
    level = Measurement(0) if setting in SWEPT else None
    assert RunCondition(setting=setting, level=level).level == level
    invalid = None if setting in SWEPT else Measurement(0)
    with pytest.raises(ValidationError, match="cannot have the level"):
        _ = RunCondition(setting=setting, level=invalid)


WORM = FamilyName("worm")


SCAN = FamilyName("scan")


RAMP = np.arange(1, 201, dtype=np.float64)


def site(offset: float = 0) -> SiteScores:
    return SiteScores(
        threshold_scores=RAMP + offset,
        test_scores=RAMP + offset,
        family_scores={
            WORM: np.array([500.0, 195.0, 0.0, 0.0]) + offset,
            SCAN: np.array([500.0, 500.0, 195.0, 0.0]) + offset,
        },
        known_scores=np.array([500.0, 500.0, 500.0, 0.0]) + offset,
        evader_scores={},
        target_rate=None,
        exposed_families=None,
    )


@pytest.mark.parametrize("count", [1, 19, 20, 21, 99, 100, 101, 138, 200])
def test_matched_operating_points_respect_whole_false_alarm_budgets(count: int) -> None:
    scores = np.arange(count, dtype=np.float64)
    sample = dataclasses.replace(site(), test_scores=scores)
    for row in measure_detection([sample]).families:
        assert row.matched_false_positives == count // 20
        assert row.strict_matched_false_positives == count // 100


def test_fixed_threshold_ignores_feedback() -> None:
    baseline = measure_detection([site()])
    adjusted = measure_detection([dataclasses.replace(site(), target_rate=FalsePositiveRate(0.01))])
    assert adjusted.fixed_false_positive_rate == baseline.false_positive_rate
    assert adjusted.fixed_novel_detection == baseline.novel_detection
    assert adjusted.fixed_false_positive_rate > adjusted.false_positive_rate
    assert adjusted.fixed_novel_detection > adjusted.novel_detection


def test_a_single_site_matches_hand_computed_values() -> None:
    quality = measure_detection([site()])
    assert quality.false_positive_rate == pytest.approx(9 / 200)
    assert quality.strict_false_positive_rate == pytest.approx(1 / 200)
    assert quality.novel_detection == pytest.approx((2 / 4 + 3 / 4) / 2)
    assert quality.strict_novel_detection == pytest.approx((1 / 4 + 2 / 4) / 2)
    assert quality.matched_detection == pytest.approx((2 / 4 + 3 / 4) / 2)
    assert quality.strict_matched_detection == pytest.approx((1 / 4 + 2 / 4) / 2)
    assert quality.weakest_family_detection == pytest.approx(2 / 4)
    assert quality.known_detection == pytest.approx(3 / 4)
    assert quality.pooled_matched_detection == quality.matched_detection
    assert quality.evader_detection is None


def test_ranking_measures_match_hand_computed_values() -> None:
    scores = dataclasses.replace(
        site(),
        test_scores=np.array([1.0, 2.0, 3.0, 4.0]),
        family_scores={WORM: np.array([5.0, 2.5])},
    )
    quality = measure_detection([scores])
    assert quality.ranking_quality == pytest.approx((4 + 2) / 8)
    assert quality.precision_quality == pytest.approx((1 + 2 / 4) / 2)


def test_each_site_is_judged_by_its_own_threshold() -> None:
    alone = measure_detection([site()])
    shifted = measure_detection([site(), site(1000)])
    assert shifted.novel_detection == alone.novel_detection
    assert shifted.matched_detection == alone.matched_detection
    assert shifted.false_positive_rate == alone.false_positive_rate
    assert shifted.pooled_matched_detection != alone.pooled_matched_detection


def test_sites_count_equally_whatever_their_size() -> None:
    blind = dataclasses.replace(site(), family_scores={WORM: np.zeros(4000), SCAN: np.zeros(4000)})
    quality = measure_detection([site(), blind])
    assert quality.novel_detection == pytest.approx(measure_detection([site()]).novel_detection / 2)


def test_evaders_are_averaged_over_families_and_sites() -> None:
    first = dataclasses.replace(
        site(), evader_scores={WORM: np.array([500.0, 0.0]), SCAN: np.array([0.0])}
    )
    second = dataclasses.replace(site(), evader_scores={WORM: np.array([500.0])})
    assert measure_detection([first, second]).evader_detection == pytest.approx((0.25 + 1) / 2)
    assert measure_detection([first, site()]).evader_detection == pytest.approx(0.25)


def test_operating_thresholds_ignore_test_and_malicious_scores() -> None:
    changed = dataclasses.replace(
        site(),
        test_scores=np.full(50, 1e6),
        known_scores=np.full(5, -1e6),
        family_scores={**site().family_scores, SCAN: np.full(9, 1e6)},
    )
    kept = {WORM: site().family_scores[WORM]}
    before = measure_detection([dataclasses.replace(site(), family_scores=kept)])
    after = measure_detection([dataclasses.replace(changed, family_scores=kept)])
    assert after.novel_detection == before.novel_detection
    assert after.strict_novel_detection == before.strict_novel_detection
    assert after.false_positive_rate == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"test_scores": np.empty(0)},
        {"known_scores": np.empty(0)},
        {"family_scores": {}},
        {"family_scores": {WORM: np.empty(0)}},
        {"threshold_scores": np.empty(0)},
    ],
)
def test_missing_scores_are_rejected(changes: dict[str, np.ndarray]) -> None:
    invalid = dataclasses.replace(site(), **changes)
    with pytest.raises(InvalidValueError):
        measure_detection([invalid])


def test_detection_needs_a_site() -> None:
    with pytest.raises(InvalidValueError, match="without sites"):
        measure_detection([])


def test_rounding_never_lifts_a_perfect_ranking_above_one() -> None:
    for count in range(1, 60):
        family = {WORM: RAMP[:count] + 1000}
        quality = measure_detection([dataclasses.replace(site(), family_scores=family)])
        for ranking in (quality.ranking_quality, quality.precision_quality):
            assert ranking <= 1
            assert ranking == pytest.approx(1)


def test_exposure_split_separates_attacked_sites_from_unexposed_peers() -> None:
    exposed = dataclasses.replace(site(), exposed_families=frozenset({WORM}))
    quality = measure_detection([exposed])
    assert quality.attacked_site_detection == pytest.approx(2 / 4)
    assert quality.unexposed_peer_detection == pytest.approx(3 / 4)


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
    assert set(Measure) == recorded - {"families", "rounds", "audits"}
    outcome = run_outcome(Method.FEDPATROL, 1)
    assert outcome.inspection is not None
    stored = {
        **outcome.detection.model_dump(exclude={"families"}),
        **outcome.inspection.model_dump(exclude={"rounds", "audits"}),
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
    assert (interval.lower, interval.upper) == (0.3, 0.3)


def test_a_comparison_reports_paired_numbers_and_wins_and_losses_alike() -> None:
    runs = _runs(
        {
            Method.FEDPATROL: (0.10, 0.20, 0.30, 0.40),
            Method.LOCAL_PATROL: (0.15, 0.27, 0.39, 0.51),
            Method.RANDOM_PATROL: (0.05, 0.13, 0.21, 0.29),
        }
    )
    first, second = compare_treatments(small_plan(seeds=(1, 2, 3, 4)), runs, MISSED, ())
    actual = (first.contrast.comparator, second.contrast.comparator)
    assert actual == tuple(map(unchanged, PATROLS))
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
    assert (first.nonzero_pairs, second.nonzero_pairs) == (3, 0)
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


def test_model_updates_and_hot_cells_are_compared_at_both_levels() -> None:
    local = RunCondition(setting=Setting.LOCAL_UPDATES, level=None)
    combined = RunCondition(setting=Setting.LOCAL_WITHOUT_SHARING, level=None)
    plan = _changed(_variant_plan(), conditions=(UNCHANGED, local, NO_SHARING, combined))
    found = compare_treatments(plan, list(planned_outcomes(plan)), MISSED, ())
    assert all(item.family_size == 5 for item in found)
    assert {(a.condition, b.condition) for a, b in plan.compared_pairs} == {
        (UNCHANGED, local),
        (UNCHANGED, NO_SHARING),
        (UNCHANGED, combined),
        (local, combined),
        (NO_SHARING, combined),
    }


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
    variants = _variant_plan()
    with pytest.raises(ConfigurationError, match="lacks the unchanged"):
        _changed(variants, conditions=(NO_SHARING,))
    plan = small_plan()
    with pytest.raises(ConfigurationError, match="does not run"):
        _changed(plan, reference=Method.LOGO)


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


def test_rank_metrics_match_reference_with_shared_ties_and_unbalanced_classes() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    generator = np.random.default_rng(22)
    for decimals in range(5):
        benign = generator.normal(size=800).round(decimals)
        attacks = generator.normal(size=47).round(decimals)
        scores = np.concatenate((benign, attacks))
        labels = (np.arange(len(scores)) >= len(benign)).astype(np.float64)
        sample = dataclasses.replace(site(), test_scores=benign, family_scores={WORM: attacks})
        quality = measure_detection([sample])
        assert quality.ranking_quality == pytest.approx(roc_auc_score(labels, scores), abs=1e-14)
        assert quality.precision_quality == pytest.approx(
            average_precision_score(labels, scores), abs=1e-14
        )
    invalid = dataclasses.replace(site(), test_scores=np.array([np.nan]))
    with pytest.raises(InvalidValueError, match="finite"):
        measure_detection([invalid])


def test_exact_tied_probabilities_at_study_sizes() -> None:
    differences = (1.0, -2.0, 3.0, -2.0, 1.0) * 3
    assert signed_rank_probability(np.array(differences)) == _sign_flip_probability(differences)
    assert signed_rank_probability(np.ones(30)) == 2**-29


def test_exposure_recall_and_split_safety() -> None:
    assert not is_lower_better(Measure.ATTACKED_SITE_DETECTION)
    assert not is_lower_better(Measure.UNEXPOSED_PEER_DETECTION)
    wrong = run_outcome(Method.FEDPATROL, 1).model_copy(
        update={"families": FamilySplit.CONFIRMATION}
    )
    with pytest.raises(DataIntegrityError, match="uses only"):
        summarize(small_plan(), [wrong])


def test_family_counts_distinguish_matched_quantile_ties_and_missing_evaders() -> None:
    tied = dataclasses.replace(
        site(),
        test_scores=np.repeat([0.0, 195.0, 500.0], [180, 15, 5]),
        evader_scores={WORM: np.array([0.0, 195.0, 500.0])},
    )
    quality = measure_detection([tied])
    worm, scan = quality.families
    assert (worm.matched_false_positives, worm.strict_matched_false_positives) == (5, 0)
    assert (worm.matched_benign_ties, worm.strict_matched_benign_ties) == (15, 5)
    assert (worm.known_matched, worm.known_count) == (3, 4)
    assert (worm.evader_matched, worm.evader_count) == (1, 3)
    assert scan.evader_count is None
    assert scan.evader_matched is None
    assert (worm.matched, scan.matched) == (1, 2)
    assert (worm.strict_matched, scan.strict_matched) == (0, 0)
    assert quality.strict_matched_detection == 0
