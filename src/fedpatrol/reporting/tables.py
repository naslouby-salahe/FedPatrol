import csv
from collections.abc import Iterable, Sequence
from io import StringIO
from itertools import groupby

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunCondition, RunOutcome
from fedpatrol.evaluation.statistics import (
    Contrast,
    MeasureSummary,
    PairedComparison,
    Scenario,
    StudyPlan,
    Treatment,
    measured,
)
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    ComparisonDirection,
    ComparisonRule,
    DisplayText,
    FamilySplit,
    FrozenRecord,
    Measure,
    Measurement,
    Probability,
    Seed,
    TableEntry,
    TableMark,
    TableText,
)


class MissingRuns(FrozenRecord):
    scenario: Scenario
    treatment: Treatment
    seeds: tuple[Seed, ...]


def run_purpose(families: FamilySplit) -> DisplayText:
    match families:
        case FamilySplit.VALIDATION:
            return DisplayText("development")
        case FamilySplit.CONFIRMATION:
            return DisplayText("confirmation")


def seed_ranges(seeds: Sequence[Seed]) -> DisplayText:
    ordered = sorted(seeds)
    parts: list[DisplayText] = []
    for _, group in groupby(enumerate(ordered), key=lambda item: item[1] - item[0]):
        members = [seed for _, seed in group]
        first, last = members[0], members[-1]
        parts.append(DisplayText(f"{first}" if first == last else f"{first}-{last}"))
    return DisplayText(", ".join(parts) or TableEntry.MISSING)


def scenario_label(scenario: Scenario) -> DisplayText:
    labels = study_config().reporting
    dataset = labels.dataset_labels[scenario.dataset]
    return DisplayText(f"{dataset}, {labels.attack_labels[scenario.attack].lower()} attack")


def _dataset_note(scenario: Scenario) -> DisplayText:
    note = study_config().reporting.secondary_datasets.get(scenario.dataset)
    return DisplayText("" if note is None else f" {note}.")


def _condition_label(condition: RunCondition) -> DisplayText:
    label = study_config().reporting.condition_labels[condition.setting]
    return label if condition.level is None else DisplayText(f"{label} {condition.level:g}")


def treatment_label(plan: StudyPlan, treatment: Treatment) -> DisplayText:
    method = study_config().reporting.method_labels[treatment.method]
    if len(plan.conditions) == 1:
        return method
    condition = _condition_label(treatment.condition)
    return condition if len(plan.methods) == 1 else DisplayText(f"{condition}: {method}")


def _exact(value: Measurement | None, absent: TableEntry) -> TableText:
    return TableText(absent if value is None else f"{value:.10g}")


def _joined(header: Sequence[TableText], rows: Iterable[Sequence[TableText]]) -> TableText:
    target = StringIO()
    writer = csv.writer(target, lineterminator=TableMark.NEW_LINE)
    writer.writerow(header)
    writer.writerows(rows)
    return TableText(target.getvalue())


def _headers(names: DisplayText) -> list[TableText]:
    return [TableText(name) for name in names.split()]


def _identity(plan: StudyPlan, scenario: Scenario) -> list[TableText]:
    return [
        TableText(plan.name),
        TableText(scenario.dataset),
        TableText(scenario.attack),
        TableText(run_purpose(plan.families)),
    ]


def _treated(treatment: Treatment) -> list[TableText]:
    condition = treatment.condition
    return [
        TableText(condition.setting),
        _exact(condition.level, TableEntry.NO_LEVEL),
        TableText(treatment.method),
    ]


@step
def runs_table(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> TableText:
    header = _headers(DisplayText("study dataset attack runs setting level method seed"))
    rows: list[list[TableText]] = []
    for outcome in outcomes:
        scenario = Scenario(dataset=outcome.dataset, attack=outcome.attack)
        treatment = Treatment(method=outcome.method, condition=outcome.condition)
        values = measured(outcome)
        rows.append(
            [
                *_identity(plan, scenario),
                *_treated(treatment),
                TableText(f"{outcome.seed}"),
                *[_exact(values[measure], TableEntry.NOT_MEASURED) for measure in Measure],
            ]
        )
    return _joined([*header, *[TableText(measure) for measure in Measure]], rows)


@step
def missing_runs_table(plan: StudyPlan, missing: Sequence[MissingRuns]) -> TableText:
    return _joined(
        _headers(DisplayText("study dataset attack runs setting level method missing_seeds")),
        [
            [
                *_identity(plan, item.scenario),
                *_treated(item.treatment),
                TableText(seed_ranges(item.seeds)),
            ]
            for item in missing
        ],
    )


def _summary_row(plan: StudyPlan, summary: MeasureSummary) -> list[TableText]:
    absent = TableEntry.NOT_MEASURED if summary.seeds else TableEntry.MISSING
    unknown = absent if summary.mean is None else TableEntry.NOT_AVAILABLE
    interval = summary.interval
    return [
        *_identity(plan, summary.scenario),
        *_treated(summary.treatment),
        TableText(summary.measure),
        TableText(f"{len(plan.seeds)}"),
        TableText(f"{len(summary.seeds)}"),
        TableText(seed_ranges(summary.seeds)),
        _exact(summary.mean, absent),
        _exact(summary.deviation, unknown),
        _exact(None if interval is None else interval.lower, unknown),
        _exact(None if interval is None else interval.upper, unknown),
    ]


@step
def summary_table(plan: StudyPlan, summaries: Sequence[MeasureSummary]) -> TableText:
    names = (
        "setting level method measure planned_seeds completed_seeds seeds mean standard_deviation"
    )
    header = f"study dataset attack runs {names} interval_lower interval_upper"
    return _joined(
        _headers(DisplayText(header)), [_summary_row(plan, summary) for summary in summaries]
    )


def _contrasted(plan: StudyPlan, contrast: Contrast, measure: Measure) -> list[TableText]:
    return [
        *_identity(plan, contrast.scenario),
        TableText(measure),
        *_treated(contrast.reference),
        *_treated(contrast.comparator),
        TableText(f"{len(plan.compared_pairs)}"),
    ]


def _comparison_row(plan: StudyPlan, comparison: PairedComparison) -> list[TableText]:
    return [
        *_contrasted(plan, comparison.contrast, comparison.measure),
        TableText(f"{len(comparison.seeds)}"),
        TableText(seed_ranges(comparison.seeds)),
        *[
            _exact(Measurement(value), TableEntry.NOT_AVAILABLE)
            for value in (
                comparison.reference_mean,
                comparison.comparator_mean,
                comparison.difference,
                comparison.interval.lower,
                comparison.interval.upper,
                comparison.p_value,
                comparison.adjusted_p_value,
                comparison.cliffs_delta,
            )
        ],
        TableText(comparison.direction),
    ]


@step
def comparisons_table(
    plan: StudyPlan, comparisons: Sequence[PairedComparison], withheld: Sequence[Contrast]
) -> TableText:
    compared = "reference_setting reference_level reference comparator_setting comparator_level"
    means = "comparator family_size seed_count seeds reference_mean comparator_mean difference"
    tests = "interval_lower interval_upper p_value adjusted_p_value cliffs_delta direction"
    header = _headers(DisplayText(f"study dataset attack runs measure {compared} {means} {tests}"))
    rows = [_comparison_row(plan, comparison) for comparison in comparisons]
    for contrast in withheld:
        for measure in study_config().statistics.compared_measures:
            known = _contrasted(plan, contrast, measure)
            absent = [TableText(TableEntry.MISSING) for _ in header[len(known) :]]
            rows.append([*known, *absent])
    return _joined(header, rows)


def _escaped(text: DisplayText) -> TableText:
    protected = f"{text}"
    for symbol in "%&_#$":
        protected = protected.replace(symbol, f"\\{symbol}")
    return TableText(protected)


def _latex_table(
    caption: DisplayText, header: Sequence[TableText], rows: Sequence[Sequence[TableText]]
) -> TableText:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        f"\\caption{{{_escaped(caption)}}}",
        f"\\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}",
        "\\toprule",
        TableMark.LATEX_COLUMN.join(header) + TableMark.LATEX_ROW_END,
        "\\midrule",
        *[TableMark.LATEX_COLUMN.join(row) + TableMark.LATEX_ROW_END for row in rows],
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return TableText(TableMark.NEW_LINE.join(lines) + TableMark.NEW_LINE)


def _interval_note() -> DisplayText:
    return DisplayText(f"{study_config().statistics.confidence:.0%} bootstrap interval")


def _latex_summary(summary: MeasureSummary) -> TableText:
    if summary.mean is None:
        return TableText(TableEntry.NOT_MEASURED if summary.seeds else TableEntry.MISSING)
    if summary.deviation is None or summary.interval is None:
        return TableText(f"${summary.mean:.3f}$")
    spread = f"${summary.mean:.3f} \\pm {summary.deviation:.3f}$"
    return TableText(f"{spread} [{summary.interval.lower:.3f}, {summary.interval.upper:.3f}]")


@step
def summary_latex(plan: StudyPlan, summaries: Sequence[MeasureSummary]) -> TableText:
    settings = study_config().reporting
    cells = {(item.scenario, item.treatment, item.measure): item for item in summaries}
    header = [
        TableText("Condition" if len(plan.methods) == 1 < len(plan.conditions) else "Method"),
        TableText("Seeds"),
        *[_escaped(label) for label in settings.paper_measures.values()],
    ]
    tables: list[TableText] = []
    for scenario in plan.scenarios:
        rows: list[list[TableText]] = []
        for treatment in plan.treatments:
            shown = [cells[scenario, treatment, measure] for measure in settings.paper_measures]
            completed = f"{len(shown[0].seeds)} of {len(plan.seeds)}"
            label = _escaped(treatment_label(plan, treatment))
            rows.append([label, TableText(completed), *[_latex_summary(cell) for cell in shown]])
        caption = DisplayText(
            f"{scenario_label(scenario)}, {run_purpose(plan.families)} runs, "
            + f"planned seeds {seed_ranges(plan.seeds)}. "
            + f"Mean, standard deviation and {_interval_note()} over seeds."
            + _dataset_note(scenario)
        )
        tables.append(_latex_table(caption, header, rows))
    return TableText(TableMark.NEW_LINE.join(tables))


def reference_label(plan: StudyPlan) -> DisplayText:
    method = study_config().reporting.method_labels[plan.reference]
    match plan.comparison:
        case ComparisonRule.METHODS:
            return method
        case ComparisonRule.VARIANTS:
            return DisplayText(f"Unchanged {method}")


def _direction_label(plan: StudyPlan, direction: ComparisonDirection) -> DisplayText:
    match direction:
        case ComparisonDirection.REFERENCE_BETTER:
            return DisplayText(f"{reference_label(plan)} better")
        case ComparisonDirection.REFERENCE_WORSE:
            return DisplayText(f"{reference_label(plan)} worse")
        case ComparisonDirection.EQUAL:
            return DisplayText("Equal")


def _probability(value: Probability) -> TableText:
    return TableText(f"{value:.3g}")


def _latex_comparison(plan: StudyPlan, comparison: PairedComparison) -> list[TableText]:
    interval = comparison.interval
    return [
        _escaped(treatment_label(plan, comparison.contrast.comparator)),
        TableText(f"{comparison.reference_mean:.3f}"),
        TableText(f"{comparison.comparator_mean:.3f}"),
        TableText(
            f"${comparison.difference:+.3f}$ [${interval.lower:+.3f}$, ${interval.upper:+.3f}$]"
        ),
        _probability(comparison.p_value),
        _probability(comparison.adjusted_p_value),
        TableText(f"${comparison.cliffs_delta:+.2f}$"),
        _escaped(_direction_label(plan, comparison.direction)),
    ]


def _comparison_caption(plan: StudyPlan, scenario: Scenario, measure: Measure) -> DisplayText:
    return DisplayText(
        f"{study_config().reporting.paper_measures[measure]}: {scenario_label(scenario)}, "
        + f"{run_purpose(plan.families)} runs, planned seeds {seed_ranges(plan.seeds)}. "
        + f"Difference is {reference_label(plan)} minus the compared run, "
        + f"paired by seed, with a {_interval_note()}. Two-sided Wilcoxon signed-rank test, "
        + f"Holm-adjusted over the {len(plan.compared_pairs)} comparisons planned for this table."
        + _dataset_note(scenario)
    )


@step
def comparisons_latex(
    plan: StudyPlan, comparisons: Sequence[PairedComparison], withheld: Sequence[Contrast]
) -> TableText:
    tests = ("Difference", "p", "Adjusted p", "Cliff's delta", "Direction")
    columns = ("Compared", reference_label(plan), "Compared mean", *tests)
    header = [_escaped(DisplayText(column)) for column in columns]
    empty = [TableText(TableEntry.MISSING) for _ in columns[1:]]
    tables: list[TableText] = []
    for scenario in plan.scenarios if plan.compared_pairs else ():
        for measure in study_config().statistics.compared_measures:
            rows = [
                _latex_comparison(plan, item)
                for item in comparisons
                if (item.contrast.scenario, item.measure) == (scenario, measure)
            ]
            for contrast in withheld:
                if contrast.scenario == scenario:
                    label = _escaped(treatment_label(plan, contrast.comparator))
                    rows.append([label, *empty])
            caption = _comparison_caption(plan, scenario, measure)
            tables.append(_latex_table(caption, header, rows))
    return TableText(TableMark.NEW_LINE.join(tables))
