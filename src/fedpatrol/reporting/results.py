from collections.abc import Sequence

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunOutcome
from fedpatrol.evaluation.statistics import (
    Contrast,
    StudyPlan,
    compare_treatments,
    runs_by_scenario,
    summarize,
)
from fedpatrol.paths import published_figure, published_table
from fedpatrol.reporting.figures import (
    IntervalChart,
    comparison_chart,
    render_chart,
    summary_chart,
)
from fedpatrol.reporting.tables import (
    MissingRuns,
    comparisons_latex,
    comparisons_table,
    missing_runs_table,
    runs_table,
    summary_latex,
    summary_table,
)
from fedpatrol.runtime.logs import emit, stage
from fedpatrol.runtime.storage import write_figure, write_text
from fedpatrol.types import (
    DataIntegrityError,
    FigureFormat,
    FigureKind,
    ItemCount,
    LogEvent,
    LogField,
    LogLevel,
    Measure,
    PublishedTable,
)


def _planned_order(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> list[RunOutcome]:
    runs = runs_by_scenario(outcomes)
    ordered = [
        runs[scenario][treatment][seed]
        for scenario in plan.scenarios
        for treatment in plan.treatments
        for seed in plan.seeds
        if seed in runs.get(scenario, {}).get(treatment, {})
    ]
    is_other_split = any(outcome.families is not plan.families for outcome in ordered)
    if is_other_split or len(ordered) != len(outcomes):
        raise DataIntegrityError(f"Some of the given runs are not part of the {plan.name} study")
    return ordered


def missing_runs(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> tuple[MissingRuns, ...]:
    runs = runs_by_scenario(outcomes)
    gaps: list[MissingRuns] = []
    for scenario in plan.scenarios:
        for treatment in plan.treatments:
            completed = runs.get(scenario, {}).get(treatment, {})
            seeds = tuple(seed for seed in plan.seeds if seed not in completed)
            if seeds:
                gaps.append(MissingRuns(scenario=scenario, treatment=treatment, seeds=seeds))
    return tuple(gaps)


def _incomplete(plan: StudyPlan, missing: Sequence[MissingRuns]) -> tuple[Contrast, ...]:
    gaps = {(gap.scenario, gap.treatment) for gap in missing}
    return tuple(
        contrast
        for contrast in plan.contrasts
        if gaps
        & {(contrast.scenario, contrast.reference), (contrast.scenario, contrast.comparator)}
    )


def _publish_chart(chart: IntervalChart, measure: Measure, kind: FigureKind) -> None:
    for extension in FigureFormat:
        image = render_chart(chart, extension)
        write_figure(published_figure(chart.plan.name, measure, kind, extension), image)


@stage
def publish_study(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> None:
    ordered = _planned_order(plan, outcomes)
    missing = missing_runs(plan, ordered)
    if missing:
        absent = ItemCount(sum(len(item.seeds) for item in missing))
        fields = {LogField.STUDY: plan.name, LogField.MISSING: absent}
        emit(LogLevel.WARNING, LogEvent.RUNS_MISSING, fields)
    withheld = _incomplete(plan, missing)
    settings = study_config()
    compared_measures = settings.statistics.compared_measures if plan.compared_pairs else ()
    summaries = summarize(plan, ordered)
    comparisons = [
        comparison
        for measure in compared_measures
        for comparison in compare_treatments(plan, ordered, measure, withheld)
    ]
    texts = {
        PublishedTable.RUNS: runs_table(plan, ordered),
        PublishedTable.MISSING_RUNS: missing_runs_table(plan, missing),
        PublishedTable.SUMMARY: summary_table(plan, summaries),
        PublishedTable.SUMMARY_LATEX: summary_latex(plan, summaries),
        PublishedTable.COMPARISONS: comparisons_table(plan, comparisons, withheld),
        PublishedTable.COMPARISONS_LATEX: comparisons_latex(plan, comparisons, withheld),
    }
    for table, text in texts.items():
        write_text(published_table(plan.name, table), text)
    for measure in settings.reporting.paper_measures:
        _publish_chart(summary_chart(plan, summaries, measure), measure, FigureKind.SUMMARY)
    for measure in compared_measures:
        _publish_chart(comparison_chart(plan, comparisons, measure), measure, FigureKind.COMPARISON)
