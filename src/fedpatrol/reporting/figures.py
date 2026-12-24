from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

from fedpatrol.config import study_config
from fedpatrol.evaluation.statistics import (
    Interval,
    MeasureSummary,
    PairedComparison,
    Scenario,
    StudyPlan,
    Treatment,
)
from fedpatrol.reporting.tables import (
    reference_label,
    run_purpose,
    scenario_label,
    seed_ranges,
    treatment_label,
)
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    DisplayText,
    FigureBytes,
    FigureColor,
    FigureFormat,
    Measure,
    Measurement,
    PdfMetadata,
    PngMetadata,
    TableEntry,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class IntervalPoint:
    treatment: Treatment
    mean: Measurement | None
    interval: Interval | None
    note: DisplayText | None


@dataclass(frozen=True, slots=True)
class IntervalChart:
    plan: StudyPlan
    treatments: tuple[Treatment, ...]
    axis_label: DisplayText
    panels: dict[Scenario, tuple[IntervalPoint, ...]]
    baseline: Measurement | None


def _seed_note(plan: StudyPlan, summary: MeasureSummary) -> DisplayText | None:
    if not summary.seeds:
        return DisplayText(TableEntry.MISSING)
    if summary.mean is None:
        return DisplayText(TableEntry.NOT_MEASURED)
    if len(summary.seeds) < len(plan.seeds):
        return DisplayText(f"{len(summary.seeds)} of {len(plan.seeds)} seeds")
    return None


def summary_chart(
    plan: StudyPlan, summaries: Sequence[MeasureSummary], measure: Measure
) -> IntervalChart:
    label = study_config().reporting.paper_measures[measure]
    panels = {
        scenario: tuple(
            IntervalPoint(item.treatment, item.mean, item.interval, _seed_note(plan, item))
            for item in summaries
            if (item.scenario, item.measure) == (scenario, measure)
        )
        for scenario in plan.scenarios
    }
    return IntervalChart(plan, plan.treatments, label, panels, None)


def comparison_chart(
    plan: StudyPlan, comparisons: Sequence[PairedComparison], measure: Measure
) -> IntervalChart:
    found = {item.contrast: item for item in comparisons if item.measure is measure}
    panels: dict[Scenario, tuple[IntervalPoint, ...]] = {}
    for scenario in plan.scenarios:
        points: list[IntervalPoint] = []
        for contrast in plan.contrasts:
            if contrast.scenario != scenario:
                continue
            item = found.get(contrast)
            mean = None if item is None else item.difference
            interval = None if item is None else item.interval
            note = DisplayText(TableEntry.MISSING) if item is None else None
            points.append(IntervalPoint(contrast.comparator, mean, interval, note))
        panels[scenario] = tuple(points)
    label = study_config().reporting.paper_measures[measure]
    difference = DisplayText(f"{label}: {reference_label(plan)} minus the compared run")
    compared = tuple(comparator for _, comparator in plan.compared_pairs)
    return IntervalChart(plan, compared, difference, panels, Measurement(0))


def _draw_note(axes: "Axes", point: IntervalPoint, row: Measurement) -> None:
    end = point.mean if point.interval is None else point.interval.upper
    place = axes.get_yaxis_transform() if end is None else axes.transData
    axes.text(end or 0, row, f"  {point.note}", transform=place, va="center")


def _draw_points(axes: "Axes", chart: IntervalChart, scenario: Scenario) -> None:
    style = study_config().reporting.figures
    references = {reference for reference, _ in chart.plan.compared_pairs}
    for row, point in enumerate(chart.panels[scenario]):
        if point.note is not None:
            _draw_note(axes, point, Measurement(row))
        if point.mean is None:
            continue
        is_reference = point.treatment in references
        color = FigureColor.REFERENCE if is_reference else FigureColor.COMPARATOR
        if point.interval is not None:
            bounds = (point.interval.lower, point.interval.upper)
            axes.plot(bounds, (row, row), color=color, linewidth=style.line_width)
        axes.plot(
            point.mean,
            row,
            marker="D" if is_reference else "o",
            color=color,
            markeredgecolor=FigureColor.SURFACE,
            markersize=style.marker_size,
        )


def _draw_panel(axes: "Axes", chart: IntervalChart, scenario: Scenario) -> None:
    settings = study_config().reporting
    style = settings.figures
    if chart.baseline is not None:
        axes.axvline(chart.baseline, color=FigureColor.TEXT, linewidth=style.line_width / 2)
    _draw_points(axes, chart, scenario)
    axes.set_title(scenario_label(scenario), fontsize=style.font_size)
    names = [treatment_label(chart.plan, treatment) for treatment in chart.treatments]
    axes.set_yticks(range(len(names)), names)
    axes.set_ylim(len(names) - 1 / 2, -1 / 2)
    axes.tick_params(length=0)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color=FigureColor.GRID)
    for spine in axes.spines.values():
        spine.set_visible(False)


def _draw(chart: IntervalChart) -> "Figure":
    from matplotlib.figure import Figure

    style = study_config().reporting.figures
    plan = chart.plan
    rows, columns = len(plan.datasets), len(plan.attacks)
    panel_height = style.row_height * len(chart.treatments) + style.margin_height
    width = style.label_width + style.panel_width * columns
    figure = Figure(
        figsize=(width, panel_height * rows + style.margin_height),
        layout="constrained",
        facecolor=FigureColor.SURFACE,
    )
    grid = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
    for axes, scenario in zip(grid.flat, plan.scenarios, strict=True):
        _draw_panel(axes, chart, scenario)
    confidence = study_config().statistics.confidence
    figure.suptitle(
        f"{run_purpose(plan.families).capitalize()} runs, planned seeds "
        + f"{seed_ranges(plan.seeds)}. Mean and {confidence:.0%} bootstrap interval.",
        fontsize=style.font_size,
    )
    figure.supxlabel(chart.axis_label, fontsize=style.font_size)
    return figure


@step
def render_chart(chart: IntervalChart, extension: FigureFormat) -> FigureBytes:
    from matplotlib import rc, rc_context

    style = study_config().reporting.figures
    metadata = PdfMetadata if extension is FigureFormat.PDF else PngMetadata
    target = BytesIO()
    with rc_context():
        rc("font", size=style.font_size)
        rc("text", color=FigureColor.TEXT)
        rc("pdf", fonttype=style.font_format)
        _draw(chart).savefig(
            target,
            format=extension,
            dpi=style.resolution,
            metadata=dict.fromkeys(metadata),
        )
    return FigureBytes(target.getvalue())
