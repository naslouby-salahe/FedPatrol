import math
from collections.abc import Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element, SubElement, tostring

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
    DecimalPlaces,
    DisplayText,
    DrawingElement,
    DrawingNamespace,
    FigureBytes,
    FigureColor,
    FigureFormat,
    FigureLength,
    Measure,
    Measurement,
    TableEntry,
    TextAnchor,
    Unit,
)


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


@dataclass(frozen=True, slots=True)
class _Axis:
    ticks: tuple[Measurement, ...]
    decimals: DecimalPlaces

    def place(self, value: Measurement) -> Measurement:
        lowest, highest = min(self.ticks), max(self.ticks)
        width = study_config().reporting.figures.panel_width
        return Measurement(width * (value - lowest) / (highest - lowest))


@dataclass(frozen=True, slots=True)
class _Spot:
    across: Measurement
    down: Measurement


@dataclass(frozen=True, slots=True)
class _Label:
    text: DisplayText
    spot: _Spot
    anchor: TextAnchor


def _shown_values(chart: IntervalChart) -> list[Measurement]:
    points = [point for panel in chart.panels.values() for point in panel]
    bounds = [point.interval for point in points if point.interval is not None]
    return [
        *(point.mean for point in points if point.mean is not None),
        *(bound.lower for bound in bounds),
        *(bound.upper for bound in bounds),
        *([] if chart.baseline is None else [chart.baseline]),
    ]


def _axis(chart: IntervalChart) -> _Axis:
    style, values = study_config().reporting.figures, _shown_values(chart)
    lowest, highest = min(values, default=0), max(values, default=1)
    wanted = ((highest - lowest) or 1) / style.tick_count
    exponent = math.floor(math.log10(wanted))
    power = math.pow(Unit.DECADE, exponent)
    step = min(size * power for size in style.tick_multiples if size * power >= wanted)
    first = math.floor(lowest / step)
    last = max(math.ceil(highest / step), first + 1)
    ticks = tuple(Measurement(step * place) for place in range(first, last + 1))
    return _Axis(ticks, DecimalPlaces(max(-exponent, 0)))


def _write(parent: Element, label: _Label, color: FigureColor) -> None:
    written = SubElement(
        parent,
        DrawingElement.TEXT,
        x=f"{label.spot.across:.2f}",
        y=f"{label.spot.down:.2f}",
        dy="0.35em",
        fill=color,
        style=f"text-anchor:{label.anchor}",
    )
    written.text = label.text


def _rule(parent: Element, start: _Spot, end: _Spot, color: FigureColor) -> None:
    _ = SubElement(
        parent,
        DrawingElement.PATH,
        d=f"M{start.across:.2f},{start.down:.2f}L{end.across:.2f},{end.down:.2f}",
        stroke=color,
    )


def _mark(parent: Element, spot: _Spot, color: FigureColor) -> None:
    half = study_config().reporting.figures.marker_size / 2
    if color is FigureColor.REFERENCE:
        corners = f"l{half},{half}l{-half},{half}l{-half},{-half}z"
        start = f"M{spot.across:.2f},{spot.down - half:.2f}"
        _ = SubElement(parent, DrawingElement.PATH, d=start + corners, fill=color)
        return
    _ = SubElement(
        parent,
        DrawingElement.CIRCLE,
        cx=f"{spot.across:.2f}",
        cy=f"{spot.down:.2f}",
        r=f"{half}",
        fill=color,
    )


@dataclass(frozen=True, slots=True)
class _Panel:
    drawing: Element
    axis: _Axis
    height: FigureLength

    def draw_level(self, value: Measurement, color: FigureColor) -> None:
        across = self.axis.place(value)
        top, bottom = Measurement(0), Measurement(self.height)
        _rule(self.drawing, _Spot(across, top), _Spot(across, bottom), color)

    def draw_ticks(self) -> None:
        below = Measurement(self.height + study_config().reporting.figures.panel_gap / 2)
        for tick in self.axis.ticks:
            text = DisplayText(f"{tick:z.{self.axis.decimals}f}")
            label = _Label(text, _Spot(self.axis.place(tick), below), TextAnchor.MIDDLE)
            _write(self.drawing, label, FigureColor.TEXT)

    def draw_point(self, point: IntervalPoint, down: Measurement, color: FigureColor) -> None:
        ends = [Measurement(0)]
        if point.interval is not None:
            start = _Spot(self.axis.place(point.interval.lower), down)
            end = _Spot(self.axis.place(point.interval.upper), down)
            ends.append(end.across)
            _rule(self.drawing, start, end, color)
        if point.mean is not None:
            spot = _Spot(self.axis.place(point.mean), down)
            ends.append(spot.across)
            _mark(self.drawing, spot, color)
        if point.note is not None:
            beside = max(ends) + study_config().reporting.figures.marker_size
            note = _Label(point.note, _Spot(Measurement(beside), down), TextAnchor.START)
            _write(self.drawing, note, color)


def _panel_height(chart: IntervalChart) -> FigureLength:
    return FigureLength(study_config().reporting.figures.row_height * len(chart.treatments))


def _open_panel(parent: Element, chart: IntervalChart, scenario: Scenario, axis: _Axis) -> _Panel:
    style, plan, height = study_config().reporting.figures, chart.plan, _panel_height(chart)
    column, row = plan.attacks.index(scenario.attack), plan.datasets.index(scenario.dataset)
    across = style.label_width + column * (style.panel_width + style.panel_gap)
    down = (row + 1) * 2 * style.panel_gap + row * height + style.panel_gap / 2
    place = f"translate({across:.2f},{down:.2f})"
    return _Panel(SubElement(parent, DrawingElement.GROUP, transform=place), axis, height)


def _draw_panel(panel: _Panel, chart: IntervalChart, scenario: Scenario) -> None:
    style, plan = study_config().reporting.figures, chart.plan
    above = _Spot(Measurement(style.panel_width / 2), Measurement(-style.panel_gap / 2))
    title = _Label(scenario_label(scenario), above, TextAnchor.MIDDLE)
    _write(panel.drawing, title, FigureColor.TEXT)
    for tick in panel.axis.ticks:
        panel.draw_level(tick, FigureColor.GRID)
    if chart.baseline is not None:
        panel.draw_level(chart.baseline, FigureColor.TEXT)
    panel.draw_ticks()
    references = [reference for reference, _ in plan.compared_pairs]
    for row, point in enumerate(chart.panels[scenario]):
        down = Measurement(style.row_height * (row + 1 / 2))
        is_reference = point.treatment in references
        panel.draw_point(
            point, down, FigureColor.REFERENCE if is_reference else FigureColor.COMPARATOR
        )
        if scenario.attack is plan.attacks[0]:
            beside = _Spot(Measurement(-style.marker_size), down)
            name = _Label(treatment_label(plan, point.treatment), beside, TextAnchor.END)
            _write(panel.drawing, name, FigureColor.TEXT)


def _write_titles(drawing: Element, chart: IntervalChart, middle: Measurement) -> None:
    confidence = study_config().statistics.confidence
    runs = DisplayText(
        f"{run_purpose(chart.plan.families).capitalize()} runs, planned seeds "
        + f"{seed_ranges(chart.plan.seeds)}. Mean and {confidence:.0%} bootstrap interval."
    )
    for line, text in enumerate((chart.axis_label, runs), start=1):
        down = Measurement(line * study_config().reporting.figures.panel_gap / 2)
        label = _Label(text, _Spot(middle, down), TextAnchor.MIDDLE)
        _write(drawing, label, FigureColor.TEXT)


def _draw(chart: IntervalChart) -> Element:
    style, plan = study_config().reporting.figures, chart.plan
    width = style.label_width + len(plan.attacks) * (style.panel_width + style.panel_gap)
    rows = len(plan.datasets) * (_panel_height(chart) + style.panel_gap * 2)
    height = rows + style.panel_gap * 2
    drawing: Element = Element(
        DrawingElement.DRAWING,
        xmlns=DrawingNamespace.SVG,
        width=f"{width}",
        height=f"{height}",
        style=f"font-family:{style.font};font-size:{style.font_size}px;"
        + f"stroke-width:{style.line_width}",
    )
    _ = SubElement(
        drawing,
        DrawingElement.BACKGROUND,
        width=f"{width}",
        height=f"{height}",
        fill=FigureColor.SURFACE,
    )
    _write_titles(drawing, chart, Measurement(width / 2))
    axis = _axis(chart)
    for scenario in plan.scenarios:
        _draw_panel(_open_panel(drawing, chart, scenario, axis), chart, scenario)
    return drawing


@step
def render_charts(chart: IntervalChart) -> dict[FigureFormat, FigureBytes]:
    from vl_convert import svg_to_pdf, svg_to_png

    drawing = tostring(_draw(chart), encoding="unicode")
    resolution = study_config().reporting.figures.resolution
    return {
        FigureFormat.PDF: FigureBytes(svg_to_pdf(drawing)),
        FigureFormat.PNG: FigureBytes(svg_to_png(drawing, ppi=resolution)),
    }
