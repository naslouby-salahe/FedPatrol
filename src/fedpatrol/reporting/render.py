from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import TypeAdapter

from fedpatrol.paths import (
    publication_file,
    published_root,
    reserved_copy,
)
from fedpatrol.reporting.catalog import (
    Appearance,
    Chart,
    Panel,
    Stroke,
    Tabulation,
    destination,
    library,
)
from fedpatrol.reporting.database import (
    PublicationStore,
    csv_text,
    publication_inputs,
)
from fedpatrol.reporting.evidence import write_index
from fedpatrol.reporting.views import prepare_database
from fedpatrol.runtime.execution import write_text
from fedpatrol.runtime.logs import stage
from fedpatrol.types import (
    Alignment,
    ArrowOption,
    AxisScale,
    Coordinate,
    DataIntegrityError,
    Element,
    ExportDate,
    Extension,
    FamilySplit,
    Geometry,
    Ink,
    ItemCount,
    LabelWeight,
    LineStyle,
    PaperFile,
    PaperLabel,
    PaperRow,
    PointRow,
    TableFormat,
    TableText,
    TextEncoding,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D


def _stroke(ax: Axes, stroke: Stroke) -> None:
    if stroke.kind is Element.TEXT:
        ax.text(
            stroke.x,
            stroke.y,
            stroke.label,
            color=stroke.ink,
            fontsize=stroke.size,
            ha=Alignment.CENTER,
            va=Alignment.CENTER,
            weight=LabelWeight.BOLD if stroke.bold else LabelWeight.REGULAR,
        )
    elif stroke.kind is Element.ARROW:
        ax.annotate(
            "",
            xy=(stroke.end, stroke.top),
            xytext=(stroke.x, stroke.y),
            arrowprops={
                ArrowOption.STYLE: "->",
                ArrowOption.WIDTH: stroke.size,
                ArrowOption.INK: stroke.ink,
            },
        )
    elif stroke.kind is Element.DOT:
        ax.plot([stroke.x], [stroke.y], marker="o", color=stroke.ink, markersize=stroke.size)
    elif stroke.kind is Element.RULE:
        ax.plot([stroke.x, stroke.end], [stroke.y, stroke.top], color=stroke.ink, lw=stroke.size)


def _matrix(ax: Axes, panel: Panel, rows: list[PointRow], style: Appearance) -> None:
    matrix = np.full((len(panel.categories), len(panel.xticks)), np.nan)
    values = [TypeAdapter(Coordinate).validate_python(series) for _, _, series, _ in rows]
    for x, y, series, tag in rows:
        matrix[round(y), round(x)] = TypeAdapter(Coordinate).validate_python(series)
        ax.text(x, y, tag, ha=Alignment.CENTER, va=Alignment.CENTER, fontsize=style.text_size)
    upper = max(map(abs, values), default=1) or 1
    ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-2 * upper, vmax=2 * upper)
    ax.set_xticks(range(len(panel.xticks)), panel.xticks)
    ax.set_yticks(range(len(panel.categories)), panel.categories)
    ax.tick_params(length=0, pad=style.padding)


def _prepare(ax: Axes, panel: Panel, categories: list[PaperLabel]) -> None:
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)
    ax.set_xscale(AxisScale.LOG if panel.scale is AxisScale.LOG else AxisScale.LINEAR)
    if panel.positions:
        ax.set_xticks(panel.positions)
    if panel.zero_x:
        ax.axvline(0, color=Ink.GREY, linestyle=LineStyle.DASH, lw=1)
    if panel.zero_y:
        ax.axhline(0, color=Ink.GREY, linestyle=LineStyle.DASH, lw=1)
    if categories:
        ax.set_yticks(range(len(categories)), categories)
        ax.set_ylim(len(categories) - 1 / 2, -1 / 2)
        ax.spines[Alignment.LEFT].set_visible(False)
        ax.tick_params(axis="y", length=0)
    if panel.xticks:
        ax.set_xticks(range(len(panel.xticks)), panel.xticks)
    ax.grid(axis="x" if categories else "both")


def _mark(ax: Axes, panel: Panel, values: list[PointRow], line: Line2D) -> None:
    xs = [x for x, _, _, _ in values]
    ys = [y for _, y, _, _ in values]
    if panel.geometry is Geometry.RANGE:
        for _, y, _, tag in values:
            low, high = tag.split("|")
            ax.plot(
                [
                    TypeAdapter(Coordinate).validate_python(low),
                    TypeAdapter(Coordinate).validate_python(high),
                ],
                [y, y],
                lw=1,
                color=line.get_color(),
            )
    if panel.geometry is Geometry.LINK:
        for x, y, _, tag in values:
            ax.plot(
                [x, TypeAdapter(Coordinate).validate_python(tag)],
                [y, y],
                lw=1,
                color=Ink.GREY,
                zorder=1,
            )
    line.set_data(xs, ys)
    ax.add_line(line)
    ax.autoscale_view()


def _line(geometry: Geometry, style: Appearance, name: PaperLabel, index: ItemCount) -> Line2D:
    from matplotlib.lines import Line2D

    slot = style.identities.get(name, index)
    ink = style.inks[slot % len(style.inks)]
    marker = style.markers[slot % len(style.markers)]
    is_strip = geometry is Geometry.STRIP
    is_curve = geometry in (Geometry.LINE, Geometry.STEP)
    line = Line2D(
        [],
        [],
        label=name,
        color=ink,
        marker=marker,
        linestyle=style.line_patterns[slot % len(style.line_patterns)]
        if is_curve
        else LineStyle.NO_LINE,
        alpha=style.dot_alpha if is_strip else 1,
        markersize=style.marker_area if is_strip else style.title_size / 2,
        markeredgewidth=style.line_width,
        markeredgecolor="white",
    )
    if geometry is Geometry.STEP:
        line.set_drawstyle("steps-post")
    if name in style.outline and (is_curve or geometry is Geometry.LINK):
        line.set_markersize(style.text_size if is_curve else style.title_size / 2 + 1)
        line.set_markerfacecolor("none")
        line.set_markeredgecolor(ink)
    return line


def _series(ax: Axes, panel: Panel, rows: list[PointRow], style: Appearance) -> None:
    if panel.observed_ticks:
        ax.set_xticks(sorted({row[0] for row in rows}))
    groups: dict[PaperLabel, list[PointRow]] = defaultdict(list)
    for row in rows:
        _, _, series, _ = row
        groups[series].append(row)
    for index, (name, values) in enumerate(groups.items()):
        line = _line(panel.geometry, style, name, ItemCount(index))
        if panel.geometry in (Geometry.LINE, Geometry.STEP) and len(values) > style.marker_limit:
            line.set_marker(LineStyle.NO_LINE)
        _mark(ax, panel, values, line)
    if panel.legend:
        ax.legend(loc="upper center", bbox_to_anchor=(1 / 2, style.legend_y), ncols=panel.legend)


def _panel(ax: Axes, panel: Panel, store: PublicationStore, style: Appearance) -> None:
    ax.set_title(panel.title, loc=Alignment.LEFT)
    if panel.geometry is Geometry.DRAWING:
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        for stroke in panel.strokes:
            _stroke(ax, stroke)
        return
    if panel.source is None:
        raise DataIntegrityError(f"Missing data source for {panel.title}")
    rows = store.points(panel.source)
    if not rows:
        ax.set_axis_off()
        return
    if panel.geometry is Geometry.MATRIX:
        _matrix(ax, panel, rows, style)
        return
    labels = panel.categories
    if panel.labels is not None:
        labels = store.labels(panel.labels)
    _prepare(ax, panel, labels)
    _series(ax, panel, rows, style)


def _has_panel_data(store: PublicationStore, panel: Panel) -> bool:
    if panel.geometry is Geometry.DRAWING:
        return True
    if panel.source is None:
        return False
    return len(store.points(panel.source)) > 0


@stage
def draw_chart(store: PublicationStore, chart: Chart, root: Path, style: Appearance) -> None:
    from matplotlib.figure import Figure

    available = [panel for panel in chart.panels if _has_panel_data(store, panel)]
    if not available:
        return
    path = destination(root, chart)
    selections = (None, *available) if len(chart.panels) > 1 else (None,)
    for selected in selections:
        panels = available if selected is None else [selected]
        rows = math.ceil(len(panels) / style.maximum_columns)
        columns = math.ceil(len(panels) / rows)
        width = max(chart.width / len(chart.panels), style.minimum_panel_width) * columns
        fig = Figure(figsize=(width, chart.height * rows), layout="constrained")
        for index, panel in enumerate(panels):
            ax = fig.add_subplot(rows, columns, index + 1)
            _panel(ax, panel, store, style)
        stem = (
            path
            if selected is None
            else path.with_name(f"{path.name}_{chart.panels.index(selected) + 1}")
        )
        for extension in (Extension.PDF, Extension.PNG, Extension.SVG):
            meta = {ExportDate.PDF: None} if extension is Extension.PDF else {ExportDate.SVG: None}
            fig.savefig(stem.with_suffix(extension), metadata=meta)
        svg = stem.with_suffix(Extension.SVG)
        source = svg.read_text(encoding=TextEncoding.UTF8)
        write_text(svg, TableText(source.replace(f" {TableFormat.NEW_LINE}", TableFormat.NEW_LINE)))
        fig.clear()


def _escaped(cell: PaperLabel) -> TableText:
    if cell.startswith(TableFormat.EMPHASIS):
        value = _escaped(PaperLabel(cell.removeprefix(TableFormat.EMPHASIS)))
        return TableText(r"\textbf{" + value + "}")
    special = frozenset("_%&$#")
    return TableText("".join(f"\\{char}" if char in special else char for char in cell))


def _tex(table: Tabulation, rows: Sequence[PaperRow], style: Appearance) -> TableText:
    spec = "l" * table.left + "r" * (len(table.headings) - table.left)
    multipage = len(rows) > style.rows_per_page
    environment = "longtable" if multipage else "tabular"
    lines = [r"\begin{" + environment + r"}{@{}" + spec + r"@{}}", r"\toprule"]
    for index, row in enumerate([tuple(table.headings), *rows]):
        if index == 1:
            lines.append(r"\midrule")
            if multipage:
                lines.append(r"\endhead")
        elif table.group and (index - 1) % table.group == 0:
            lines.append(r"\addlinespace")
        lines.append(" & ".join(_escaped(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{" + environment + "}", ""])
    return TableText(TableFormat.NEW_LINE.join(lines))


def _widths(table: Tabulation, rows: Sequence[PaperRow], style: Appearance) -> list[Coordinate]:
    return [
        Coordinate(
            max(len(heading) + 1, *(len(row[index]) for row in rows)) * style.cell_width
            + style.padding
        )
        for index, heading in enumerate(table.headings)
    ]


def _separator(index: ItemCount, table: Tabulation) -> Ink | None:
    if index == 1:
        return Ink.GREY
    if table.group and index > 1 and (index - 1) % table.group == 0:
        return Ink.GRID
    return None


def _table_page(table: Tabulation, rows: Sequence[PaperRow], style: Appearance) -> Figure:
    from matplotlib.figure import Figure

    widths = _widths(table, rows, style)
    width = max(
        sum(widths),
        len(table.title) * style.title_size / 2,
        len(table.note) * style.note_size / 2,
    )
    spread = (width - sum(widths)) / max(1, len(widths) - 1)
    step_height = style.row_height
    height = step_height * (len(rows) + style.table_margin)
    fig = Figure(figsize=(width / style.inset, height / style.inset))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    ax.text(
        0,
        height - step_height,
        table.title,
        fontsize=style.title_size,
        weight=LabelWeight.BOLD,
    )
    ax.plot([0, width], [height - step_height * style.rule_offset] * 2, color=Ink.BLACK, lw=1)
    for index, row in enumerate([tuple(table.headings), *rows]):
        y = height - step_height * (index + 2)
        if rule_color := _separator(ItemCount(index), table):
            ax.plot([0, width], [y + step_height / 2] * 2, color=rule_color, lw=style.line_width)
        start = 0
        for col, (cell, length) in enumerate(zip(row, widths, strict=True)):
            left = col < table.left
            ax.text(
                start if left else start + length,
                y,
                cell.removeprefix(TableFormat.EMPHASIS),
                ha=Alignment.LEFT if left else Alignment.RIGHT,
                va=Alignment.CENTER,
                fontsize=style.text_size,
                weight=LabelWeight.BOLD
                if not index or cell.startswith(TableFormat.EMPHASIS)
                else LabelWeight.REGULAR,
            )
            start += length + spread
    ax.plot([0, width], [step_height * style.rule_offset] * 2, color=Ink.BLACK, lw=1)
    ax.text(0, step_height / 2, table.note, fontsize=style.note_size, color=Ink.GREY)
    return fig


def _preview(path: Path, table: Tabulation, rows: Sequence[PaperRow], style: Appearance) -> None:
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path.with_suffix(Extension.PDF), metadata={ExportDate.PDF: None}) as pdf:
        for page in batched(rows, style.rows_per_page):
            fig = _table_page(table, page, style)
            pdf.savefig(fig)
            fig.clear()


@stage
def render_table(store: PublicationStore, table: Tabulation, root: Path, style: Appearance) -> None:
    data = store.tables.get(table.source)
    if data is None:
        return
    path = destination(root, table)
    write_text(path.with_suffix(Extension.CSV), csv_text(data))
    if table.summary is None:
        return
    summary = store.tables.get(table.summary)
    if summary is None or not summary.rows:
        return
    if not all(len(row) == len(table.headings) for row in summary.rows):
        raise DataIntegrityError(f"Invalid rows for {table.name}")
    write_text(path.with_suffix(Extension.TEX), _tex(table, summary.rows, style))
    _preview(path, table, summary.rows, style)


@stage
def _build(root: Path, families: FamilySplit) -> None:
    import duckdb

    with duckdb.connect() as db:
        prepared = prepare_database(db, families)
        catalog = library()
        for chart in catalog.figures:
            if chart.area in prepared.areas:
                draw_chart(prepared.store, chart, root, catalog.style)
        for table in catalog.tables:
            if table.area in prepared.areas:
                render_table(prepared.store, table, root, catalog.style)
        write_index(root, families, prepared.store, catalog)
        if prepared.sources != publication_inputs(families):
            raise DataIntegrityError("Publication inputs changed while rendering")


@stage
def publish_results(families: FamilySplit = FamilySplit.VALIDATION) -> None:
    import matplotlib.style

    target = published_root(families)
    target.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=target.parent) as working,
        matplotlib.style.context(publication_file(PaperFile.STYLE)),
    ):
        staging = Path(working) / target.name
        _build(staging, families)
        saved = reserved_copy(Path(working))
        if target.exists():
            target.rename(saved)
        try:
            staging.rename(target)
        except OSError:
            if saved.exists():
                saved.rename(target)
            raise
