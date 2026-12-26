from pathlib import Path

from fedpatrol.paths import publication_file, published_artifact
from fedpatrol.runtime.execution import read_record
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    AxisScale,
    Coordinate,
    DirectoryName,
    Element,
    FileName,
    FrozenRecord,
    Geometry,
    Ink,
    ItemCount,
    PanelCount,
    PaperFile,
    PaperLabel,
    PublicationArea,
    RelationName,
    Share,
    Switch,
)


class Stroke(FrozenRecord):
    kind: Element
    x: Coordinate
    y: Coordinate
    end: Coordinate
    top: Coordinate
    label: PaperLabel
    ink: Ink
    size: Coordinate
    bold: Switch


class Panel(FrozenRecord):
    title: PaperLabel
    xlabel: PaperLabel
    ylabel: PaperLabel
    source: RelationName | None
    geometry: Geometry
    scale: AxisScale
    labels: RelationName | None
    positions: list[Coordinate] | None
    observed_ticks: Switch
    categories: list[PaperLabel]
    xticks: list[PaperLabel]
    zero_x: Switch
    zero_y: Switch
    legend: ItemCount
    strokes: list[Stroke]


class Chart(FrozenRecord):
    area: PublicationArea
    name: FileName
    caption: PaperLabel
    width: Coordinate
    height: Coordinate
    panels: list[Panel]


class Tabulation(FrozenRecord):
    area: PublicationArea
    name: FileName
    title: PaperLabel
    source: RelationName
    summary: RelationName | None
    headings: list[PaperLabel]
    note: PaperLabel
    group: ItemCount
    left: ItemCount


class Appearance(FrozenRecord):
    inks: list[PaperLabel]
    markers: list[PaperLabel]
    marker_area: Coordinate
    minimum_panel_width: Coordinate
    maximum_columns: PanelCount
    dot_alpha: Share
    legend_y: Coordinate
    line_width: Coordinate
    gap: Coordinate
    text_size: Coordinate
    rows_per_page: PanelCount
    row_height: Coordinate
    padding: Coordinate
    note_size: Coordinate
    title_size: Coordinate
    cell_width: Coordinate
    table_margin: Coordinate
    rule_offset: Coordinate
    outline: list[PaperLabel]
    identities: dict[PaperLabel, ItemCount]
    line_patterns: list[PaperLabel]
    marker_limit: ItemCount
    inset: Coordinate


class Library(FrozenRecord):
    figures: list[Chart]
    tables: list[Tabulation]
    style: Appearance


def library() -> Library:
    return read_record(publication_file(PaperFile.CATALOG), Library)


@step
def destination(root: Path, item: Chart | Tabulation) -> Path:
    folder = DirectoryName.FIGURES if isinstance(item, Chart) else DirectoryName.TABLES
    path = published_artifact(root, folder, item.area, item.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
