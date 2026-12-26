from pathlib import Path

import pytest

from fedpatrol.paths import publication_file, published_root
from fedpatrol.reporting import database, render
from fedpatrol.reporting.catalog import Chart, library
from fedpatrol.reporting.database import TableData, init_store
from fedpatrol.reporting.render import draw_chart, publish_results, render_table
from fedpatrol.reporting.views import prepare_database
from fedpatrol.types import (
    Coordinate,
    DataIntegrityError,
    FamilySplit,
    FileDigest,
    FileName,
    Geometry,
    PaperFile,
    PaperLabel,
    PublicationArea,
    RelationName,
)
from tests.support import populate_all_studies


def _coarse_style() -> None:
    style_path = publication_file(PaperFile.STYLE)
    style_path.write_text(
        style_path.read_text(encoding="utf-8").replace("savefig.dpi: 360", "savefig.dpi: 40"),
        encoding="utf-8",
    )


def test_publish_results_renders_all_geometries_and_tables(tmp_path: Path) -> None:
    import duckdb
    import matplotlib.style

    _coarse_style()
    catalog = library()
    seen: set[Geometry] = set()
    chosen: list[Chart] = []
    for chart in catalog.figures:
        for panel in chart.panels:
            if panel.geometry not in seen:
                chosen.append(chart.model_copy(update={"panels": [panel]}))
                seen.add(panel.geometry)
    with (
        duckdb.connect() as db,
        matplotlib.style.context(publication_file(PaperFile.STYLE)),
    ):
        store = init_store(db)
        for chart in chosen:
            for panel in chart.panels:
                if panel.source is not None:
                    if panel.geometry is Geometry.MATRIX:
                        rows = [
                            (Coordinate(0), Coordinate(0), PaperLabel("0.5"), PaperLabel("+0.5"))
                        ]
                    elif panel.geometry is Geometry.RANGE:
                        rows = [
                            (Coordinate(0.5), Coordinate(0), PaperLabel("A"), PaperLabel("0.4|0.6"))
                        ]
                    elif panel.geometry is Geometry.LINK:
                        rows = [
                            (Coordinate(0.4), Coordinate(0), PaperLabel("A"), PaperLabel("0.8"))
                        ]
                    else:
                        rows = [
                            (Coordinate(1), Coordinate(0.2), PaperLabel("A"), PaperLabel("")),
                            (Coordinate(2), Coordinate(0.6), PaperLabel("A"), PaperLabel("")),
                        ]
                    store.write_points(panel.source, rows)
                if panel.labels is not None:
                    store.write_labels(panel.labels, [PaperLabel("Row 1")])
            draw_chart(store, chart, tmp_path, catalog.style)
            assert (tmp_path / "figures" / chart.area / f"{chart.name}.pdf").is_file()
            assert (tmp_path / "figures" / chart.area / f"{chart.name}.svg").is_file()
            assert (tmp_path / "figures" / chart.area / f"{chart.name}.png").is_file()
        for table in catalog.tables:
            if table.area == PublicationArea.REPRODUCIBILITY:
                store.write_table(
                    table.source,
                    (PaperLabel("source"), PaperLabel("sha256")),
                    ((PaperLabel("a"), PaperLabel("b")),),
                )
                render_table(store, table, tmp_path, catalog.style)
                assert (tmp_path / "tables" / table.area / f"{table.name}.csv").is_file()
    assert seen == set(Geometry)


def test_publish_results_swaps_directory_and_splits_panels() -> None:
    _coarse_style()
    populate_all_studies(first_scenario_only=True)
    catalog = library()
    kept = [
        chart
        for chart in catalog.figures
        if chart.name in {"system_overview", "missed_malware_overview"}
    ]
    tables = [
        table
        for table in catalog.tables
        if table.name in {"dataset_summary", "reproducibility_manifest"}
    ]
    catalog_path = publication_file(PaperFile.CATALOG)
    catalog_path.write_text(
        catalog.model_copy(update={"figures": kept, "tables": tables}).model_dump_json(),
        encoding="utf-8",
    )
    publish_results(FamilySplit.VALIDATION)
    root = published_root(FamilySplit.VALIDATION)
    assert (root / "figures" / "methodology" / "system_overview.pdf").is_file()
    assert (root / "figures" / "detection" / "missed_malware_overview_1.pdf").is_file()
    assert (root / "tables" / "datasets" / "dataset_summary.tex").is_file()
    assert (root / "tables" / "datasets" / "dataset_summary.pdf").is_file()
    assert (root / "tables" / "reproducibility" / "reproducibility_manifest.csv").is_file()


def test_publish_results_detects_changed_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    original = database.publication_inputs
    calls = 0

    def shifted(families: FamilySplit) -> dict[FileName, FileDigest]:
        nonlocal calls
        calls += 1
        data = dict(original(families))
        if calls > 1:
            data.pop(next(iter(data)))
        return data

    monkeypatch.setattr(render, "publication_inputs", shifted)
    calls = 1
    with pytest.raises(DataIntegrityError, match="changed while rendering"):
        publish_results(FamilySplit.VALIDATION)


def test_draw_chart_and_render_table_handle_missing_source_and_bad_rows(tmp_path: Path) -> None:
    import duckdb

    catalog = library()
    bad_chart = catalog.figures[0].model_copy(
        update={
            "panels": [
                catalog.figures[4].panels[0].model_copy(update={"source": None}),
            ]
        }
    )
    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
        draw_chart(prepared.store, bad_chart, tmp_path, catalog.style)
        bad_table = catalog.tables[0].model_copy(update={"headings": []})
        prepared.store.tables[RelationName("table_datasets")] = TableData(
            columns=(PaperLabel("a"),), rows=((PaperLabel("x"),),)
        )
        prepared.store.tables[RelationName("summary_datasets")] = TableData(
            columns=(PaperLabel("a"),), rows=((PaperLabel("x"),),)
        )
        with pytest.raises(DataIntegrityError, match="Invalid rows"):
            render_table(prepared.store, bad_table, tmp_path, catalog.style)


def test_long_tables_repeat_headers_and_preserve_the_last_row(tmp_path: Path) -> None:
    import duckdb

    catalog = library()
    table = catalog.tables[0]
    assert table.summary is not None
    headings = tuple(table.headings)
    data = tuple(
        tuple(PaperLabel(f"row_{number}") for _ in headings)
        for number in range(catalog.style.rows_per_page + 1)
    )
    with duckdb.connect() as db:
        store = init_store(db)
        store.write_table(table.source, headings, data)
        store.write_table(table.summary, headings, data)
        render_table(store, table, tmp_path, catalog.style)
    stem = tmp_path / "tables" / table.area / table.name
    source = stem.with_suffix(".tex").read_text(encoding="utf-8")
    assert r"\begin{longtable}" in source
    assert r"\endhead" in source
    assert rf"row\_{catalog.style.rows_per_page}" in source
    assert stem.with_suffix(".pdf").read_bytes().count(b"/Type /Page ") == 2
