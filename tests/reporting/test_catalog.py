from pathlib import Path

from fedpatrol.config import study_config
from fedpatrol.reporting.catalog import destination, library
from fedpatrol.types import Dataset, Geometry, PublicationArea


def test_catalog_loads_and_covers_all_eight_geometries() -> None:
    catalog = library()
    assert len(catalog.figures) >= 30
    assert len(catalog.tables) >= 30
    geometries = {panel.geometry for chart in catalog.figures for panel in chart.panels}
    assert geometries == set(Geometry)
    areas = {chart.area for chart in catalog.figures} | {table.area for table in catalog.tables}
    assert areas == set(PublicationArea)


def test_destination_creates_parent_directories(tmp_path: Path) -> None:
    catalog = library()
    chart = catalog.figures[0]
    target = destination(tmp_path, chart)
    assert target == tmp_path / "figures" / chart.area / chart.name
    assert target.parent.is_dir()
    table = catalog.tables[0]
    table_target = destination(tmp_path, table)
    assert table_target == tmp_path / "tables" / table.area / table.name
    assert table_target.parent.is_dir()


def test_matrix_rows_match_the_dataset_order_used_for_coordinates() -> None:
    matrix = next(chart for chart in library().figures if chart.name == "win_loss_matrix")
    assert matrix.panels[0].categories == [
        study_config().reporting.dataset_labels[dataset] for dataset in Dataset
    ]
