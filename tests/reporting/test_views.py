from fedpatrol.reporting.catalog import library
from fedpatrol.reporting.views import populate_study_plots, prepare_database, study_area
from fedpatrol.types import FamilySplit, Geometry, PublicationArea, RelationName, Study
from tests.support import populate_all_studies


def test_study_area_maps_every_study_to_its_publication_area() -> None:
    assert {study_area(study) for study in Study} <= set(PublicationArea)
    assert len({study_area(study) for study in Study}) == len(Study)


def test_every_catalog_source_and_label_relation_is_populated() -> None:
    import duckdb

    populate_all_studies()
    catalog = library()
    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
        assert prepared.areas == set(PublicationArea)
        for chart in catalog.figures:
            for panel in chart.panels:
                if panel.geometry is Geometry.DRAWING:
                    continue
                assert panel.source is not None
                assert prepared.store.points(panel.source), f"{chart.name}: {panel.source}"
                if panel.labels is not None:
                    assert prepared.store.labels(panel.labels), f"{chart.name}: {panel.labels}"
        for table in catalog.tables:
            assert table.source in prepared.store.tables, table.source
            if table.summary is not None:
                assert table.summary in prepared.store.tables, table.summary
        assert prepared.store.points(RelationName("plot_win_loss_matrix"))
        assert callable(populate_study_plots)
        labels = prepared.store.labels(RelationName("labels_comp_pair_ton_iot"))
        assert len(labels) == len(set(labels)) == 29
        table = prepared.store.tables[RelationName("summary_components_comparisons")]
        assert table.columns[1:3] == ("reference", "comparator")
        joint = "Local updates without hot-cell sharing"
        assert {row[1] for row in table.rows if row[2] == joint} == {
            "Unchanged",
            "No model aggregation after initialization",
            "No hot-cell sharing",
        }
