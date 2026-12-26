from pathlib import Path

from fedpatrol.config import study_config_path
from fedpatrol.reporting.catalog import library
from fedpatrol.reporting.evidence import write_index
from fedpatrol.reporting.views import prepare_database
from fedpatrol.types import FamilySplit, Method, RelationName, Study
from tests.support import run_outcome, write_study_config, write_study_record


def test_index_marks_missing_and_partial_studies(tmp_path: Path) -> None:
    import duckdb

    write_study_record(Study.DETECTION, (run_outcome(Method.FEDPATROL, 31),))
    with duckdb.connect() as db:
        store = prepare_database(db, FamilySplit.VALIDATION).store
        rows = store.tables[RelationName("study_coverage")].rows
        assert len(rows) == len(Study)
        assert rows[0][-2] == "1"
        assert all(row[-2] == "0" for row in rows[1:])
        assert store.tables[RelationName("figure_points")].rows
        write_index(tmp_path, FamilySplit.VALIDATION, store, library())
    text = (tmp_path / "index.html").read_text(encoding="utf8")
    assert "Incomplete study coverage" in text
    assert "development" in text


def test_display_label_changes_preserve_existing_measurements() -> None:
    import duckdb

    write_study_record(Study.DETECTION, (run_outcome(Method.FEDPATROL, 31),))
    settings = study_config_path().read_text(encoding="utf8")
    assert "TON-IoT" in settings
    write_study_config(settings.replace("ton_iot: TON-IoT\n", "ton_iot: TON IoT\n"))
    with duckdb.connect() as db:
        store = prepare_database(db, FamilySplit.VALIDATION).store
        assert store.tables[RelationName("table_detection_rounds")].rows
        assert not store.tables[RelationName("primary_endpoints")].rows
