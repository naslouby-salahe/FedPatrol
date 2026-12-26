from pathlib import Path

import pytest

from fedpatrol.config import study_config_path
from fedpatrol.evaluation import AuditEvidence, FamilyEvidence
from fedpatrol.reporting.catalog import library
from fedpatrol.reporting.evidence import round_rows, write_index
from fedpatrol.reporting.views import prepare_database
from fedpatrol.types import DataIntegrityError, FamilySplit, Method, RelationName, Study, TableEntry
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


def test_workload_pools_site_counts_and_preserves_signed_changes() -> None:
    import duckdb

    run = run_outcome(Method.FEDPATROL, 31)
    assert run.inspection is not None
    fields: dict[str, float] = dict.fromkeys(AuditEvidence.model_fields, 0.0)
    fields.update(
        eligible=100,
        active_benign=90,
        active_alerts=7,
        active_false_positives=4,
        active_novel=3,
        active_missed=2,
        site_rounds=2,
        quiet_absolute_error=0.5,
        swapped_alerts=1,
        displaced_novel_caught=1,
        promoted_false_positives=1,
    )
    first = AuditEvidence.model_validate(fields)
    fields.update(
        site=1,
        eligible=50,
        active_benign=40,
        active_alerts=5,
        active_false_positives=1,
        unsupported=3,
        site_rounds=1,
        quiet_absolute_error=0.25,
    )
    second = AuditEvidence.model_validate(fields)
    inspection = run.inspection.model_copy(update={"audits": (first, second)})
    write_study_record(Study.DETECTION, (run.model_copy(update={"inspection": inspection}),))
    with duckdb.connect() as db:
        store = prepare_database(db, FamilySplit.VALIDATION).store
    table = store.tables[RelationName("operator_workload")]
    assert len(table.rows) == 1
    row = dict(zip(map(str, table.columns), table.rows[0], strict=True))
    assert row["study"] == "detection"
    assert row["active_alerts"] == "12"
    assert float(row["active_pooled_fpr"]) == 5 / 130
    assert float(row["active_false_alarms_per_flow"]) == 5 / 150
    assert float(row["active_precision"]) == 7 / 12
    assert float(row["unsupported_share"]) == 3 / 150
    assert float(row["quiet_window_mae"]) == 0.25
    assert row["absent_precision"] == row["absent_miss_rate"] == TableEntry.NOT_MEASURED
    assert row["net_novel_caught"] == "-2"
    assert row["net_false_positives"] == "2"
    for suffix in ("runs", "audits", "rounds"):
        other = store.tables[RelationName(f"table_detection_{suffix}")]
        for item in other.rows:
            actual = dict(zip(map(str, other.columns), item, strict=True))
            for key in ("dataset", "attack", "setting", "level", "method", "seed"):
                assert row[key] == actual[key]


def test_site_disparity_weights_sites_once_despite_unequal_family_counts() -> None:
    import duckdb

    run = run_outcome(Method.FEDPATROL, 31)
    fields: dict[str, object] = dict.fromkeys(FamilyEvidence.model_fields, 0)
    fields.update(family="a", benign_count=100, novel_count=10, target_rate=None)
    first = FamilyEvidence.model_validate(fields)
    second = first.model_copy(update={"site": 1, "benign_count": 20, "false_positives": 5})
    families = (first, first.model_copy(update={"family": "b"}), second)
    detection = run.detection.model_copy(
        update={"families": families, "false_positive_rate": 0.125}
    )
    assert run.inspection is not None
    empty = AuditEvidence.model_validate(dict.fromkeys(AuditEvidence.model_fields, 0))
    audits = (
        empty.model_copy(update={"true_benign": 2, "false_alerts": 1}),
        empty.model_copy(update={"site": 1, "true_benign": 4, "false_alerts": 0}),
    )
    measured = run.inspection.model_copy(update={"audits": audits})
    runs = tuple(
        run.model_copy(update={"method": method, "detection": detection, "inspection": inspection})
        for method, inspection in ((Method.FEDPATROL, measured), (Method.CENTRALIZED_NETWORK, None))
    )
    write_study_record(Study.DETECTION, runs)
    with duckdb.connect() as db:
        store = prepare_database(db, FamilySplit.VALIDATION).store
    table = store.tables[RelationName("site_operating_points")]
    assert len(table.rows) == 4
    for item in table.rows:
        row = dict(zip(map(str, table.columns), item, strict=True))
        assert float(row["run_max_site_fpr"]) == 0.25
        assert float(row["run_max_minus_mean_site_fpr"]) == 0.125
        if row["method"] == Method.FEDPATROL:
            assert row["run_stream_sites"] == "2"
            assert float(row["run_max_site_stream_fpr"]) == 0.5
            assert float(row["run_max_minus_mean_site_stream_fpr"]) == 0.25
        else:
            assert row["run_stream_sites"] == "0"
            assert row["run_max_site_stream_fpr"] == TableEntry.NOT_MEASURED
            assert row["run_max_minus_mean_site_stream_fpr"] == TableEntry.NOT_MEASURED


def test_round_increments_use_the_current_window_denominator() -> None:
    inspection = run_outcome(Method.FEDPATROL, 31).inspection
    assert inspection is not None
    first = inspection.rounds[0]
    second = first.model_copy(
        update={"index": 1, "novel": 504, "missed": 13, "inspected_novel": 12}
    )
    quiet = second.model_copy(update={"index": 2})
    rows = list(round_rows((first, second, quiet), ()))
    assert rows[0][-5:-2] == ("500", "12", "10")
    assert rows[1][-5:] == ("4", "1", "2", "0.25", "0.5")
    assert rows[2][-5:] == ("0", "0", "0", TableEntry.NOT_MEASURED, TableEntry.NOT_MEASURED)


@pytest.mark.parametrize(
    "change",
    [
        {"index": 2},
        {"novel": 499},
        {"missed": 11},
        {"missed": 13},
        {"inspected_novel": 9},
        {"inspected_novel": 11},
        {"novel": 530, "inspected_novel": 31},
    ],
)
def test_round_increments_reject_invalid_records(change: dict[str, int]) -> None:
    inspection = run_outcome(Method.FEDPATROL, 31).inspection
    assert inspection is not None
    first = inspection.rounds[0]
    second = first.model_copy(update={"index": 1, **change})
    with pytest.raises(DataIntegrityError, match="round"):
        list(round_rows((first, second), ()))
