import pytest

from fedpatrol.config import study_config, study_config_path
from fedpatrol.experiment.studies import StudyChoice, StudyRecord, plan_study
from fedpatrol.paths import prepared_manifest_path, study_report_path
from fedpatrol.reporting.database import (
    condition_label,
    csv_text,
    is_publishable_record,
    level_text,
    missing_runs,
    run_purpose,
    scenario_label,
    seed_ranges,
    treatment_label,
    validation_snapshot,
)
from fedpatrol.reporting.views import prepare_database
from fedpatrol.runtime.execution import read_record, write_record
from fedpatrol.types import (
    Attack,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    FileDigest,
    LogEvent,
    Method,
    PublicationArea,
    RelationName,
    Seed,
    Study,
    TableEntry,
)
from tests.support import (
    TON_CAMOUFLAGE,
    logged,
    planned_outcomes,
    populate_all_studies,
    run_outcome,
    small_plan,
    write_prepared_and_gates,
    write_study_config,
    write_study_record,
)


def test_label_helpers_cover_splits_seeds_and_conditions() -> None:
    assert run_purpose(FamilySplit.VALIDATION) == "development"
    assert run_purpose(FamilySplit.CONFIRMATION) == "confirmation"
    assert seed_ranges([Seed(1), Seed(2), Seed(3), Seed(5)]) == "1-3, 5"
    assert seed_ranges([]) == "missing"
    assert "TON-IoT" in scenario_label(TON_CAMOUFLAGE)
    plan = small_plan()
    assert treatment_label(plan, plan.treatments[0]) == "FedPatrol"
    assert "Unchanged" in condition_label(plan.conditions[0])
    assert level_text(plan.conditions[0]) == "none"


def test_published_settings_explain_audit_and_statistical_denominators() -> None:
    import duckdb

    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
    settings = prepared.store.tables[RelationName("table_settings")]
    values = {name: float(value) for name, value in settings.rows}
    assert len(values) == len(settings.rows)
    assert (
        values.items()
        >= {
            "strict_false_positive_rate": 0.01,
            "smallest_target_rate": 0.005,
            "largest_target_rate": 0.15,
            "calibration_step": 1.0,
            "denominator_floor": 0.1,
            "propensity_floor": 1e-6,
            "resampling_seed": 0,
            "tie_decimals": 12,
        }.items()
    )


def test_missing_runs_reports_absent_seeds_and_prepare_database_warns() -> None:
    import duckdb

    plan = small_plan()
    gaps = missing_runs(plan, list(planned_outcomes(plan))[:-1])
    assert len(gaps) == 1
    choice = StudyChoice(dataset=None, attack=None, families=FamilySplit.VALIDATION)
    det_plan = plan_study(Study.DETECTION, choice)
    partial = (
        run_outcome(Method.FEDPATROL, 31).model_copy(
            update={"dataset": Dataset.TON_IOT, "attack": Attack.CAMOUFLAGE}
        ),
    )
    write_study_record(Study.DETECTION, partial)
    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
    assert PublicationArea.DETECTION in prepared.areas
    assert logged(LogEvent.RUNS_MISSING)
    assert "dataset" in csv_text(prepared.store.tables[RelationName("table_detection_runs")])
    assert len(det_plan.seeds) == 10
    tables = prepared.store.tables
    summary = tables[RelationName("table_detection_summary")]
    preview = tables[RelationName("summary_detection_summary")]
    assert any(
        row[summary.columns.index("mean")] == TableEntry.NOT_MEASURED for row in summary.rows
    )
    assert preview.rows
    assert all(row[3] == "1" and row[4] != TableEntry.NOT_MEASURED for row in preview.rows)
    assert tables[RelationName("table_detection_missing")].rows
    assert not tables[RelationName("summary_detection_comparisons")].rows


def test_prepare_database_populates_all_areas_and_rejects_mismatched_outcomes() -> None:
    import duckdb

    populate_all_studies(first_scenario_only=True)
    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
    assert prepared.sources
    comparisons = prepared.store.tables[RelationName("table_detection_comparisons")]
    assert {
        "p_value",
        "adjusted_p_value",
        "interval_lower",
        "interval_upper",
        "seeds",
        "family_size",
        "minimum_raw_p_given_nonzero",
        "minimum_first_holm_p_all_seeds",
    } <= set(comparisons.columns)
    assert comparisons.rows
    for pair in comparisons.rows:
        entry = dict(zip(map(str, comparisons.columns), pair, strict=True))
        assert float(entry["minimum_raw_p_given_nonzero"]) <= float(entry["p_value"])
        assert float(entry["minimum_first_holm_p_all_seeds"]) == min(
            1, int(entry["family_size"]) / 2
        )
    assert all(len(row) == len(comparisons.columns) for row in comparisons.rows)
    preview = prepared.store.tables[RelationName("summary_detection_comparisons")]
    assert "direction" in comparisons.columns
    difference = comparisons.columns.index("difference")
    assert [row[3] for row in preview.rows] == [
        f"{float(row[difference]):+.4g}" for row in comparisons.rows
    ]
    assert prepared.areas == set(PublicationArea)
    write_study_record(Study.DETECTION, (run_outcome(Method.FEDPATROL, 99),))
    with duckdb.connect() as db, pytest.raises(DataIntegrityError, match="do not match"):
        _ = prepare_database(db, FamilySplit.VALIDATION)


def test_publication_rejects_a_different_family_and_changed_manifest() -> None:
    import duckdb

    run = run_outcome(Method.FEDPATROL, 31)
    wrong = run.model_copy(update={"families": FamilySplit.CONFIRMATION})
    write_study_record(Study.DETECTION, (wrong,))
    with duckdb.connect() as db, pytest.raises(DataIntegrityError, match="mismatched"):
        prepare_database(db, FamilySplit.VALIDATION)
    write_prepared_and_gates()
    write_study_record(Study.DETECTION, (run,))
    path = prepared_manifest_path(run.dataset)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(path.read_bytes() + b" ")
    with duckdb.connect() as db, pytest.raises(DataIntegrityError, match="Stale"):
        prepare_database(db, FamilySplit.VALIDATION)


def test_validation_reuse_requires_a_verified_snapshot_and_identical_scientific_inputs() -> None:
    study = Study.DETECTION
    write_prepared_and_gates()
    write_study_record(study, (run_outcome(Method.FEDPATROL, 31),))
    record = read_record(study_report_path(FamilySplit.VALIDATION, study), StudyRecord)
    plan = record.plan
    baseline = study_config()
    original = study_config_path().read_text()
    revised = original.replace("confirmation_seeds: 15", "confirmation_seeds: 16")
    write_study_config(revised)
    assert not is_publishable_record(record, study, plan, record.code)
    snapshot = validation_snapshot()
    write_record(snapshot, study_config())
    assert not is_publishable_record(record, study, plan, record.code)
    write_record(snapshot, baseline)
    assert is_publishable_record(record, study, plan, record.code)
    assert not record.is_current(study, plan, record.code)
    assert not is_publishable_record(record, study, plan, FileDigest("changed"))
    assert not is_publishable_record(record, Study.LEARNERS, plan, record.code)
    assert not is_publishable_record(
        record.model_copy(update={"manifests": ()}), study, plan, record.code
    )
    confirmation = plan.model_copy(update={"families": FamilySplit.CONFIRMATION})
    assert not is_publishable_record(record, study, confirmation, record.code)
    write_study_config(
        revised.replace("development_seeds: [31, 32,", "development_seeds: [30, 32,")
    )
    assert not is_publishable_record(record, study, plan, record.code)
    write_study_config(revised.replace("datasets: [ton_iot, gotham]", "datasets: [ton_iot]"))
    assert not is_publishable_record(record, study, plan, record.code)
    write_study_config(revised.replace("patrol_share: 0.15", "patrol_share: 0.16"))
    assert not is_publishable_record(record, study, plan, record.code)
