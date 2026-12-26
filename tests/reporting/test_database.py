import pytest

from fedpatrol.experiment.studies import StudyChoice, plan_study
from fedpatrol.reporting.database import (
    condition_label,
    csv_text,
    missing_runs,
    run_purpose,
    scenario_label,
    seed_ranges,
    treatment_label,
)
from fedpatrol.reporting.views import prepare_database
from fedpatrol.types import (
    Attack,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    LogEvent,
    Method,
    PublicationArea,
    RelationName,
    Seed,
    Study,
)
from tests.support import (
    TON_CAMOUFLAGE,
    logged,
    planned_outcomes,
    populate_all_studies,
    run_outcome,
    small_plan,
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


def test_prepare_database_populates_all_areas_and_rejects_mismatched_outcomes() -> None:
    import duckdb

    populate_all_studies(first_scenario_only=True)
    with duckdb.connect() as db:
        prepared = prepare_database(db, FamilySplit.VALIDATION)
    assert prepared.sources
    assert prepared.areas == set(PublicationArea)
    write_study_record(Study.DETECTION, (run_outcome(Method.FEDPATROL, 99),))
    with duckdb.connect() as db, pytest.raises(DataIntegrityError, match="do not match"):
        _ = prepare_database(db, FamilySplit.VALIDATION)
