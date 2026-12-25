import json
import sys

import pytest
from typer.testing import CliRunner

from fedpatrol import cli
from fedpatrol.cli import app, main
from fedpatrol.config import study_config, study_config_path
from fedpatrol.evaluation.outcomes import RunOutcome
from fedpatrol.evaluation.statistics import StudyPlan
from fedpatrol.experiment.gates import GateReports
from fedpatrol.experiment.studies import StudyResult
from fedpatrol.paths import (
    doctor_report_path,
    gate_report_path,
    prepared_manifest_path,
    published_table,
    raw_source,
)
from fedpatrol.types import (
    Attack,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    LogEvent,
    PublishedTable,
    Study,
    StudyName,
)
from tests.support.federation import shorten_study
from tests.support.outcomes import run_outcome
from tests.support.raw_data import every_host_flow, write_hosts
from tests.support.workspace import (
    reload_configuration,
    runtime_text,
    write_runtime_config,
    write_study_config,
)

DEBUG_LINE = '"level": "debug"'


def test_doctor_checks_every_dataset_and_writes_its_report() -> None:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert LogEvent.RESOURCE_SUMMARY in result.output
    assert LogEvent.TIMING in result.output
    assert json.loads(doctor_report_path().read_text())["datasets"] == list(Dataset)


def test_debug_steps_reach_the_console_only_when_asked_for() -> None:
    assert DEBUG_LINE not in CliRunner().invoke(app, ["doctor"]).output
    assert DEBUG_LINE in CliRunner().invoke(app, ["--verbosity", "debug", "doctor"]).output


def test_doctor_names_a_missing_dataset_and_writes_no_report() -> None:
    raw_source(Dataset.GOTHAM).rmdir()
    result = CliRunner().invoke(app, ["doctor"])
    assert isinstance(result.exception, DataIntegrityError)
    assert "Gotham2025" in str(result.exception)
    assert not doctor_report_path().exists()


@pytest.mark.parametrize("text", ["raw_sources: {}\n", "raw_sources: [\n", "unknown: 1\n"])
def test_an_invalid_study_file_is_rejected(text: str) -> None:
    write_study_config(text)
    assert isinstance(CliRunner().invoke(app, ["doctor"]).exception, ConfigurationError)


def test_main_ends_a_failed_run_with_one_readable_line(monkeypatch: pytest.MonkeyPatch) -> None:
    study_config_path().unlink()
    reload_configuration()
    monkeypatch.setattr(sys, "argv", ["fedpatrol", "doctor"])
    with pytest.raises(SystemExit, match=r"ConfigurationError: Invalid configuration"):
        main()


def test_an_invalid_runtime_value_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    write_runtime_config("report_every_seconds: .nan\n")
    monkeypatch.setattr(sys, "argv", ["fedpatrol", "doctor"])
    with pytest.raises(SystemExit, match=r"report_every_seconds"):
        main()


class _Recorder:
    def __init__(self) -> None:
        self.planned: list[StudyPlan] = []
        self.published: list[StudyName] = []
        self.finished: set[Study] = set(Study)

    def run(self, plan: StudyPlan) -> StudyResult:
        self.planned.append(plan)
        is_finished = any(plan.name.endswith(study) for study in self.finished)
        found = (run_outcome(plan.reference, plan.seeds[0]),) if is_finished else ()
        return StudyResult(plan=plan, outcomes=found)

    def publish(self, plan: StudyPlan, _outcomes: tuple[RunOutcome, ...]) -> None:
        self.published.append(plan.name)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setattr(cli, "run_study", recorder.run)
    monkeypatch.setattr(cli, "finished_study", recorder.run)
    monkeypatch.setattr(cli, "publish_study", recorder.publish)
    return recorder


def _run(*arguments: str) -> None:
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("study", Study)
def test_a_study_command_runs_and_publishes_its_development_plan(
    study: Study, recorder: _Recorder
) -> None:
    _run(study)
    (plan,) = recorder.planned
    assert plan.name == f"validation_{study}"
    assert plan.families is FamilySplit.VALIDATION
    assert plan.seeds == study_config().experiments.development_seeds
    assert recorder.published == [plan.name]


def test_study_filters_reach_the_plan(recorder: _Recorder) -> None:
    _run("detection", "--dataset", "nbaiot", "--attack", "boundary", "--families", "confirmation")
    (plan,) = recorder.planned
    assert (plan.datasets, plan.attacks) == ((Dataset.NBAIOT,), (Attack.BOUNDARY,))
    assert plan.name == "detection_nbaiot_boundary"
    assert plan.seeds == study_config().experiments.confirmation_seeds


def test_all_experiments_run_every_study_that_fits_the_filter(recorder: _Recorder) -> None:
    _run("experiments")
    assert recorder.published == [f"validation_{study}" for study in Study]
    recorder.published.clear()
    _run("experiments", "--dataset", "nbaiot")
    assert recorder.published == ["validation_detection_nbaiot"]


def test_results_publish_only_studies_with_finished_runs(recorder: _Recorder) -> None:
    recorder.finished = {Study.DETECTION, Study.BUDGETS}
    _run("results")
    assert len(recorder.planned) == len(Study)
    assert recorder.published == ["validation_detection", "validation_budgets"]


def test_prepare_stores_the_chosen_dataset_and_checks_it() -> None:
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))
    _run("prepare", "--dataset", "ton_iot")
    assert prepared_manifest_path(Dataset.TON_IOT).is_file()
    (report,) = GateReports.model_validate_json(gate_report_path().read_bytes()).reports
    assert report.dataset is Dataset.TON_IOT


def test_a_study_runs_from_raw_data_to_published_results() -> None:
    shorten_study()
    write_runtime_config(runtime_text({"workers": 1}))
    write_study_config(
        study_config_path()
        .read_text(encoding="utf-8")
        .replace(
            "development_seeds: [31, 32, 33, 34, 35, 36, 37, 38, 39, 40]",
            "development_seeds: [1, 2]",
        )
    )
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))
    _run("learners", "--dataset", "ton_iot", "--attack", "camouflage")
    study = StudyName("validation_learners_ton_iot_camouflage")
    runs = published_table(study, PublishedTable.RUNS).read_text().splitlines()
    assert len(runs) == 1 + 2 * 2
    comparisons = published_table(study, PublishedTable.COMPARISONS).read_text()
    assert "proximal_learner" in comparisons
    assert all(published_table(study, table).is_file() for table in PublishedTable)
