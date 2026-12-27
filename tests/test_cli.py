import json
import sys

import pytest
from typer.testing import CliRunner

from fedpatrol import cli
from fedpatrol.cli import app, main
from fedpatrol.config import study_config, study_config_path
from fedpatrol.experiment.gates import GateReports
from fedpatrol.experiment.studies import StudyChoice, StudyRecord, plan_study
from fedpatrol.paths import (
    doctor_report_path,
    experiment_source_files,
    gate_report_path,
    prepared_manifest_path,
    publication_file,
    published_root,
    raw_source,
    study_report_path,
)
from fedpatrol.reporting.catalog import library
from fedpatrol.runtime.execution import experiment_fingerprint, sources_fingerprint
from fedpatrol.types import (
    Attack,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    LogEvent,
    PaperFile,
    Seed,
    Study,
)
from tests.support import (
    every_host_flow,
    reload_configuration,
    run_outcome,
    runtime_text,
    shorten_study,
    write_hosts,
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
        self.saved: list[tuple[Study, StudyChoice]] = []
        self.published: list[FamilySplit] = []

    def save(self, study: Study, choice: StudyChoice) -> StudyRecord:
        self.saved.append((study, choice))
        plan = plan_study(study, choice)
        return StudyRecord(
            study=study,
            plan=plan,
            outcomes=(run_outcome(plan.reference, plan.seeds[0]),),
            study_config=experiment_fingerprint(),
            code=sources_fingerprint(experiment_source_files()),
            manifests=(),
        )

    def publish(self, families: FamilySplit = FamilySplit.VALIDATION) -> None:
        self.published.append(families)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setattr(cli, "save_study", recorder.save)
    monkeypatch.setattr(cli, "publish_results", recorder.publish)
    return recorder


def _run(*arguments: str) -> None:
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output


def test_experiment_runs_one_study_or_every_matching_study(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FEDPATROL_SEED", "201")
    _run(
        "experiment",
        "--study",
        "detection",
        "--dataset",
        "nbaiot",
        "--attack",
        "boundary",
        "--families",
        "confirmation",
    )
    assert recorder.saved == [
        (
            Study.DETECTION,
            StudyChoice(
                dataset=Dataset.NBAIOT,
                attack=Attack.BOUNDARY,
                families=FamilySplit.CONFIRMATION,
                seed=Seed(201),
            ),
        )
    ]
    recorder.saved.clear()
    monkeypatch.delenv("FEDPATROL_SEED")
    _run("experiment")
    assert [study for study, _ in recorder.saved] == list(Study)
    recorder.saved.clear()
    _run("experiment", "--dataset", "nbaiot")
    assert [study for study, _ in recorder.saved] == [
        Study.DETECTION,
        Study.COMPONENTS,
        Study.BUDGETS,
        Study.ROBUSTNESS,
    ]


def test_results_publishes_the_chosen_split(recorder: _Recorder) -> None:
    _run("results")
    _run("results", "--families", "confirmation")
    assert recorder.published == [FamilySplit.VALIDATION, FamilySplit.CONFIRMATION]


def test_prepare_stores_the_chosen_dataset_and_checks_it() -> None:
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))
    _run("prepare", "--dataset", "ton_iot")
    assert prepared_manifest_path(Dataset.TON_IOT).is_file()
    (report,) = GateReports.model_validate_json(gate_report_path().read_bytes()).reports
    assert report.dataset is Dataset.TON_IOT


def test_experiment_writes_outputs_and_results_publishes_results_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    for seed in ("2", "1"):
        monkeypatch.setenv("FEDPATROL_SEED", seed)
        _run(
            "experiment",
            "--study",
            "learners",
            "--dataset",
            "ton_iot",
            "--attack",
            "camouflage",
        )
    saved = StudyRecord.model_validate_json(
        study_report_path(FamilySplit.VALIDATION, Study.LEARNERS).read_bytes()
    )
    assert {item.seed for item in saved.outcomes} == {1, 2}
    assert len(saved.outcomes) == len(saved.plan.treatments) * len(saved.plan.seeds)
    assert study_report_path(FamilySplit.VALIDATION, Study.LEARNERS).is_file()
    assert not published_root(FamilySplit.VALIDATION).exists()
    style_path = publication_file(PaperFile.STYLE)
    style_path.write_text(
        style_path.read_text(encoding="utf-8").replace("savefig.dpi: 360", "savefig.dpi: 40"),
        encoding="utf-8",
    )
    catalog = library()
    trimmed = catalog.model_copy(
        update={
            "figures": [
                chart
                for chart in catalog.figures
                if chart.name in {"system_overview", "learner_comparison"}
            ],
            "tables": [
                table
                for table in catalog.tables
                if table.name in {"learners_runs", "learners_summary"}
            ],
        }
    )
    publication_file(PaperFile.CATALOG).write_text(trimmed.model_dump_json(), encoding="utf-8")
    _run("results")
    assert (
        published_root(FamilySplit.VALIDATION) / "tables" / "learners" / "learners_runs.csv"
    ).is_file()
    assert (
        published_root(FamilySplit.VALIDATION) / "tables" / "learners" / "learners_summary.tex"
    ).is_file()
    assert (
        published_root(FamilySplit.VALIDATION) / "figures" / "learners" / "learner_comparison.pdf"
    ).is_file()
    assert (
        published_root(FamilySplit.VALIDATION) / "figures" / "methodology" / "system_overview.svg"
    ).is_file()


@pytest.mark.parametrize("seed", ["unplanned", "201", "42", "-1"])
def test_invalid_validation_seed_never_starts_a_study(
    seed: str, recorder: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FEDPATROL_SEED", seed)
    result = CliRunner().invoke(app, ["experiment"])
    assert isinstance(result.exception, ConfigurationError)
    assert not recorder.saved
