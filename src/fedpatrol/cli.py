import typer

from fedpatrol.config import runtime_settings, study_config
from fedpatrol.datasets.prepare import prepare_all
from fedpatrol.experiment.checks import check_setup
from fedpatrol.experiment.gates import check_gates
from fedpatrol.experiment.studies import (
    StudyChoice,
    finished_study,
    has_runs,
    plan_study,
    run_study,
)
from fedpatrol.reporting.results import publish_study
from fedpatrol.runtime.logs import configure_logging, prune_run_logs, stage, timed_run
from fedpatrol.runtime.provenance import record_run
from fedpatrol.runtime.resources import monitored_resources
from fedpatrol.types import Attack, Dataset, FamilySplit, FedPatrolError, LogVerbosity, Study


@stage
def read_configuration() -> None:
    _ = runtime_settings()
    _ = study_config()


def prepare_run(context: typer.Context, verbosity: LogVerbosity = LogVerbosity.INFO) -> None:
    configure_logging(verbosity)
    read_configuration()
    prune_run_logs()
    _ = record_run()
    context.with_resource(monitored_resources())
    context.with_resource(timed_run())


app = typer.Typer(add_completion=False, no_args_is_help=True, callback=prepare_run)


@stage
def doctor() -> None:
    check_setup()


@stage
def prepare(dataset: Dataset | None = None) -> None:
    chosen = tuple(Dataset) if dataset is None else (dataset,)
    prepare_all(chosen)
    check_gates(chosen)


def _run_and_publish(study: Study, choice: StudyChoice) -> None:
    result = run_study(plan_study(study, choice))
    publish_study(result.plan, result.outcomes)


@stage
def detection(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.DETECTION, choice)


@stage
def components(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.COMPONENTS, choice)


@stage
def heterogeneity(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.HETEROGENEITY, choice)


@stage
def budgets(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.BUDGETS, choice)


@stage
def robustness(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.ROBUSTNESS, choice)


@stage
def learners(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.LEARNERS, choice)


@stage
def scaling(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    _run_and_publish(Study.SCALING, choice)


@stage
def experiments(
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    choice = StudyChoice(dataset=dataset, attack=attack, families=families)
    for study in Study:
        if has_runs(study, choice):
            _run_and_publish(study, choice)


@stage
def results(families: FamilySplit = FamilySplit.VALIDATION) -> None:
    choice = StudyChoice(dataset=None, attack=None, families=families)
    for study in Study:
        finished = finished_study(plan_study(study, choice))
        if finished.outcomes:
            publish_study(finished.plan, finished.outcomes)


for _command in (
    doctor,
    prepare,
    detection,
    components,
    heterogeneity,
    budgets,
    robustness,
    learners,
    scaling,
    experiments,
    results,
):
    app.command()(_command)


def main() -> None:
    try:
        app()
    except FedPatrolError as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
