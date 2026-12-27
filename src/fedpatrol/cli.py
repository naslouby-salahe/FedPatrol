import os

import typer
from pydantic import TypeAdapter, ValidationError

from fedpatrol.config import runtime_settings, study_config
from fedpatrol.datasets.prepare import prepare_all
from fedpatrol.experiment.gates import check_gates, check_setup
from fedpatrol.experiment.studies import (
    StudyChoice,
    has_runs,
    save_study,
)
from fedpatrol.reporting.render import publish_results
from fedpatrol.runtime.execution import monitored_resources, record_run
from fedpatrol.runtime.logs import configure_logging, prune_run_logs, stage, timed_run
from fedpatrol.types import (
    Attack,
    ConfigurationError,
    Dataset,
    FamilySplit,
    FedPatrolError,
    LogVerbosity,
    Seed,
    Study,
)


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


@stage
def experiment(
    *,
    study: Study | None = None,
    dataset: Dataset | None = None,
    attack: Attack | None = None,
    families: FamilySplit = FamilySplit.VALIDATION,
) -> None:
    try:
        seed = TypeAdapter(Seed | None).validate_python(os.getenv("FEDPATROL_SEED") or None)
    except ValidationError as error:
        raise ConfigurationError("SEED must be a configured nonnegative integer") from error
    choice = StudyChoice(dataset=dataset, attack=attack, families=families, seed=seed)
    if study is not None:
        _ = save_study(study, choice)
        return
    matching = [item for item in Study if has_runs(item, choice)]
    if not matching:
        raise ConfigurationError(f"No study has runs for {choice}")
    for item in matching:
        _ = save_study(item, choice)


@stage
def results(families: FamilySplit = FamilySplit.VALIDATION) -> None:
    publish_results(families)


for _command in (doctor, prepare, experiment, results):
    app.command()(_command)


def main() -> None:
    try:
        app()
    except FedPatrolError as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
