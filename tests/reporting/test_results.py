import csv
from pathlib import Path

import pytest

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunOutcome
from fedpatrol.reporting.results import missing_runs, publish_study
from fedpatrol.types import (
    Attack,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    LogEvent,
    Method,
    PublishedTable,
)
from tests.support.outcomes import planned_outcomes, run_outcome, small_plan
from tests.support.run_log import logged
from tests.support.workspace import REPOSITORY_STUDY, write_study_config

FOLDER = Path("results/detection")


@pytest.fixture(autouse=True)
def few_coarse_images() -> None:
    text = REPOSITORY_STUDY
    for published, reduced in (
        ("resolution: 300", "resolution: 40"),
        (
            "compared_measures: [missed_malware, novel_detection, matched_detection]",
            "compared_measures: [missed_malware]",
        ),
        ("    novel_detection: Detection at 5% false positives\n", ""),
        ("    matched_detection: Detection at matched 5% false positives\n", ""),
        ("    false_positive_rate: False positive rate\n", ""),
    ):
        assert published in text
        text = text.replace(published, reduced)
    write_study_config(text)


def _files() -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in FOLDER.iterdir()}


def _published(name: PublishedTable) -> list[dict[str, str]]:
    with (FOLDER / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_study_is_published_the_same_way_whatever_the_order_of_its_runs() -> None:
    plan = small_plan()
    runs = list(planned_outcomes(plan))
    publish_study(plan, runs)
    first = _files()
    publish_study(plan, runs[::-1])
    assert _files() == first
    measures = len(study_config().reporting.paper_measures)
    compared = len(study_config().statistics.compared_measures)
    assert len(first) == len(PublishedTable) + 2 * (measures + compared)
    assert not _published(PublishedTable.MISSING_RUNS)
    assert not logged(LogEvent.RUNS_MISSING)


def test_an_incomplete_condition_is_listed_and_not_compared() -> None:
    plan = small_plan().model_copy(update={"datasets": (Dataset.TON_IOT, Dataset.GOTHAM)})
    runs = [
        run
        for run in planned_outcomes(plan)
        if (run.dataset, run.method, run.seed) != (Dataset.GOTHAM, Method.LOCAL_PATROL, 2)
    ]
    publish_study(plan, runs)
    (gap,) = _published(PublishedTable.MISSING_RUNS)
    assert (gap["dataset"], gap["method"], gap["missing_seeds"]) == ("gotham", "local_patrol", "2")
    rows = _published(PublishedTable.COMPARISONS)
    assert {row["dataset"] for row in rows if row["p_value"] == "missing"} == {"gotham"}
    assert len([row for row in rows if row["dataset"] == "ton_iot"]) == 2
    assert [entry["missing"] for entry in logged(LogEvent.RUNS_MISSING)] == [1]


def test_a_condition_without_any_run_is_still_listed() -> None:
    plan = small_plan()
    wider = plan.model_copy(update={"attacks": (Attack.CAMOUFLAGE, Attack.BOUNDARY)})
    gaps = missing_runs(wider, list(planned_outcomes(plan)))
    assert [gap.treatment for gap in gaps] == list(plan.treatments)
    assert {gap.scenario.attack for gap in gaps} == {Attack.BOUNDARY}


def test_a_study_of_one_method_has_no_comparisons() -> None:
    plan = small_plan(Method.FEDPATROL)
    publish_study(plan, list(planned_outcomes(plan)))
    assert not _published(PublishedTable.COMPARISONS)
    assert not [name for name in _files() if "_comparison." in name]


@pytest.mark.parametrize(
    "stray",
    [
        run_outcome(Method.FEDPATROL, 9),
        run_outcome(Method.LOGO, 1),
        run_outcome(Method.FEDPATROL, 1).model_copy(update={"families": FamilySplit.CONFIRMATION}),
    ],
    ids=["seed", "method", "families"],
)
def test_runs_outside_the_plan_are_refused(stray: RunOutcome) -> None:
    with pytest.raises(DataIntegrityError, match="not part of"):
        publish_study(small_plan(), [stray])
    assert not FOLDER.exists()
