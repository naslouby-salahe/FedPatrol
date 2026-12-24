import csv

import pytest

from fedpatrol.config import study_config
from fedpatrol.evaluation.statistics import compare_treatments, summarize
from fedpatrol.reporting.tables import (
    MissingRuns,
    comparisons_latex,
    comparisons_table,
    missing_runs_table,
    runs_table,
    scenario_label,
    seed_ranges,
    summary_latex,
    summary_table,
)
from fedpatrol.types import Dataset, FamilySplit, Measure, Method, Seed, TableText
from tests.support.outcomes import (
    TON_CAMOUFLAGE,
    planned_outcomes,
    run_outcome,
    small_plan,
    unchanged,
    uninspected,
)


def _rows(text: TableText) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines()))


@pytest.mark.parametrize(
    ("seeds", "text"),
    [((), "missing"), ((4,), "4"), ((3, 1, 2), "1-3"), ((1, 2, 5, 7, 8), "1-2, 5, 7-8")],
)
def test_seeds_are_listed_as_ranges(seeds: tuple[int, ...], text: str) -> None:
    assert seed_ranges([Seed(seed) for seed in seeds]) == text


def test_every_run_has_one_row_with_every_measure() -> None:
    plan = small_plan()
    rows = _rows(runs_table(plan, tuple(planned_outcomes(plan))))
    assert len(rows) == 9
    first = rows[0]
    assert (first["dataset"], first["attack"]) == ("ton_iot", "camouflage")
    assert (first["method"], first["seed"]) == ("fedpatrol", "1")
    assert first["runs"] == "development"
    assert float(first["missed_malware"]) == pytest.approx(0.103)
    assert first["evader_detection"] == "not measured"
    assert set(Measure) <= set(first)


def test_the_summary_table_states_the_seeds_and_marks_what_is_absent() -> None:
    plan = small_plan()
    runs = (uninspected(Method.FEDPATROL, 1), run_outcome(Method.LOCAL_PATROL, 2))
    rows = _rows(summary_table(plan, summarize(plan, runs)))
    missed = {row["method"]: row for row in rows if row["measure"] == "missed_malware"}
    assert missed["random_patrol"]["mean"] == "missing"
    assert missed["random_patrol"]["completed_seeds"] == "0"
    assert missed["fedpatrol"]["mean"] == "not measured"
    single = missed["local_patrol"]
    assert (single["mean"], single["standard_deviation"]) == ("0.1", "not available")
    assert (single["seeds"], single["planned_seeds"]) == ("2", "3")


def test_missing_runs_are_listed_with_their_seeds() -> None:
    plan = small_plan()
    gap = MissingRuns(
        scenario=TON_CAMOUFLAGE, treatment=unchanged(Method.LOCAL_PATROL), seeds=(Seed(2), Seed(3))
    )
    (row,) = _rows(missing_runs_table(plan, [gap]))
    assert (row["method"], row["missing_seeds"]) == ("local_patrol", "2-3")


def test_the_comparison_table_shows_every_comparison_and_withheld_condition() -> None:
    plan = small_plan()
    runs = tuple(planned_outcomes(plan))
    compared = compare_treatments(plan, runs, Measure.MISSED_MALWARE, ())
    rows = _rows(comparisons_table(plan, compared, []))
    assert [row["comparator"] for row in rows] == ["local_patrol", "random_patrol"]
    assert {row["direction"] for row in rows} == {"reference_better"}
    assert float(rows[0]["difference"]) == pytest.approx(-0.026)
    withheld = _rows(comparisons_table(plan, [], plan.contrasts))
    assert len(withheld) == 4
    assert {row["p_value"] for row in withheld} == {"missing"}
    assert {row["direction"] for row in withheld} == {"missing"}


def test_latex_tables_state_dataset_attack_seeds_and_kind_of_run() -> None:
    plan = small_plan()
    summaries = summarize(plan, tuple(planned_outcomes(plan)))
    text = summary_latex(plan, summaries)
    assert "{TON-IoT, camouflage attack, development runs, planned seeds 1-3. Mean" in text
    assert r"Detection at 5\% false positives" in text
    assert "FedPatrol & 3 of 3 & $0.106 \\pm 0.003$ [0.103, 0.109]" in text
    confirmed = plan.model_copy(update={"families": FamilySplit.CONFIRMATION})
    assert "confirmation runs" in summary_latex(confirmed, summaries)


def test_captions_of_a_secondary_dataset_say_what_it_cannot_support() -> None:
    note = study_config().reporting.secondary_datasets[Dataset.EDGE_IIOT]
    assert note not in summary_latex(small_plan(), summarize(small_plan(), []))
    plan = small_plan().model_copy(update={"datasets": (Dataset.EDGE_IIOT,)})
    assert note in summary_latex(plan, summarize(plan, []))
    assert note in comparisons_latex(plan, [], plan.contrasts)


def test_the_latex_comparison_reports_losses_and_the_size_of_the_family() -> None:
    plan = small_plan()
    runs = tuple(planned_outcomes(plan))
    compared = compare_treatments(plan, runs, Measure.NOVEL_DETECTION, ())
    text = comparisons_latex(plan, compared, [])
    assert "Holm-adjusted over the 2 comparisons" in text
    assert text.count("FedPatrol worse") == 2
    assert comparisons_latex(plan, [], plan.contrasts).count("Local patrol & missing") == 2
    assert not comparisons_latex(small_plan(Method.FEDPATROL), [], [])


def test_latex_tables_show_single_runs_absent_values_and_ties_plainly() -> None:
    plan = small_plan()
    runs = [uninspected(Method.FEDPATROL, 1), run_outcome(Method.LOCAL_PATROL, 1)]
    text = summary_latex(plan, summarize(plan, runs))
    assert "FedPatrol & 1 of 3 & not measured & $0.800$" in text
    assert "Local patrol & 1 of 3 & $0.100$ & $0.800$" in text
    assert "Random patrol & 0 of 3 & missing & missing" in text
    same = [run_outcome(method, seed) for method in plan.methods for seed in plan.seeds]
    ties = compare_treatments(plan, same, Measure.MISSED_MALWARE, ())
    assert comparisons_latex(plan, ties, []).count("& 1 & 1 & $+0.00$ & Equal") == 2


def test_a_scenario_is_named_by_its_labels() -> None:
    assert scenario_label(TON_CAMOUFLAGE) == "TON-IoT, camouflage attack"
