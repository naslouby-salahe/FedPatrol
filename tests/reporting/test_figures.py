import pytest

from fedpatrol.evaluation.statistics import compare_treatments, summarize
from fedpatrol.reporting.figures import comparison_chart, render_chart, summary_chart
from fedpatrol.types import FigureFormat, Measure, Method, TableEntry
from tests.support.outcomes import planned_outcomes, small_plan

MISSED = Measure.MISSED_MALWARE


def test_a_summary_chart_shows_every_planned_method_even_without_runs() -> None:
    plan = small_plan()
    present = [run for run in planned_outcomes(plan) if run.method is not Method.LOCAL_PATROL]
    chart = summary_chart(plan, summarize(plan, present), MISSED)
    (points,) = chart.panels.values()
    assert [point.treatment for point in points] == list(plan.treatments)
    assert [point.mean is None for point in points] == [False, True, False]
    assert [point.note for point in points] == [None, TableEntry.MISSING, None]
    assert chart.axis_label == "Missed malware"
    assert chart.baseline is None


def test_a_comparison_chart_shows_differences_around_zero() -> None:
    plan = small_plan()
    runs = tuple(planned_outcomes(plan))
    compared = compare_treatments(plan, runs, MISSED, ())
    chart = comparison_chart(plan, compared, MISSED)
    (points,) = chart.panels.values()
    assert [point.mean for point in points] == [item.difference for item in compared]
    assert chart.baseline == 0
    (withheld,) = comparison_chart(plan, [], MISSED).panels.values()
    assert [point.mean for point in withheld] == [None, None]
    assert {point.note for point in withheld} == {TableEntry.MISSING}


def test_a_mean_over_fewer_seeds_than_planned_says_so() -> None:
    plan = small_plan()
    runs = list(planned_outcomes(plan))[1:]
    (points,) = summary_chart(plan, summarize(plan, runs), MISSED).panels.values()
    assert [point.note for point in points] == ["2 of 3 seeds", None, None]


@pytest.mark.parametrize(
    ("extension", "start"), [(FigureFormat.PDF, b"%PDF"), (FigureFormat.PNG, b"\x89PNG")]
)
def test_the_same_chart_gives_the_same_file_without_tool_names(
    extension: FigureFormat, start: bytes
) -> None:
    plan = small_plan()
    runs = tuple(planned_outcomes(plan))
    chart = summary_chart(plan, summarize(plan, runs[3:]), MISSED)
    image = render_chart(chart, extension)
    assert image.startswith(start)
    assert render_chart(chart, extension) == image
    assert b"matplotlib" not in image.lower()
    assert b"CreationDate" not in image
