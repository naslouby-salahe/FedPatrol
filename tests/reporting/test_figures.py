import re
from unittest.mock import patch

import pytest

from fedpatrol.evaluation.statistics import compare_treatments, summarize
from fedpatrol.reporting.figures import (
    IntervalChart,
    comparison_chart,
    render_charts,
    summary_chart,
)
from fedpatrol.types import FigureColor, FigureFormat, Measure, Method, TableEntry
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
def test_the_same_chart_gives_the_same_undated_file(extension: FigureFormat, start: bytes) -> None:
    plan = small_plan()
    runs = tuple(planned_outcomes(plan))
    chart = summary_chart(plan, summarize(plan, runs[3:]), MISSED)
    image = render_charts(chart)[extension]
    assert image.startswith(start)
    assert render_charts(chart)[extension] == image
    assert b"CreationDate" not in image


def _drawn_text(chart: IntervalChart) -> str:
    with (
        patch("vl_convert.svg_to_pdf", side_effect=str.encode),
        patch("vl_convert.svg_to_png", return_value=b""),
    ):
        return render_charts(chart)[FigureFormat.PDF].decode()


def test_ticks_are_round_numbers_that_cover_every_value() -> None:
    plan = small_plan()
    drawn = _drawn_text(summary_chart(plan, summarize(plan, [*planned_outcomes(plan)]), MISSED))
    ticks = [float(found.group(1)) for found in re.finditer(r">(-?\d+\.\d+)<", drawn)]
    assert ticks == [0.10, 0.12, 0.14, 0.16, 0.18]


def test_differences_are_drawn_against_a_zero_line() -> None:
    plan = small_plan()
    compared = compare_treatments(plan, tuple(planned_outcomes(plan)), MISSED, ())
    drawn = _drawn_text(comparison_chart(plan, compared, MISSED))
    assert drawn.count(f'stroke="{FigureColor.TEXT}"') == 1
    assert ">0.00<" in drawn
    assert "-0.00" not in drawn


def test_a_chart_without_any_run_can_still_be_drawn() -> None:
    plan = small_plan()
    drawn = _drawn_text(summary_chart(plan, summarize(plan, []), MISSED))
    assert drawn.count(f">{TableEntry.MISSING}<") == len(plan.treatments)
