import pytest

from fedpatrol.federation.communication import (
    RunSize,
    average_traffic,
    has_shared_hot_cells,
    traffic_per_round,
)
from fedpatrol.types import (
    CellCount,
    CoordinationRule,
    HotCellSharing,
    ItemCount,
    Method,
    SiteCount,
)
from tests.support.federation import run_options, run_request

SIZE = RunSize(
    cells=CellCount(64), parameters=ItemCount(1000), sites=SiteCount(8), site_rounds=ItemCount(160)
)
REPORTS = 2 * 64 * 2 + 8
MODEL = 2 * 4 * 1000 + 4


@pytest.mark.parametrize(
    ("method", "coordination", "model"),
    [
        (Method.FEDPATROL, REPORTS, MODEL),
        (Method.PLANNED_PATROL, REPORTS + 4 * (21 * 64 + 20 * 64) + 4, MODEL),
        (Method.LOCAL_PATROL, REPORTS, MODEL),
        (Method.CELL_COVERAGE, REPORTS + 4 * 64, MODEL),
        (Method.LOGO, 0, MODEL),
        (Method.LOCAL_ONLY, 0, 0),
        (Method.STATIC_MODEL, 0, 0),
    ],
)
def test_each_method_sends_only_what_it_needs(
    method: Method, coordination: int, model: int
) -> None:
    traffic = traffic_per_round(run_request(method), SIZE)
    assert (traffic.coordination, traffic.model) == (coordination, model)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"coordination": CoordinationRule.UNCOORDINATED}, REPORTS),
        ({"coordination": CoordinationRule.LINEAR}, REPORTS + 4 * (65 + 64)),
        ({"patrol_share": 0}, REPORTS),
        ({"sharing": HotCellSharing.WITHHELD}, 0),
        ({"coordination": CoordinationRule.LOG_ESCAPE}, REPORTS + 4 * 41 * 64 + 4),
    ],
)
def test_removed_parts_send_nothing(changes: dict[str, object], expected: int) -> None:
    request = run_request(options=run_options(**changes))
    assert traffic_per_round(request, SIZE).coordination == expected


def test_only_patrol_methods_share_hot_cells_and_only_when_allowed() -> None:
    sharing = {method for method in Method if has_shared_hot_cells(run_request(method))}
    assert sharing == {
        Method.FEDPATROL,
        Method.PLANNED_PATROL,
        Method.LOCAL_PATROL,
        Method.RANDOM_PATROL,
        Method.CELL_COVERAGE,
    }
    withheld = run_options(sharing=HotCellSharing.WITHHELD)
    assert not has_shared_hot_cells(run_request(options=withheld))


def test_the_average_adds_one_last_model_download_per_site() -> None:
    traffic = average_traffic(run_request(Method.LOCAL_PATROL), SIZE)
    assert traffic.coordination_kibibytes == pytest.approx(REPORTS / 1024)
    assert traffic.model_kibibytes == pytest.approx((MODEL + 4000 * 8 / 160) / 1024)
    local = average_traffic(run_request(Method.LOCAL_ONLY), SIZE)
    assert (local.coordination_kibibytes, local.model_kibibytes) == (0, 0)
