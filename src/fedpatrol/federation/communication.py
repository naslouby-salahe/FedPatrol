import numpy as np

from fedpatrol.config import study_config
from fedpatrol.federation.setup import RunRequest
from fedpatrol.types import (
    ByteCount,
    CellCount,
    CoordinationRule,
    FrozenRecord,
    HotCellSharing,
    ItemCount,
    Kibibytes,
    Method,
    SiteCount,
    Unit,
)


class SiteTraffic(FrozenRecord):
    coordination: ByteCount
    model: ByteCount


class RunSize(FrozenRecord):
    cells: CellCount
    parameters: ItemCount
    sites: SiteCount
    site_rounds: ItemCount


class RunTraffic(FrozenRecord):
    coordination_kibibytes: Kibibytes
    model_kibibytes: Kibibytes


def has_shared_hot_cells(request: RunRequest) -> bool:
    return request.options.sharing is HotCellSharing.SHARED and request.method in {
        Method.FEDPATROL,
        Method.PLANNED_PATROL,
        Method.LOCAL_PATROL,
        Method.RANDOM_PATROL,
        Method.CELL_COVERAGE,
    }


def _patrol_planning(request: RunRequest, cells: CellCount) -> ByteCount:
    numbers = np.dtype(np.float32).itemsize
    if (
        request.coordination is None
        or request.method is Method.LOCAL_ONLY
        or not request.options.patrol_share
    ):
        return ByteCount(0)
    match request.coordination:
        case CoordinationRule.UNCOORDINATED | CoordinationRule.UNIFORM:
            return ByteCount(0)
        case CoordinationRule.LINEAR:
            profile_and_budget, rates = cells + 1, cells
            return ByteCount(numbers * (profile_and_budget + rates))
        case _:
            steps = study_config().patrol.steps
            credits_sent, prices_received = (steps + 1) * cells, steps * cells
            chosen_step = np.dtype(np.uint32).itemsize
            return ByteCount(numbers * (credits_sent + prices_received) + chosen_step)


def _cell_reports(request: RunRequest, cells: CellCount) -> ByteCount:
    if not has_shared_hot_cells(request):
        return ByteCount(0)
    verdict_counts = 2 * cells * np.dtype(np.uint16).itemsize
    hot_mask = np.packbits(np.zeros(cells, dtype=np.bool_)).nbytes
    is_visit_driven = request.method is Method.CELL_COVERAGE
    visits = cells * np.dtype(np.uint32).itemsize if is_visit_driven else 0
    return ByteCount(verdict_counts + hot_mask + visits)


def traffic_per_round(request: RunRequest, size: RunSize) -> SiteTraffic:
    one_model = size.parameters * np.dtype(np.float32).itemsize
    flow_count = np.dtype(np.uint32).itemsize
    is_trained = request.method not in {Method.STATIC_MODEL, Method.LOCAL_ONLY}
    return SiteTraffic(
        coordination=ByteCount(
            _patrol_planning(request, size.cells) + _cell_reports(request, size.cells)
        ),
        model=ByteCount(2 * one_model + flow_count if is_trained else 0),
    )


def average_traffic(request: RunRequest, size: RunSize) -> RunTraffic:
    each_round = traffic_per_round(request, size)
    has_final = request.method is not Method.LOCAL_ONLY
    final_download = (
        size.parameters * np.dtype(np.float32).itemsize * size.sites if has_final else 0
    )
    model = each_round.model + final_download / size.site_rounds
    kibibyte = Unit.BYTES_PER_KIBIBYTE
    return RunTraffic(
        coordination_kibibytes=Kibibytes(each_round.coordination / kibibyte),
        model_kibibytes=Kibibytes(model / kibibyte),
    )
