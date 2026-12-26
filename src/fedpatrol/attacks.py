import math
from collections.abc import Sequence
from dataclasses import (
    dataclass,
)

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core.patrol import coverage_credit
from fedpatrol.learning import score_batch
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    BlendVector,
    CellCount,
    CellRates,
    CellVector,
    DetectionStrength,
    DetectionThreshold,
    DishonestCount,
    FamilyName,
    FlowCount,
    FlowMatrix,
    FrozenRecord,
    InvalidValueError,
    ModelBatch,
    RoundIndex,
    RowIndices,
    ScoreVector,
    SelectionMask,
    SiteCellMask,
    SiteCellMatrix,
    SiteCount,
    SiteIndex,
    SiteMask,
)


class Campaign(FrozenRecord):
    family: FamilyName
    start: RoundIndex
    victims: tuple[SiteIndex, ...]


class WindowArrivals(FrozenRecord):
    benign: FlowCount
    per_campaign: FlowCount
    known: FlowCount
    known_family: FamilyName | None


def schedule_campaigns(
    families: Sequence[FamilyName], sites: SiteCount, generator: np.random.Generator
) -> tuple[Campaign, ...]:
    settings = study_config().attacks.campaigns
    most_victims = (
        settings.most_victims_in_small_federation
        if sites < settings.small_federation_below
        else settings.most_victims
    )
    victim_count = max(1, min(sites // 2, most_victims))
    campaigns: list[Campaign] = []
    for family in families:
        start = generator.integers(settings.earliest_start, settings.latest_start, endpoint=True)
        is_victim = generator.permutation(sites) < victim_count
        victims = tuple(SiteIndex(site) for site in range(sites) if is_victim[site])
        campaigns.append(Campaign(family=family, start=RoundIndex(start.item()), victims=victims))
    return tuple(campaigns)


def steady_arrivals() -> WindowArrivals:
    settings = study_config().attacks.arrivals
    return WindowArrivals(
        benign=settings.window_flows,
        per_campaign=settings.flows_per_campaign,
        known=FlowCount(0),
        known_family=None,
    )


def burst_arrivals(round_index: RoundIndex, known_families: Sequence[FamilyName]) -> WindowArrivals:
    settings = study_config().attacks.arrivals
    if not settings.burst_starts <= round_index <= settings.burst_ends:
        return steady_arrivals()
    known = FlowCount(math.floor(settings.burst_known_share * settings.window_flows))
    return WindowArrivals(
        benign=FlowCount(max(settings.burst_fewest_benign, settings.window_flows - known)),
        per_campaign=settings.burst_flows_per_campaign,
        known=known,
        known_family=known_families[round_index % len(known_families)],
    )


def observe_credit(
    remembered: CellRates | None, rates: SiteCellMatrix, strength: DetectionStrength
) -> CellRates:
    current = np.sum(coverage_credit(rates, strength), axis=0)
    if remembered is None:
        return current
    memory = study_config().attacks.camouflage.credit_memory
    return memory * remembered + (1 - memory) * current


def camouflaged_rows(
    cells: CellVector, credit: CellRates, generator: np.random.Generator
) -> RowIndices:
    settings = study_config().attacks.camouflage
    kept = max(settings.fewest_kept, math.ceil(settings.kept_share * len(cells)))
    return np.lexsort((generator.random(len(cells)), credit[cells]))[:kept]


def dishonest_sites(
    sites: SiteCount, count: DishonestCount, generator: np.random.Generator
) -> SiteMask:
    if count > sites:
        raise InvalidValueError(f"{count} dishonest sites do not fit in {sites} sites")
    return generator.permutation(sites) < count


def overclaimed_cells(
    dishonest: SiteMask, attacked: Sequence[CellVector], cells: CellCount
) -> SiteCellMask:
    is_attacked = np.bincount(np.concatenate(attacked), minlength=cells) > 0
    return dishonest[:, None] & is_attacked


def add_false_counts(
    malicious: SiteCellMatrix, dishonest: SiteMask, generator: np.random.Generator
) -> SiteCellMatrix:
    claimed = generator.integers(np.size(malicious, axis=1), size=len(malicious))
    reported = malicious.copy()
    reported[dishonest, claimed[dishonest]] += study_config().attacks.false_malicious_flows
    return reported


@dataclass(frozen=True, slots=True)
class BlendingJob:
    flows: FlowMatrix
    benign: FlowMatrix
    threshold: DetectionThreshold
    generator: np.random.Generator
    local_threshold: DetectionThreshold | None


@dataclass(frozen=True, slots=True)
class BlendedFlows:
    flows: FlowMatrix
    evading: SelectionMask


@dataclass(frozen=True, slots=True)
class _Search:
    rows: RowIndices
    malicious: FlowMatrix
    partners: FlowMatrix
    too_little: BlendVector
    enough: BlendVector


def _targets(job: BlendingJob) -> tuple[DetectionThreshold, DetectionThreshold]:
    margin = study_config().attacks.boundary.margin
    shared = DetectionThreshold(job.threshold - margin)
    if job.local_threshold is None:
        return shared, shared
    return shared, DetectionThreshold(job.local_threshold - margin)


def _begin(job: BlendingJob, margins: ScoreVector) -> _Search:
    partners = job.benign[job.generator.integers(len(job.benign), size=len(job.flows))]
    rows = np.flatnonzero(margins >= 0)
    return _Search(
        rows=rows,
        malicious=job.flows[rows],
        partners=partners[rows],
        too_little=np.zeros(len(rows), dtype=np.float32),
        enough=np.full(len(rows), study_config().attacks.boundary.largest_blend, dtype=np.float32),
    )


def _middle(search: _Search) -> BlendVector:
    return ((search.too_little + search.enough) / 2).astype(np.float32)


def _blend(search: _Search, amount: BlendVector) -> FlowMatrix:
    share = amount[:, None]
    return ((1 - share) * search.malicious + share * search.partners).astype(np.float32)


def _narrow(search: _Search, margins: ScoreVector, middle: BlendVector) -> _Search:
    if not len(search.rows):
        return search
    detected = margins >= 0
    return _Search(
        rows=search.rows,
        malicious=search.malicious,
        partners=search.partners,
        too_little=np.where(detected, middle, search.too_little),
        enough=np.where(detected, search.enough, middle),
    )


def _finish(job: BlendingJob, search: _Search, margins: ScoreVector) -> BlendedFlows:
    flows = job.flows.copy()
    if len(search.rows):
        flows[search.rows] = _blend(search, search.enough)
    evading = np.ones(len(flows), dtype=np.bool_)
    if len(search.rows):
        evading[search.rows] = margins < 0
    return BlendedFlows(flows=flows, evading=evading)


def _score_active(
    models: Sequence[ModelBatch],
    flows: Sequence[FlowMatrix],
    targets: Sequence[tuple[DetectionThreshold, DetectionThreshold]],
) -> list[ScoreVector]:
    active = [index for index, matrix in enumerate(flows) if len(matrix)]
    margins: list[ScoreVector] = [np.empty(0, dtype=np.float64)] * len(flows)
    if not active:
        return margins
    sub_models = [batch[active] for batch in models]
    sub_flows = [flows[index] for index in active]
    by_model = [[scores.logits for scores in score_batch(batch, sub_flows)] for batch in sub_models]
    for offset, index in enumerate(active):
        pair = targets[index]
        shifted = [by_model[slot][offset] - pair[min(slot, 1)] for slot in range(len(models))]
        margins[index] = np.maximum.reduce(shifted)
    return margins


def _refine(
    models: Sequence[ModelBatch],
    searches: list[_Search],
    targets: Sequence[tuple[DetectionThreshold, DetectionThreshold]],
) -> list[_Search]:
    if not any(len(search.rows) for search in searches):
        return searches
    for _ in range(study_config().attacks.boundary.search_steps):
        middles = [_middle(search) for search in searches]
        blends = [_blend(search, middle) for search, middle in zip(searches, middles, strict=True)]
        current = _score_active(models, blends, targets)
        searches = [
            _narrow(search, margins, middle)
            for search, margins, middle in zip(searches, current, middles, strict=True)
        ]
    return searches


@step
def hug_boundary(
    models: Sequence[ModelBatch], jobs: Sequence[BlendingJob]
) -> tuple[BlendedFlows, ...]:
    targets = [_targets(job) for job in jobs]
    starting = _score_active(models, [job.flows for job in jobs], targets)
    searches = _refine(
        models,
        [_begin(job, margins) for job, margins in zip(jobs, starting, strict=True)],
        targets,
    )
    final = _score_active(models, [_blend(search, search.enough) for search in searches], targets)
    return tuple(
        _finish(job, search, margins)
        for job, search, margins in zip(jobs, searches, final, strict=True)
    )
