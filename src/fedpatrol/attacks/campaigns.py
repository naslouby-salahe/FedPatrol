import math
from collections.abc import Sequence

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core.game import coverage_credit
from fedpatrol.types import (
    CellRates,
    CellVector,
    DetectionStrength,
    FamilyName,
    FlowCount,
    FrozenRecord,
    RoundIndex,
    RowIndices,
    SiteCellMatrix,
    SiteCount,
    SiteIndex,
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
