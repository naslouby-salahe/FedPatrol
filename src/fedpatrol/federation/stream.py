from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np

from fedpatrol.attacks.campaigns import (
    Campaign,
    burst_arrivals,
    camouflaged_rows,
    schedule_campaigns,
    steady_arrivals,
)
from fedpatrol.attacks.dishonesty import dishonest_sites, overclaimed_cells
from fedpatrol.config import study_config
from fedpatrol.federation.setup import FederationSetup, FlowPool, RunRequest
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    CampaignIndex,
    CampaignLabels,
    CellRates,
    CellVector,
    FlowCount,
    FlowMatrix,
    LabelVector,
    RoundIndex,
    Seed,
    Share,
    SiteCellMask,
    SiteCount,
    SiteMask,
    SiteVector,
)


@dataclass(frozen=True, slots=True)
class Randomness:
    schedule: np.random.Generator
    arrivals: np.random.Generator
    evasion: np.random.Generator
    dropout: np.random.Generator
    noise: np.random.Generator
    reports: np.random.Generator
    selection: np.random.Generator
    training: np.random.Generator


@dataclass(frozen=True, slots=True)
class Window:
    flows: FlowMatrix
    cells: CellVector
    malicious: LabelVector
    campaigns: CampaignLabels


@dataclass(frozen=True, slots=True)
class StreamMoment:
    round_index: RoundIndex
    observed_credit: CellRates | None


@dataclass(frozen=True, slots=True)
class RunStream:
    request: RunRequest
    setup: FederationSetup
    campaigns: tuple[Campaign, ...]
    dishonest: SiteMask
    budgets: SiteVector


def open_randomness(seed: Seed) -> Randomness:
    streams = np.random.SeedSequence(seed).spawn(len(fields(Randomness)))
    return Randomness(*map(np.random.default_rng, streams))


def site_budgets(request: RunRequest, sites: SiteCount) -> SiteVector:
    settings = study_config().federation
    spread = request.options.budget_spread
    budgets = request.options.budget * np.linspace(1 - spread, 1 + spread, sites)
    return np.clip(budgets, settings.smallest_budget, settings.largest_budget)


def open_stream(
    request: RunRequest, setup: FederationSetup, generator: np.random.Generator
) -> RunStream:
    return RunStream(
        request=request,
        setup=setup,
        campaigns=schedule_campaigns(tuple(setup.novel.stream), setup.site_count, generator),
        dishonest=dishonest_sites(setup.site_count, request.options.dishonest_sites, generator),
        budgets=site_budgets(request, setup.site_count),
    )


def present_sites(sites: SiteCount, dropout: Share, generator: np.random.Generator) -> SiteMask:
    return generator.permutation(sites) >= round(dropout * sites)


def claims_in_attacked_cells(
    stream: RunStream, present: SiteMask, windows: Sequence[Window]
) -> SiteCellMask:
    attacked = [window.cells[window.campaigns >= 0] for window in windows]
    cells = stream.setup.codebook.cell_count
    return overclaimed_cells(stream.dishonest[present], attacked, cells)


def _campaign_pools(
    stream: RunStream, moment: StreamMoment, generator: np.random.Generator
) -> list[FlowPool | None]:
    credit = moment.observed_credit
    pools: list[FlowPool | None] = []
    for campaign in stream.campaigns:
        pool = stream.setup.novel.stream[campaign.family]
        if campaign.start > moment.round_index:
            pools.append(None)
        elif stream.request.attack is Attack.CAMOUFLAGE and credit is not None:
            pools.append(pool.take(camouflaged_rows(pool.cells, credit, generator)))
        else:
            pools.append(pool)
    return pools


def _pick(pool: FlowPool, count: FlowCount, generator: np.random.Generator) -> FlowPool:
    return pool.take(generator.integers(len(pool.cells), size=count))


def _mixed(
    benign: FlowPool,
    known: Sequence[FlowPool],
    novel: Mapping[CampaignIndex, FlowPool],
    generator: np.random.Generator,
) -> Window:
    parts = [benign, *known, *novel.values()]
    unclaimed = sum(len(pool.cells) for pool in (benign, *known))
    claimed = [np.full(len(pool.cells), campaign) for campaign, pool in novel.items()]
    campaigns = np.concatenate([np.full(unclaimed, -1), *claimed])
    order = generator.permutation(len(campaigns))
    return Window(
        flows=np.concatenate([pool.flows for pool in parts])[order],
        cells=np.concatenate([pool.cells for pool in parts])[order],
        malicious=order >= len(benign.cells),
        campaigns=campaigns[order],
    )


@step
def draw_windows(
    stream: RunStream, moment: StreamMoment, randomness: Randomness
) -> tuple[Window, ...]:
    generator = randomness.arrivals
    known = stream.setup.known.stream
    is_bursty = stream.request.options.arrivals is ArrivalPattern.BURSTS
    arrivals = burst_arrivals(moment.round_index, tuple(known)) if is_bursty else steady_arrivals()
    flooding = [] if arrivals.known_family is None else [known[arrivals.known_family]]
    pools = _campaign_pools(stream, moment, randomness.evasion)
    windows: list[Window] = []
    for site, pool in enumerate(stream.setup.benign):
        benign = _pick(pool, arrivals.benign, generator)
        flood = [_pick(source, arrivals.known, generator) for source in flooding]
        novel = {
            CampaignIndex(index): _pick(source, arrivals.per_campaign, generator)
            for index, source in enumerate(pools)
            if source is not None and site in stream.campaigns[index].victims
        }
        windows.append(_mixed(benign, flood, novel, generator))
    return tuple(windows)
