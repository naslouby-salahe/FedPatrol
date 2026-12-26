import hashlib
import math
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    fields,
)
from typing import Self

import numpy as np
from pydantic import model_validator

from fedpatrol.attacks import (
    Campaign,
    burst_arrivals,
    camouflaged_rows,
    dishonest_sites,
    overclaimed_cells,
    schedule_campaigns,
    steady_arrivals,
)
from fedpatrol.config import (
    CellSettings,
    DatasetSettings,
    FirstModelSettings,
    LearningSettings,
    ScalingSettings,
    study_config,
)
from fedpatrol.core.cells import (
    Codebook,
    FlowScaler,
    fit_codebook,
    fit_scaler,
)
from fedpatrol.datasets.flows import (
    PreparedDataset,
    SiteFlows,
)
from fedpatrol.datasets.prepare import (
    device_sites,
    mixed_sites,
    prepare_dataset,
)
from fedpatrol.learning import (
    TrainingJob,
    TrainingPlan,
    Verdicts,
    average_models,
    initial_weights,
    train_batch,
)
from fedpatrol.runtime.execution import reuse_arrays
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    AlertRule,
    ArrayName,
    ArrivalPattern,
    Attack,
    BudgetShare,
    CachedStage,
    CalibrationRule,
    CampaignIndex,
    CampaignLabels,
    CellRadius,
    CellRates,
    CellVector,
    Concentration,
    ConfigurationError,
    CoordinationRule,
    DataIntegrityError,
    Dataset,
    DishonestCount,
    FamilyName,
    FamilySplit,
    FeatureCount,
    FileDigest,
    FlowCount,
    FlowMatrix,
    FrozenRecord,
    HotCellSharing,
    InvalidValueError,
    LabelVector,
    LearnerRule,
    LocalModelRule,
    Method,
    ModelWeights,
    OodRule,
    Proximity,
    PursuitRule,
    RoundIndex,
    RowIndices,
    Seed,
    Share,
    SiteCellMask,
    SiteCount,
    SiteMask,
    SiteVector,
    StartingArray,
    StoredArray,
    TextEncoding,
    UpdateRule,
    VerdictDelay,
)


class SiteLayout(FrozenRecord):
    dataset: Dataset
    concentration: Concentration | None
    site_count: SiteCount | None


class RunOptions(FrozenRecord):
    budget: BudgetShare
    budget_spread: Share
    coordination: CoordinationRule
    sharing: HotCellSharing
    patrol_share: Share
    pursuit: PursuitRule
    ood: OodRule
    alert: AlertRule
    anchor_share: Share
    distance_share: Share
    calibration: CalibrationRule
    updates: UpdateRule
    learner: LearnerRule
    proximity: Proximity
    arrivals: ArrivalPattern
    verdict_delay: VerdictDelay
    wrong_verdicts: Share
    dropout: Share
    dishonest_sites: DishonestCount

    @model_validator(mode="after")
    def proximal_training_gets_its_verdicts_at_once(self) -> Self:
        if self.verdict_delay and self.learner in {
            LearnerRule.PROXIMAL,
            LearnerRule.PROXIMAL_REPLAY,
        }:
            raise ValueError("proximal training needs the verdicts of the current window")
        return self


class RunRequest(FrozenRecord):
    layout: SiteLayout
    method: Method
    attack: Attack
    families: FamilySplit
    seed: Seed
    options: RunOptions

    @model_validator(mode="after")
    def validate_updates(self) -> Self:
        if self.options.updates is UpdateRule.LOCAL and (
            self.method is not Method.FEDPATROL
            or self.local_model is not LocalModelRule.SEPARATE
            or self.options.learner is not LearnerRule.BUFFERED
        ):
            raise ValueError("Local updates require FedPatrol with a separate buffered learner")
        return self

    @property
    def has_local_updates(self) -> bool:
        return self.method is Method.LOCAL_ONLY or self.options.updates is UpdateRule.LOCAL

    @property
    def coordination(self) -> CoordinationRule | None:
        match self.method:
            case Method.FEDPATROL | Method.LOCAL_ONLY:
                return self.options.coordination
            case Method.PLANNED_PATROL:
                return CoordinationRule.LOG_ESCAPE
            case _:
                return None

    @property
    def local_model(self) -> LocalModelRule | None:
        match self.method:
            case Method.KAFAL | Method.FEDMADS:
                return LocalModelRule.LATEST
            case Method.LOGO | Method.IFAL | Method.LOCAL_ONLY:
                return LocalModelRule.SEPARATE
            case Method.FEDPATROL | Method.PLANNED_PATROL:
                is_alone = self.options.pursuit is PursuitRule.SHARED_MODEL
                return None if is_alone else LocalModelRule.SEPARATE
            case _:
                return None


@dataclass(frozen=True, slots=True)
class FlowPool:
    flows: FlowMatrix
    cells: CellVector

    def take(self, rows: RowIndices) -> "FlowPool":
        return FlowPool(self.flows[rows], self.cells[rows])


@dataclass(frozen=True, slots=True)
class AttackRows:
    stream: Mapping[FamilyName, FlowPool]
    evaluation: Mapping[FamilyName, FlowMatrix]


@dataclass(frozen=True, slots=True)
class FederationSetup:
    sites: tuple[SiteFlows, ...]
    benign: tuple[FlowPool, ...]
    codebook: Codebook
    first_weights: ModelWeights
    first_labels: tuple[Verdicts, ...]
    buffer_starts: tuple[Verdicts, ...]
    known: AttackRows
    novel: AttackRows

    @property
    def site_count(self) -> SiteCount:
        return SiteCount(len(self.sites))


class StartInputs(FrozenRecord):
    data: FileDigest
    layout: SiteLayout
    seed: Seed
    datasets: DatasetSettings
    scaling: ScalingSettings
    cells: CellSettings
    learning: LearningSettings
    first_model: FirstModelSettings


@dataclass(frozen=True, slots=True)
class _StartingPoint:
    scaler: FlowScaler
    codebook: Codebook
    weights: ModelWeights


@dataclass(frozen=True, slots=True)
class _DividedRows:
    first: Mapping[FamilyName, FlowMatrix]
    second: Mapping[FamilyName, FlowMatrix]


def standard_options() -> RunOptions:
    settings = study_config()
    return RunOptions(
        budget=settings.federation.budget,
        budget_spread=Share(0),
        coordination=CoordinationRule.UNIFORM,
        sharing=HotCellSharing.SHARED,
        patrol_share=settings.patrol.patrol_share,
        pursuit=PursuitRule.PRIORITY_CLUSTERED,
        ood=OodRule.LOCAL_MANIFOLD,
        alert=AlertRule.VERDICT_MEMORY,
        anchor_share=settings.detection.anchor_share,
        distance_share=settings.detection.distance_share,
        calibration=CalibrationRule.CURVED,
        updates=UpdateRule.FEDERATED,
        learner=LearnerRule.BUFFERED,
        proximity=Proximity(0),
        arrivals=ArrivalPattern.STEADY,
        verdict_delay=VerdictDelay(0),
        wrong_verdicts=Share(0),
        dropout=Share(0),
        dishonest_sites=DishonestCount(0),
    )


@step
def load_sites(layout: SiteLayout, seed: Seed) -> PreparedDataset:
    if layout.site_count is None:
        return prepare_dataset(layout.dataset)
    if layout.dataset is Dataset.TON_IOT and layout.concentration is not None:
        return mixed_sites(layout.concentration, seed, layout.site_count)
    if layout.dataset is Dataset.GOTHAM and layout.concentration is None:
        return device_sites(layout.site_count)
    raise ConfigurationError(f"{layout.dataset} has no sites laid out as {layout}")


def _divide(
    attacks: Mapping[FamilyName, FlowMatrix], share: Share, generator: np.random.Generator
) -> _DividedRows:
    shuffled = {family: generator.permutation(rows) for family, rows in attacks.items()}
    ends = {family: math.ceil(share * len(rows)) for family, rows in shuffled.items()}
    return _DividedRows(
        first={family: rows[: ends[family]] for family, rows in shuffled.items()},
        second={family: rows[ends[family] :] for family, rows in shuffled.items()},
    )


def _labelled(benign: FlowMatrix, malicious: FlowMatrix) -> Verdicts:
    count = len(benign) + len(malicious)
    return Verdicts(
        flows=np.concatenate([benign, malicious]),
        labels=np.arange(count) >= len(benign),
        inclusion=np.ones(count),
    )


def _first_labels(
    pools: Sequence[FlowMatrix], known: FlowMatrix, seed: Seed
) -> tuple[Verdicts, ...]:
    settings = study_config().federation.first_model
    labelled: list[Verdicts] = []
    for site, benign in enumerate(pools, start=1):
        wanted = math.floor(settings.known_flows_per_benign * len(benign))
        order = np.random.default_rng([seed, site]).permutation(len(known))
        rows = order[: max(settings.fewest_known_flows, wanted)]
        labelled.append(_labelled(benign, known[rows]))
    return tuple(labelled)


def draw_seed(generator: np.random.Generator) -> Seed:
    return Seed(generator.integers(np.iinfo(np.int32).max).item())


def _train_first_model(labelled: Sequence[Verdicts], seed: Seed) -> ModelWeights:
    settings = study_config().federation.first_model
    features = FeatureCount(np.size(labelled[0].flows, axis=1))
    start = np.repeat(initial_weights(features, seed)[np.newaxis], len(labelled), axis=0)
    generator = np.random.default_rng(seed)
    trained = train_batch(
        start,
        [TrainingJob(verdicts, draw_seed(generator)) for verdicts in labelled],
        TrainingPlan(
            epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            proximity=Proximity(0),
            inclusion_power=Share(0),
        ),
    )
    return average_models(tuple(trained), [FlowCount(len(verdicts)) for verdicts in labelled])


def _starting_arrays(
    sites: Sequence[SiteFlows], known: FlowMatrix, seed: Seed
) -> dict[ArrayName, StoredArray]:
    scaler = fit_scaler([site.bootstrap for site in sites])
    pools = [scaler.apply(site.bootstrap) for site in sites]
    codebook = fit_codebook(pools, seed)
    labelled = _first_labels(pools, scaler.apply(known), seed)
    return {
        ArrayName(StartingArray.CENTRE): scaler.centre,
        ArrayName(StartingArray.SPREAD): scaler.spread,
        ArrayName(StartingArray.WEIGHTS): _train_first_model(labelled, seed),
        ArrayName(StartingArray.CENTROIDS): codebook.centroids,
        ArrayName(StartingArray.CORE_RADIUS): np.array([codebook.core_radius], dtype=np.float64),
    }


def _starting_point(arrays: Mapping[ArrayName, StoredArray]) -> _StartingPoint:
    parts = {
        name: arrays[ArrayName(name)].astype(np.float32)
        for name in StartingArray
        if name is not StartingArray.CORE_RADIUS
    }
    radius = arrays[ArrayName(StartingArray.CORE_RADIUS)].astype(np.float64)
    return _StartingPoint(
        scaler=FlowScaler(parts[StartingArray.CENTRE], parts[StartingArray.SPREAD]),
        codebook=Codebook(parts[StartingArray.CENTROIDS], CellRadius(radius.item())),
        weights=parts[StartingArray.WEIGHTS],
    )


def _scaled_site(site: SiteFlows, scaler: FlowScaler) -> SiteFlows:
    return SiteFlows(
        name=site.name,
        bootstrap=scaler.apply(site.bootstrap),
        threshold=scaler.apply(site.threshold),
        stream=scaler.apply(site.stream),
        test=scaler.apply(site.test),
    )


def _with_cells(flows: FlowMatrix, codebook: Codebook) -> FlowPool:
    return FlowPool(flows, codebook.assign(flows))


def _attack_rows(rows: _DividedRows, start: _StartingPoint) -> AttackRows:
    return AttackRows(
        stream={
            family: _with_cells(start.scaler.apply(flows), start.codebook)
            for family, flows in rows.first.items()
        },
        evaluation={family: start.scaler.apply(flows) for family, flows in rows.second.items()},
    )


def _chosen_families(prepared: PreparedDataset, families: FamilySplit) -> tuple[FamilyName, ...]:
    is_final = families is FamilySplit.CONFIRMATION
    chosen = prepared.test_families if is_final else prepared.validation_families
    if not chosen or not prepared.known_families:
        raise DataIntegrityError(f"{prepared.dataset} lacks known or {families} families")
    return chosen


def data_digest(prepared: PreparedDataset) -> FileDigest:
    combined = hashlib.sha256()
    named = [
        (site.name, flows)
        for site in prepared.sites
        for flows in (site.bootstrap, site.threshold, site.stream, site.test)
    ]
    roles = (prepared.known_families, prepared.validation_families, prepared.test_families)
    combined.update(f"{prepared.dataset} {roles}".encode(TextEncoding.UTF8))
    for name, flows in (*named, *prepared.attacks.items()):
        combined.update(f"{name} {flows.shape} {flows.dtype}".encode(TextEncoding.UTF8))
        combined.update(np.ascontiguousarray(flows))
    return FileDigest(combined.hexdigest())


def _start_inputs(prepared: PreparedDataset, layout: SiteLayout, seed: Seed) -> StartInputs:
    settings = study_config()
    return StartInputs(
        data=data_digest(prepared),
        layout=layout,
        seed=seed,
        datasets=settings.datasets,
        scaling=settings.scaling,
        cells=settings.cells,
        learning=settings.learning,
        first_model=settings.federation.first_model,
    )


def _buffer_starts(
    sites: Sequence[SiteFlows], known: Mapping[FamilyName, FlowPool]
) -> tuple[Verdicts, ...]:
    settings = study_config().federation.buffer_start
    per_family = max(1, settings.known_flows // len(known))
    malicious = np.concatenate([pool.flows[:per_family] for pool in known.values()])
    return tuple(_labelled(site.bootstrap[: settings.benign_flows], malicious) for site in sites)


@step
def set_up_federation(
    prepared: PreparedDataset, layout: SiteLayout, seed: Seed, families: FamilySplit
) -> FederationSetup:
    if layout.dataset is not prepared.dataset:
        raise InvalidValueError(f"{prepared.dataset} was given for a {layout.dataset} run")
    settings = study_config().federation
    generator = np.random.default_rng(seed)
    known = _divide(
        {family: prepared.attacks[family] for family in prepared.known_families},
        settings.first_model.known_share,
        generator,
    )
    novel = _divide(
        {family: prepared.attacks[family] for family in _chosen_families(prepared, families)},
        settings.novel_stream_share,
        generator,
    )
    known_pool = np.concatenate(list(known.first.values()))
    start = _starting_point(
        reuse_arrays(
            CachedStage.STARTING_POINTS,
            _start_inputs(prepared, layout, seed),
            lambda: _starting_arrays(prepared.sites, known_pool, seed),
        )
    )
    sites = tuple(_scaled_site(site, start.scaler) for site in prepared.sites)
    known_rows = _attack_rows(known, start)
    return FederationSetup(
        sites=sites,
        benign=tuple(_with_cells(site.stream, start.codebook) for site in sites),
        codebook=start.codebook,
        first_weights=start.weights,
        first_labels=_first_labels(
            [site.bootstrap for site in sites], start.scaler.apply(known_pool), seed
        ),
        buffer_starts=_buffer_starts(sites, known_rows.stream),
        known=known_rows,
        novel=_attack_rows(novel, start),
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
    return generator.permutation(sites) >= round(dropout.of(sites))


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
