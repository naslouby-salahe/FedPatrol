from collections.abc import Sequence
from dataclasses import dataclass

from fedpatrol.config import (
    AttackSettings,
    BaselineSettings,
    CellSettings,
    DatasetSettings,
    DetectionSettings,
    FederationSettings,
    HotCellSettings,
    LearningSettings,
    PatrolSettings,
    PursuitSettings,
    ScalingSettings,
    study_config,
)
from fedpatrol.evaluation.outcomes import (
    DetectionQuality,
    InspectionQuality,
    RunCondition,
    RunOutcome,
)
from fedpatrol.federation.assessment import TrainedModel, assess_centralized, assess_models
from fedpatrol.federation.rounds import FederatedRun, complete_rounds
from fedpatrol.federation.setup import (
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    data_digest,
    load_sites,
    set_up_federation,
)
from fedpatrol.paths import every_source_file
from fedpatrol.runtime.logs import stage, step
from fedpatrol.runtime.parallel import run_in_processes
from fedpatrol.runtime.reuse import cached_records, results_bound_to_code, reuse
from fedpatrol.runtime.storage import sources_fingerprint
from fedpatrol.types import (
    Attack,
    CachedStage,
    DataIntegrityError,
    FamilyName,
    FamilySplit,
    FileDigest,
    FrozenRecord,
    Method,
    OperationName,
    Seed,
)


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    attack: Attack
    families: FamilySplit
    seed: Seed
    condition: RunCondition
    options: RunOptions
    methods: tuple[Method, ...]


class SiteDraw(FrozenRecord):
    layout: SiteLayout
    seed: Seed


class UnitInputs(FrozenRecord):
    unit: WorkUnit
    data: FileDigest
    datasets: DatasetSettings
    federation: FederationSettings
    learning: LearningSettings
    detection: DetectionSettings
    scaling: ScalingSettings
    cells: CellSettings
    hot_cells: HotCellSettings
    pursuit: PursuitSettings
    patrol: PatrolSettings
    attacks: AttackSettings
    baselines: BaselineSettings


class UnitResult(FrozenRecord):
    unit: WorkUnit
    outcomes: tuple[RunOutcome, ...]


def _site_draw(unit: WorkUnit) -> SiteDraw:
    is_drawn_per_seed = unit.layout.concentration is not None
    first = study_config().experiments.development_seeds[0]
    return SiteDraw(layout=unit.layout, seed=unit.seed if is_drawn_per_seed else first)


@step
def identify_data(draw: SiteDraw) -> FileDigest:
    return data_digest(load_sites(draw.layout, draw.seed))


def unit_inputs(unit: WorkUnit, data: FileDigest) -> UnitInputs:
    settings = study_config()
    return UnitInputs(
        unit=unit,
        data=data,
        datasets=settings.datasets,
        federation=settings.federation,
        learning=settings.learning,
        detection=settings.detection,
        scaling=settings.scaling,
        cells=settings.cells,
        hot_cells=settings.hot_cells,
        pursuit=settings.pursuit,
        patrol=settings.patrol,
        attacks=settings.attacks,
        baselines=settings.baselines,
    )


@dataclass(frozen=True, slots=True)
class _Assessment:
    detection: DetectionQuality
    inspection: InspectionQuality | None


def _exposed_by_site(run: FederatedRun) -> tuple[frozenset[FamilyName], ...]:
    exposed: list[set[FamilyName]] = [set() for _ in range(run.setup.site_count)]
    for campaign in run.stream.campaigns:
        for site in campaign.victims:
            exposed[site].add(campaign.family)
    return tuple(frozenset(families) for families in exposed)


def _run_federated(
    requests: Sequence[RunRequest], setup: FederationSetup
) -> dict[Method, _Assessment]:
    if not requests:
        return {}
    runs = [FederatedRun(request, setup) for request in requests]
    complete_rounds(runs)
    detections = assess_models(
        [
            TrainedModel(
                run.request,
                setup,
                run.learners.weights,
                run.randomness.evasion,
                run.desk.calibration.target_rates(),
                site_weights=run.learners.separate
                if run.request.method is Method.LOCAL_ONLY
                else None,
                exposed_by_site=_exposed_by_site(run),
            )
            for run in runs
        ]
    )
    return {
        run.request.method: _Assessment(detection, run.finish())
        for run, detection in zip(runs, detections, strict=True)
    }


def _run_centralized(request: RunRequest, setup: FederationSetup) -> _Assessment:
    return _Assessment(assess_centralized(request, setup), None)


@stage
def compute_unit(inputs: UnitInputs) -> UnitResult:
    unit = inputs.unit
    draw = _site_draw(unit)
    prepared = load_sites(draw.layout, draw.seed)
    if data_digest(prepared) != inputs.data:
        raise DataIntegrityError(f"The {unit.layout.dataset} data changed while the study ran")
    setup = set_up_federation(prepared, unit.layout, unit.seed, unit.families)
    requests = [
        RunRequest(
            layout=unit.layout,
            method=method,
            attack=unit.attack,
            families=unit.families,
            seed=unit.seed,
            options=unit.options,
        )
        for method in unit.methods
    ]
    centralized = {Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES}
    found = _run_federated([item for item in requests if item.method not in centralized], setup)
    for request in requests:
        if request.method in centralized:
            found[request.method] = _run_centralized(request, setup)
    return UnitResult(
        unit=unit,
        outcomes=tuple(
            RunOutcome(
                dataset=unit.layout.dataset,
                method=method,
                attack=unit.attack,
                condition=unit.condition,
                families=unit.families,
                seed=unit.seed,
                detection=found[method].detection,
                inspection=found[method].inspection,
            )
            for method in unit.methods
        ),
    )


@stage
def complete_unit(inputs: UnitInputs) -> UnitResult:
    return reuse(CachedStage.OUTCOMES, inputs, UnitResult, lambda: compute_unit(inputs))


@step
def identify_units(units: Sequence[WorkUnit]) -> tuple[UnitInputs, ...]:
    draws = tuple(dict.fromkeys(_site_draw(unit) for unit in units))
    label = OperationName(identify_data.__qualname__)
    digests = dict(zip(draws, run_in_processes(identify_data, draws, label), strict=True))
    return tuple(unit_inputs(unit, digests[_site_draw(unit)]) for unit in units)


@stage
def complete_units(units: Sequence[WorkUnit]) -> tuple[UnitResult, ...]:
    with results_bound_to_code(sources_fingerprint(every_source_file())):
        label = OperationName(complete_unit.__qualname__)
        return run_in_processes(complete_unit, identify_units(units), label)


@stage
def completed_units(units: Sequence[WorkUnit]) -> tuple[UnitResult, ...]:
    with results_bound_to_code(sources_fingerprint(every_source_file())):
        return cached_records(CachedStage.OUTCOMES, identify_units(units), UnitResult)
