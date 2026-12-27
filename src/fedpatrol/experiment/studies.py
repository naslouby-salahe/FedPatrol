from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from copy import deepcopy
from dataclasses import dataclass
from functools import cache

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
    study_config_path,
)
from fedpatrol.evaluation import (
    DetectionQuality,
    InspectionQuality,
    RunCondition,
    RunOutcome,
    StudyPlan,
    runs_by_scenario,
)
from fedpatrol.federation.rounds import (
    FederatedRun,
    TrainedModel,
    assess_centralized,
    assess_models,
    complete_rounds,
)
from fedpatrol.federation.setup import (
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    data_digest,
    load_sites,
    set_up_federation,
    standard_options,
)
from fedpatrol.paths import experiment_source_files, prepared_manifest_path, study_report_path
from fedpatrol.runtime.execution import (
    experiment_fingerprint,
    file_digest,
    read_record,
    results_bound_to_code,
    reuse,
    run_in_processes,
    sources_fingerprint,
    write_record,
)
from fedpatrol.runtime.logs import (
    stage,
    step,
)
from fedpatrol.types import (
    AlertRule,
    ArrivalPattern,
    Attack,
    BudgetShare,
    CachedStage,
    CalibrationRule,
    ComparisonRule,
    Concentration,
    ConfigurationError,
    CoordinationRule,
    DataIntegrityError,
    Dataset,
    DishonestCount,
    FamilyName,
    FamilySplit,
    FileDigest,
    FrozenRecord,
    HotCellSharing,
    LearnerRule,
    Measurement,
    Method,
    OodRule,
    OperationName,
    OptionChange,
    PursuitRule,
    RunOption,
    Seed,
    Setting,
    Share,
    SiteCount,
    Study,
    StudyName,
    UpdateRule,
    VerdictDelay,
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


def _trained_model(run: FederatedRun, request: RunRequest) -> TrainedModel:
    calibration = run.desk.calibration
    rates = (
        calibration.target_rates()
        if request == run.request
        else calibration.rates_for(request.options.calibration)
    )
    return TrainedModel(
        request,
        run.setup,
        run.learners.weights,
        deepcopy(run.randomness.evasion),
        rates,
        site_weights=run.learners.separate if request.has_local_updates else None,
        exposed_by_site=_exposed_by_site(run),
    )


def _run_federated(
    requests: Sequence[RunRequest], setup: FederationSetup
) -> dict[Method, _Assessment]:
    if not requests:
        return {}
    runs = [FederatedRun(request, setup) for request in requests]
    complete_rounds(runs)
    detections = assess_models([_trained_model(run, run.request) for run in runs])
    return {
        run.request.method: _Assessment(detection, run.finish())
        for run, detection in zip(runs, detections, strict=True)
    }


def _run_centralized(request: RunRequest, setup: FederationSetup) -> _Assessment:
    return _Assessment(assess_centralized(request, setup), None)


def _prepare_unit(inputs: UnitInputs) -> FederationSetup:
    unit = inputs.unit
    draw = _site_draw(unit)
    prepared = load_sites(draw.layout, draw.seed)
    if data_digest(prepared) != inputs.data:
        raise DataIntegrityError(f"The {unit.layout.dataset} data changed while the study ran")
    return set_up_federation(prepared, unit.layout, unit.seed, unit.families)


def _request(unit: WorkUnit, method: Method) -> RunRequest:
    return RunRequest(
        layout=unit.layout,
        method=method,
        attack=unit.attack,
        families=unit.families,
        seed=unit.seed,
        options=unit.options,
    )


@stage
def compute_unit(inputs: UnitInputs) -> UnitResult:
    unit = inputs.unit
    setup = _prepare_unit(inputs)
    requests = [_request(unit, method) for method in unit.methods]
    centralized = {Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES}
    found = _run_federated([item for item in requests if item.method not in centralized], setup)
    for request in requests:
        if request.method in centralized:
            found[request.method] = _run_centralized(request, setup)
    return _result(unit, found)


def _result(unit: WorkUnit, found: Mapping[Method, _Assessment]) -> UnitResult:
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
def complete_unit(
    inputs: UnitInputs, compute: Callable[[UnitInputs], UnitResult] = compute_unit
) -> UnitResult:
    result = reuse(CachedStage.OUTCOMES, inputs, UnitResult, lambda: compute(inputs))
    unit = inputs.unit
    if result.unit != unit or tuple(run.method for run in result.outcomes) != unit.methods:
        raise DataIntegrityError("Cached study unit or method list differs from the request")
    expected = (unit.layout.dataset, unit.attack, unit.condition, unit.families, unit.seed)
    for run in result.outcomes:
        if (run.dataset, run.attack, run.condition, run.families, run.seed) != expected:
            raise DataIntegrityError("Cached outcome differs from its study unit")
    return result


@step
def identify_units(units: Sequence[WorkUnit]) -> tuple[UnitInputs, ...]:
    draws = tuple(dict.fromkeys(_site_draw(unit) for unit in units))
    label = OperationName(identify_data.__qualname__)
    devices = tuple(
        draw
        for draw in draws
        if draw.layout.dataset is Dataset.GOTHAM and draw.layout.site_count is not None
    )
    digests = {draw: identify_data(draw) for draw in devices}
    remaining = tuple(draw for draw in draws if draw not in digests)
    if remaining:
        digests.update(
            zip(remaining, run_in_processes(identify_data, remaining, label), strict=True)
        )
    return tuple(unit_inputs(unit, digests[_site_draw(unit)]) for unit in units)


def training_unit(unit: WorkUnit) -> WorkUnit:
    if unit.methods != (Method.FEDPATROL,) or unit.condition.setting not in {
        Setting.UNCHANGED,
        Setting.FINAL_MODEL_ONLY,
        Setting.NO_DISTANCE,
        Setting.LINEAR_FEEDBACK,
        Setting.SYMMETRIC_FEEDBACK,
        Setting.FIXED_THRESHOLD,
    }:
        return unit
    if unit.options != condition_options(unit.condition):
        return unit
    return WorkUnit(
        layout=unit.layout,
        attack=unit.attack,
        families=unit.families,
        seed=unit.seed,
        methods=unit.methods,
        condition=RunCondition(setting=Setting.UNCHANGED, level=None),
        options=standard_options(),
    )


@stage
def _complete_group(group: tuple[UnitInputs, ...]) -> tuple[UnitResult, ...]:
    first = group[0]
    if len(group) == 1:
        return (complete_unit(first),)

    @cache
    def trained() -> FederatedRun:
        request = _request(training_unit(first.unit), Method.FEDPATROL)
        run = FederatedRun(request, _prepare_unit(first))
        complete_rounds([run])
        return run

    def evaluate(inputs: UnitInputs) -> UnitResult:
        run = trained()
        model = _trained_model(run, _request(inputs.unit, Method.FEDPATROL))
        (detection,) = assess_models([model])
        return _result(inputs.unit, {Method.FEDPATROL: _Assessment(detection, run.finish())})

    return tuple(complete_unit(inputs, evaluate) for inputs in group)


@stage
def complete_units(units: Sequence[WorkUnit]) -> tuple[UnitResult, ...]:
    with results_bound_to_code(sources_fingerprint(experiment_source_files())):
        groups: dict[WorkUnit, list[UnitInputs]] = {}
        for inputs in identify_units(tuple(dict.fromkeys(units))):
            groups.setdefault(training_unit(inputs.unit), []).append(inputs)
        label = OperationName(_complete_group.__qualname__)
        batches = run_in_processes(_complete_group, [tuple(g) for g in groups.values()], label)
        results = {result.unit: result for batch in batches for result in batch}
        return tuple(results[unit] for unit in units)


class StudyChoice(FrozenRecord):
    seed: Seed | None
    dataset: Dataset | None
    attack: Attack | None
    families: FamilySplit


class StudyResult(FrozenRecord):
    plan: StudyPlan
    outcomes: tuple[RunOutcome, ...]


class StudyRecord(FrozenRecord):
    study: Study
    plan: StudyPlan
    outcomes: tuple[RunOutcome, ...]
    study_config: FileDigest
    code: FileDigest
    manifests: tuple[FileDigest, ...]

    def is_current(self, study: Study, plan: StudyPlan, code: FileDigest) -> bool:
        return (
            self.study is study
            and self.plan == plan
            and self.code == code
            and self.study_config == experiment_fingerprint()
            and self.manifests == study_manifests(self.outcomes)
            and all(run.families is plan.families for run in self.outcomes)
        )


def study_manifests(outcomes: Sequence[RunOutcome]) -> tuple[FileDigest, ...]:
    datasets = sorted({run.dataset for run in outcomes})
    return tuple(
        file_digest(path)
        for dataset in datasets
        if (path := prepared_manifest_path(dataset)).is_file()
    )


def _fixed_change(setting: Setting) -> OptionChange:
    conditions = study_config().experiments.conditions
    changes: Mapping[Setting, OptionChange] = {
        Setting.SITE_PLANNED_PATROL: {RunOption.COORDINATION: CoordinationRule.UNCOORDINATED},
        Setting.LINEAR_CREDIT: {RunOption.COORDINATION: CoordinationRule.LINEAR},
        Setting.MIXTURE_COORDINATION: {RunOption.COORDINATION: CoordinationRule.MIXTURE},
        Setting.ENTROPIC_COORDINATION: {RunOption.COORDINATION: CoordinationRule.ENTROPIC},
        Setting.LOCAL_UPDATES: {RunOption.UPDATES: UpdateRule.LOCAL},
        Setting.NO_SHARING: {RunOption.SHARING: HotCellSharing.WITHHELD},
        Setting.LOCAL_WITHOUT_SHARING: {
            RunOption.UPDATES: UpdateRule.LOCAL,
            RunOption.SHARING: HotCellSharing.WITHHELD,
        },
        Setting.COORDINATED_PATROL: {RunOption.COORDINATION: CoordinationRule.LOG_ESCAPE},
        Setting.NO_MEMORY: {RunOption.PURSUIT: PursuitRule.WITHOUT_MEMORY},
        Setting.NO_DISCOUNT: {RunOption.PURSUIT: PursuitRule.WITHOUT_DISCOUNT},
        Setting.NO_REASSIGNMENT: {RunOption.ALERT: AlertRule.WITHOUT_REASSIGNMENT},
        Setting.MODEL_ALERTS: {RunOption.ALERT: AlertRule.MODEL_ONLY},
        Setting.FINAL_MODEL_ONLY: {RunOption.ANCHOR_SHARE: Share(0)},
        Setting.NO_DISTANCE: {RunOption.DISTANCE_SHARE: Share(0)},
        Setting.ONLINE_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.ONLINE_CURVED},
        Setting.LINEAR_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.ASYMMETRIC},
        Setting.SYMMETRIC_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.COMPLEMENTARY_HT},
        Setting.NO_SECOND_OPINION: {RunOption.PURSUIT: PursuitRule.SHARED_MODEL},
        Setting.NO_SPREADING: {RunOption.PURSUIT: PursuitRule.UNSPREAD},
        Setting.DOUBT_SPREADING: {RunOption.PURSUIT: PursuitRule.SECOND_OPINION},
        Setting.GLOBAL_OOD: {RunOption.OOD: OodRule.GLOBAL},
        Setting.FIXED_THRESHOLD: {RunOption.CALIBRATION: CalibrationRule.FIXED},
        Setting.UNSIGNED_OPINION: {RunOption.PURSUIT: PursuitRule.UNSIGNED},
        Setting.SITE_SCORE_ONLY: {RunOption.PURSUIT: PursuitRule.SITE_SCORE},
        Setting.PURSUIT_ONLY: {RunOption.PATROL_SHARE: Share(0)},
        Setting.PATROL_ONLY: {RunOption.PATROL_SHARE: Share(1)},
        Setting.WEIGHTED_BUFFER: {RunOption.LEARNER: LearnerRule.WEIGHTED_BUFFER},
        Setting.PROXIMAL_LEARNER: {RunOption.LEARNER: LearnerRule.PROXIMAL},
        Setting.PROXIMAL_REPLAY: {RunOption.LEARNER: LearnerRule.PROXIMAL_REPLAY},
        Setting.PROXIMITY_PENALTY: {RunOption.PROXIMITY: conditions.proximity},
        Setting.MIXED_BUDGETS: {RunOption.BUDGET_SPREAD: conditions.budget_spread},
        Setting.BURSTS: {RunOption.ARRIVALS: ArrivalPattern.BURSTS},
        Setting.DROPOUT: {RunOption.DROPOUT: conditions.dropout},
    }
    return changes.get(setting, {})


def condition_options(condition: RunCondition) -> RunOptions:
    levelled = {
        Setting.BUDGET: RunOption.BUDGET,
        Setting.VERDICT_DELAY: RunOption.VERDICT_DELAY,
        Setting.WRONG_VERDICTS: RunOption.WRONG_VERDICTS,
        Setting.DISHONEST_SITES: RunOption.DISHONEST_SITES,
    }
    changed = levelled.get(condition.setting)
    change = _fixed_change(condition.setting) if changed is None else {changed: condition.level}
    return RunOptions.model_validate({**dict(standard_options()), **change})


def condition_layout(dataset: Dataset, condition: RunCondition) -> SiteLayout:
    level = condition.level
    if level is not None and condition.setting is Setting.CONCENTRATION:
        sites = study_config().experiments.conditions.mixed_sites
        return SiteLayout(dataset=dataset, concentration=Concentration(level), site_count=sites)
    if level is not None and condition.setting is Setting.SITE_COUNT:
        return SiteLayout(dataset=dataset, concentration=None, site_count=SiteCount(round(level)))
    return SiteLayout(dataset=dataset, concentration=None, site_count=None)


def _alone(*settings: Setting) -> tuple[RunCondition, ...]:
    return tuple(RunCondition(setting=setting, level=None) for setting in settings)


def _levels(
    setting: Setting,
    levels: Sequence[
        Concentration | BudgetShare | VerdictDelay | Share | DishonestCount | SiteCount
    ],
) -> tuple[RunCondition, ...]:
    return tuple(RunCondition(setting=setting, level=Measurement(level)) for level in levels)


def study_conditions(study: Study) -> tuple[RunCondition, ...]:
    settings = study_config().experiments.conditions
    conditions: Mapping[Study, tuple[RunCondition, ...]] = {
        Study.DETECTION: _alone(Setting.UNCHANGED),
        Study.COMPONENTS: _alone(
            Setting.UNCHANGED,
            Setting.SITE_PLANNED_PATROL,
            Setting.LOCAL_UPDATES,
            Setting.NO_SHARING,
            Setting.LOCAL_WITHOUT_SHARING,
            Setting.LINEAR_CREDIT,
            Setting.MIXTURE_COORDINATION,
            Setting.ENTROPIC_COORDINATION,
            Setting.COORDINATED_PATROL,
            Setting.NO_MEMORY,
            Setting.NO_DISCOUNT,
            Setting.NO_REASSIGNMENT,
            Setting.MODEL_ALERTS,
            Setting.FINAL_MODEL_ONLY,
            Setting.NO_DISTANCE,
            Setting.ONLINE_FEEDBACK,
            Setting.LINEAR_FEEDBACK,
            Setting.SYMMETRIC_FEEDBACK,
            Setting.NO_SECOND_OPINION,
            Setting.NO_SPREADING,
            Setting.DOUBT_SPREADING,
            Setting.GLOBAL_OOD,
            Setting.FIXED_THRESHOLD,
            Setting.UNSIGNED_OPINION,
            Setting.SITE_SCORE_ONLY,
            Setting.PURSUIT_ONLY,
            Setting.PATROL_ONLY,
            Setting.WEIGHTED_BUFFER,
            Setting.PROXIMAL_REPLAY,
            Setting.PROXIMITY_PENALTY,
        ),
        Study.HETEROGENEITY: _levels(Setting.CONCENTRATION, settings.concentrations),
        Study.BUDGETS: (
            *_levels(Setting.BUDGET, settings.budgets),
            *_alone(Setting.MIXED_BUDGETS),
        ),
        Study.ROBUSTNESS: (
            *_alone(Setting.BURSTS, Setting.DROPOUT),
            *_levels(Setting.VERDICT_DELAY, settings.verdict_delays),
            *_levels(Setting.WRONG_VERDICTS, settings.wrong_verdicts),
            *_levels(Setting.DISHONEST_SITES, settings.dishonest_sites),
        ),
        Study.LEARNERS: _alone(Setting.UNCHANGED, Setting.PROXIMAL_LEARNER),
        Study.SCALING: _levels(Setting.SITE_COUNT, settings.site_counts),
    }
    return conditions[study]


def _study_name(study: Study, choice: StudyChoice) -> StudyName:
    is_final = choice.families is FamilySplit.CONFIRMATION
    parts = (None if is_final else choice.families, study, choice.dataset, choice.attack)
    name = "_".join(part for part in parts if part is not None)
    return StudyName(name if choice.seed is None else f"{name}_seed_{choice.seed}")


def _planned_seeds(study: Study, families: FamilySplit) -> tuple[Seed, ...]:
    settings = study_config().experiments
    if families is FamilySplit.CONFIRMATION:
        return settings.confirmation_seeds[: settings.matrices[study].confirmation_seeds]
    return settings.development_seeds


def has_runs(study: Study, choice: StudyChoice) -> bool:
    matrix = study_config().experiments.matrices[study]
    if choice.seed is not None and choice.seed not in _planned_seeds(study, choice.families):
        return False
    return (choice.dataset is None or choice.dataset in matrix.datasets) and (
        choice.attack is None or choice.attack in matrix.attacks
    )


@step
def plan_study(study: Study, choice: StudyChoice) -> StudyPlan:
    settings = study_config().experiments
    matrix = settings.matrices[study]
    if not has_runs(study, choice):
        raise ConfigurationError(f"The {study} study has no runs for {choice}")
    is_about_variants = study in {Study.COMPONENTS, Study.LEARNERS}
    seeds = _planned_seeds(study, choice.families) if choice.seed is None else (choice.seed,)
    return StudyPlan(
        name=_study_name(study, choice),
        datasets=matrix.datasets if choice.dataset is None else (choice.dataset,),
        attacks=matrix.attacks if choice.attack is None else (choice.attack,),
        conditions=study_conditions(study),
        methods=matrix.methods,
        families=choice.families,
        seeds=seeds,
        reference=Method.FEDPATROL,
        comparison=ComparisonRule.VARIANTS if is_about_variants else ComparisonRule.METHODS,
    )


def study_units(plan: StudyPlan) -> tuple[WorkUnit, ...]:
    return tuple(
        WorkUnit(
            layout=condition_layout(dataset, condition),
            attack=attack,
            families=plan.families,
            seed=seed,
            condition=condition,
            options=condition_options(condition),
            methods=plan.methods,
        )
        for dataset in plan.datasets
        for condition in plan.conditions
        for attack in plan.attacks
        for seed in plan.seeds
    )


def ordered_outcomes(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> tuple[RunOutcome, ...]:
    runs = runs_by_scenario(outcomes)
    ordered = tuple(
        runs[scenario][treatment][seed]
        for scenario in plan.scenarios
        for treatment in plan.treatments
        for seed in plan.seeds
        if seed in runs.get(scenario, {}).get(treatment, {})
    )
    if len(ordered) != len(outcomes):
        raise DataIntegrityError(f"Saved outcomes do not match the {plan.name} study plan")
    return ordered


def _existing_outcomes(study: Study, plan: StudyPlan, code: FileDigest) -> tuple[RunOutcome, ...]:
    path = study_report_path(plan.families, study)
    if not path.is_file():
        return ()
    saved = read_record(path, StudyRecord)
    if not saved.is_current(study, plan, code):
        raise DataIntegrityError(
            f"Cannot merge incompatible {study} records. Rerun this study unfiltered."
        )
    return ordered_outcomes(plan, saved.outcomes)


def _merge_selection(
    plan: StudyPlan,
    selected: StudyPlan,
    existing: Sequence[RunOutcome],
    fresh: Sequence[RunOutcome],
) -> tuple[RunOutcome, ...]:
    checked = ordered_outcomes(selected, fresh)
    expected = len(selected.scenarios) * len(selected.treatments) * len(selected.seeds)
    if len(checked) != expected or any(run.families is not plan.families for run in checked):
        raise DataIntegrityError(f"Incomplete or mismatched execution of {selected.name}")
    retained = (
        run
        for run in existing
        if run.dataset not in selected.datasets
        or run.attack not in selected.attacks
        or run.seed not in selected.seeds
    )
    return ordered_outcomes(plan, (*retained, *checked))


@stage
def run_study(plan: StudyPlan) -> StudyResult:
    finished = complete_units(study_units(plan))
    return StudyResult(plan=plan, outcomes=tuple(run for unit in finished for run in unit.outcomes))


@stage
def save_study(study: Study, choice: StudyChoice) -> StudyRecord:
    code = sources_fingerprint(experiment_source_files())
    settings = file_digest(study_config_path())
    selected = plan_study(study, choice)
    full_choice = StudyChoice(seed=None, dataset=None, attack=None, families=choice.families)
    full_plan = plan_study(study, full_choice)
    path = study_report_path(choice.families, study)
    initial = file_digest(path) if path.is_file() else None
    existing = (
        ()
        if selected.scenarios == full_plan.scenarios and selected.seeds == full_plan.seeds
        else _existing_outcomes(study, full_plan, code)
    )
    manifests = study_manifests(existing)
    result = run_study(selected)
    merged = _merge_selection(full_plan, selected, existing, result.outcomes)
    if code != sources_fingerprint(experiment_source_files()) or settings != file_digest(
        study_config_path()
    ):
        raise DataIntegrityError(f"Source or configuration changed while running {study}")
    if manifests != study_manifests(existing):
        raise DataIntegrityError(f"Prepared data changed while merging {study}")
    record = StudyRecord(
        study=study,
        plan=full_plan,
        outcomes=merged,
        study_config=experiment_fingerprint(),
        code=code,
        manifests=study_manifests(merged),
    )
    if initial != (file_digest(path) if path.is_file() else None):
        raise DataIntegrityError(f"Study record changed while running {study}")
    write_record(path, record)
    return record
