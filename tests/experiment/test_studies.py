from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import replace
from unittest.mock import patch

import pytest

from fedpatrol.config import study_config
from fedpatrol.datasets.flows import PreparedDataset
from fedpatrol.evaluation import RunCondition
from fedpatrol.experiment import studies
from fedpatrol.experiment.studies import (
    StudyChoice,
    StudyRecord,
    UnitResult,
    WorkUnit,
    complete_units,
    compute_unit,
    condition_layout,
    condition_options,
    has_runs,
    identify_units,
    plan_study,
    run_study,
    save_study,
    study_conditions,
    study_units,
    unit_inputs,
)
from fedpatrol.federation.rounds import complete_rounds
from fedpatrol.federation.setup import (
    RunOptions,
    SiteLayout,
    data_digest,
    set_up_federation,
    standard_options,
)
from fedpatrol.paths import study_report_path
from fedpatrol.runtime.execution import fingerprint, reuse
from fedpatrol.types import (
    AlertRule,
    ArrivalPattern,
    Attack,
    CachedStage,
    CalibrationRule,
    ComparisonRule,
    Concentration,
    ConfigurationError,
    CoordinationRule,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    FileDigest,
    HotCellSharing,
    InvalidValueError,
    LearnerRule,
    LogEvent,
    Measurement,
    Method,
    OodRule,
    OperationName,
    PursuitRule,
    RunOption,
    Seed,
    Setting,
    SiteCount,
    Study,
    UpdateRule,
)
from tests.support import (
    LAYOUT,
    REPOSITORY_STUDY,
    every_host_flow,
    logged,
    run_options,
    run_outcome,
    runtime_text,
    shorten_study,
    small_dataset,
    write_hosts,
    write_runtime_config,
    write_study_config,
    write_study_record,
)

COMPARED = (Method.LOCAL_PATROL, Method.FEDPATROL)


def _unit(
    seed: int = 1,
    methods: tuple[Method, ...] = COMPARED,
    options: RunOptions | None = None,
    layout: SiteLayout = LAYOUT,
) -> WorkUnit:
    return WorkUnit(
        layout=layout,
        attack=Attack.CAMOUFLAGE,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        condition=RunCondition(setting=Setting.UNCHANGED, level=None),
        options=options or standard_options(),
        methods=methods,
    )


def _write_hosts() -> None:
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))


def _units_computed() -> int:
    name = "fedpatrol.experiment.studies.compute_unit"
    return sum(item["operation"] == name for item in logged(LogEvent.OPERATION_FINISHED))


def _use(monkeypatch: pytest.MonkeyPatch, prepared: PreparedDataset) -> FileDigest:
    def load(_layout: SiteLayout, _seed: Seed) -> PreparedDataset:
        return prepared

    monkeypatch.setattr(studies, "load_sites", load)
    return data_digest(prepared)


def test_device_layouts_load_before_workers_and_reuse_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = _use(monkeypatch, small_dataset())
    device = SiteLayout(dataset=Dataset.GOTHAM, site_count=SiteCount(8), concentration=None)
    units = (_unit(layout=device), _unit(), _unit(seed=2, layout=device))
    with patch.object(studies, "run_in_processes", wraps=_one_by_one) as pool:
        inputs = identify_units(units)
    assert [item.unit for item in inputs] == list(units)
    assert all(item.data == digest for item in inputs)
    draw = studies.SiteDraw(layout=LAYOUT, seed=study_config().experiments.development_seeds[0])
    pool.assert_called_once_with(studies.identify_data, (draw,), OperationName("identify_data"))


def test_every_method_of_a_unit_gets_its_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    shorten_study()
    digest = _use(monkeypatch, small_dataset())
    methods = (Method.CENTRALIZED_TREES, *COMPARED, Method.STATIC_MODEL)
    unit = _unit(methods=methods)
    result = compute_unit(unit_inputs(unit, digest))
    assert result.unit == unit
    assert tuple(outcome.method for outcome in result.outcomes) == methods
    centralized, *federated = result.outcomes
    assert centralized.inspection is None
    for outcome in federated:
        assert outcome.inspection is not None
        assert outcome.inspection.largest_budget_violation == 0
        assert (outcome.seed, outcome.attack) == (unit.seed, unit.attack)


def test_a_method_does_not_depend_on_the_others_in_its_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study()
    write_runtime_config(runtime_text({"models_per_batch": 1}))
    digest = _use(monkeypatch, small_dataset())
    together = compute_unit(unit_inputs(_unit(), digest)).outcomes
    alone = compute_unit(unit_inputs(_unit(methods=(Method.FEDPATROL,)), digest)).outcomes
    assert together[1:] == alone


def test_data_that_changed_during_the_study_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = small_dataset()
    digest = _use(monkeypatch, prepared)
    prepared.sites[0].stream[0, 0] += 1
    inputs = unit_inputs(_unit(), digest)
    with pytest.raises(DataIntegrityError, match="changed while"):
        compute_unit(inputs)


def test_one_changed_flow_or_setting_changes_the_cache_key() -> None:
    prepared, unit = small_dataset(), _unit()
    key = fingerprint(unit_inputs(unit, data_digest(prepared)))
    assert fingerprint(unit_inputs(unit, data_digest(small_dataset()))) == key
    site = prepared.sites[-1]
    test = site.test.copy()
    test[-1, -1] += 1e-3
    changed = replace(prepared, sites=(*prepared.sites[:-1], replace(site, test=test)))
    assert fingerprint(unit_inputs(unit, data_digest(changed))) != key
    assert fingerprint(unit_inputs(_unit(seed=2), data_digest(prepared))) != key


def _key_after_changing(line: str) -> FileDigest:
    assert REPOSITORY_STUDY.count(f" {line}\n") == 1
    name, _, value = line.partition(": ")
    changed = f"{name}: {float(value) / 2 if '.' in value else int(value) + 1}"
    write_study_config(REPOSITORY_STUDY.replace(f" {line}\n", f" {changed}\n"))
    return fingerprint(unit_inputs(_unit(), FileDigest("data")))


@pytest.mark.parametrize(
    "line",
    [
        "partition_seed: 41",
        "window_flows: 300",
        "top_score_share: 0.70",
        "smallest_spread: 1.0e-6",
        "core_share: 0.95",
        "fewest_malicious: 2",
        "hot_share: 0.35",
        "floor_share: 0.3",
        "hidden_width: 128",
        "strict_false_positive_rate: 0.01",
        "rounds: 20",
    ],
)
def test_a_changed_scientific_setting_changes_the_cache_key(line: str) -> None:
    key = fingerprint(unit_inputs(_unit(), FileDigest("data")))
    assert _key_after_changing(line) != key


@pytest.mark.parametrize("line", ["resampling_seed: 0", "tie_decimals: 12"])
def test_a_reporting_setting_keeps_the_cache_key(line: str) -> None:
    key = fingerprint(unit_inputs(_unit(), FileDigest("data")))
    assert _key_after_changing(line) == key


def test_only_mixed_sites_are_drawn_again_for_every_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared, seeds = small_dataset(), list[Seed]()

    def load(_layout: SiteLayout, seed: Seed) -> PreparedDataset:
        seeds.append(seed)
        return prepared

    monkeypatch.setattr(studies, "load_sites", load)
    mixed = SiteLayout(
        dataset=Dataset.TON_IOT, concentration=Concentration(0.5), site_count=SiteCount(8)
    )
    for layout in (LAYOUT, mixed):
        inputs = unit_inputs(_unit(seed=3, layout=layout), FileDigest("other"))
        with pytest.raises(DataIntegrityError):
            compute_unit(inputs)
    assert seeds == [study_config().experiments.development_seeds[0], 3]


def test_parallel_workers_give_the_results_of_one_process() -> None:
    shorten_study()
    _write_hosts()
    units = [_unit(seed) for seed in (1, 2)]
    parallel = complete_units(units)
    assert _units_computed() == 2
    assert parallel == tuple(compute_unit(inputs) for inputs in identify_units(units))


def _one_by_one[Item, Result](
    operation: Callable[[Item], Result], items: Sequence[Item], _label: OperationName
) -> tuple[Result, ...]:
    return tuple(operation(item) for item in items)


def test_an_interrupted_study_computes_only_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study()
    _ = _use(monkeypatch, small_dataset())
    monkeypatch.setattr(studies, "run_in_processes", _one_by_one)
    wanted = [_unit(1), _unit(2)]
    invalid = _unit(options=run_options(dishonest_sites=99))
    with patch.object(studies, "set_up_federation", wraps=set_up_federation) as prepare:
        with pytest.raises(InvalidValueError, match="99 dishonest"):
            complete_units([wanted[0], invalid, wanted[1]])
        prepare.reset_mock()
        assert [result.unit for result in complete_units(wanted)] == wanted
        prepare.assert_called_once()


def test_a_unit_may_hold_only_centralized_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    shorten_study()
    digest = _use(monkeypatch, small_dataset())
    (outcome,) = compute_unit(
        unit_inputs(_unit(methods=(Method.CENTRALIZED_TREES,)), digest)
    ).outcomes
    assert (outcome.method, outcome.inspection) == (Method.CENTRALIZED_TREES, None)


DEVELOPMENT = StudyChoice(seed=None, dataset=None, attack=None, families=FamilySplit.VALIDATION)


CONFIRMATION = StudyChoice(seed=None, dataset=None, attack=None, families=FamilySplit.CONFIRMATION)


CHANGES: dict[Setting, dict[RunOption, object]] = {
    Setting.UNCHANGED: {},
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
    Setting.FINAL_MODEL_ONLY: {RunOption.ANCHOR_SHARE: 0},
    Setting.NO_DISTANCE: {RunOption.DISTANCE_SHARE: 0},
    Setting.ONLINE_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.ONLINE_CURVED},
    Setting.LINEAR_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.ASYMMETRIC},
    Setting.SYMMETRIC_FEEDBACK: {RunOption.CALIBRATION: CalibrationRule.COMPLEMENTARY_HT},
    Setting.NO_SECOND_OPINION: {RunOption.PURSUIT: PursuitRule.SHARED_MODEL},
    Setting.DOUBT_SPREADING: {RunOption.PURSUIT: PursuitRule.SECOND_OPINION},
    Setting.GLOBAL_OOD: {RunOption.OOD: OodRule.GLOBAL},
    Setting.FIXED_THRESHOLD: {RunOption.CALIBRATION: CalibrationRule.FIXED},
    Setting.NO_SPREADING: {RunOption.PURSUIT: PursuitRule.UNSPREAD},
    Setting.UNSIGNED_OPINION: {RunOption.PURSUIT: PursuitRule.UNSIGNED},
    Setting.SITE_SCORE_ONLY: {RunOption.PURSUIT: PursuitRule.SITE_SCORE},
    Setting.PURSUIT_ONLY: {RunOption.PATROL_SHARE: 0},
    Setting.PATROL_ONLY: {RunOption.PATROL_SHARE: 1},
    Setting.PROXIMAL_LEARNER: {RunOption.LEARNER: LearnerRule.PROXIMAL},
    Setting.PROXIMAL_REPLAY: {RunOption.LEARNER: LearnerRule.PROXIMAL_REPLAY},
    Setting.WEIGHTED_BUFFER: {RunOption.LEARNER: LearnerRule.WEIGHTED_BUFFER},
    Setting.PROXIMITY_PENALTY: {RunOption.PROXIMITY: 0.02},
    Setting.MIXED_BUDGETS: {RunOption.BUDGET_SPREAD: 0.3},
    Setting.BURSTS: {RunOption.ARRIVALS: ArrivalPattern.BURSTS},
    Setting.DROPOUT: {RunOption.DROPOUT: 0.3},
    Setting.CONCENTRATION: {},
    Setting.BUDGET: {RunOption.BUDGET: 0.1},
    Setting.VERDICT_DELAY: {RunOption.VERDICT_DELAY: 3},
    Setting.WRONG_VERDICTS: {RunOption.WRONG_VERDICTS: 0.05},
    Setting.DISHONEST_SITES: {RunOption.DISHONEST_SITES: 2},
    Setting.SITE_COUNT: {},
}


LEVELS = {
    Setting.CONCENTRATION: 0.5,
    Setting.BUDGET: 0.1,
    Setting.VERDICT_DELAY: 3,
    Setting.WRONG_VERDICTS: 0.05,
    Setting.DISHONEST_SITES: 2,
    Setting.SITE_COUNT: 12,
}


def _condition(setting: Setting) -> RunCondition:
    level = LEVELS.get(setting)
    return RunCondition(setting=setting, level=None if level is None else Measurement(level))


@pytest.mark.parametrize("setting", Setting)
def test_a_condition_changes_only_its_own_option(setting: Setting) -> None:
    changed = dict(condition_options(_condition(setting)))
    assert changed == {**dict(standard_options()), **CHANGES[setting]}


@pytest.mark.parametrize("setting", Setting)
def test_only_concentration_and_site_count_change_the_layout(setting: Setting) -> None:
    layout = condition_layout(Dataset.TON_IOT, _condition(setting))
    expected = {Setting.CONCENTRATION: (0.5, 8), Setting.SITE_COUNT: (None, 12)}
    assert layout.dataset is Dataset.TON_IOT
    concentration, count = expected.get(setting, (None, None))
    assert layout.concentration == concentration
    assert layout.site_count == count


def test_default_deployment_uses_distance_and_curved_feedback() -> None:
    options = standard_options()
    assert options.calibration is CalibrationRule.CURVED
    assert options.distance_share == 1
    assert study_config().detection.distance_neighbors == 5
    assert study_config().detection.distance_limit == 2


def test_every_setting_is_used_by_some_study() -> None:
    used = {condition.setting for study in Study for condition in study_conditions(study)}
    assert used == set(Setting)


@pytest.mark.parametrize("study", Study)
def test_a_study_uses_development_seeds_and_families_by_default(study: Study) -> None:
    plan = plan_study(study, DEVELOPMENT)
    matrix = study_config().experiments.matrices[study]
    assert plan.name == f"validation_{study}"
    assert plan.seeds == tuple(range(31, 41))
    assert plan.families is FamilySplit.VALIDATION
    assert (plan.datasets, plan.attacks, plan.methods) == (
        matrix.datasets,
        matrix.attacks,
        matrix.methods,
    )
    units = study_units(plan)
    assert len(units) == len(set(units)) == len(plan.scenarios) * len(plan.conditions) * 10
    assert {unit.families for unit in units} == {FamilySplit.VALIDATION}
    assert {unit.methods for unit in units} == {plan.methods}
    for unit in units:
        assert unit.options == condition_options(unit.condition)
        assert unit.layout == condition_layout(unit.layout.dataset, unit.condition)


@pytest.mark.parametrize(
    ("study", "seeds"),
    [
        (Study.DETECTION, 30),
        (Study.COMPONENTS, 15),
        (Study.HETEROGENEITY, 10),
        (Study.BUDGETS, 15),
        (Study.ROBUSTNESS, 15),
        (Study.LEARNERS, 10),
        (Study.SCALING, 10),
    ],
)
def test_confirmation_uses_its_own_seeds_and_families(study: Study, seeds: int) -> None:
    plan = plan_study(study, CONFIRMATION)
    assert plan.name == study
    assert plan.seeds == tuple(range(201, 201 + seeds))
    assert plan.families is FamilySplit.CONFIRMATION
    # Even perfect directional agreement must be capable of passing the first Holm step.
    assert len(plan.compared_pairs) * 2 ** (1 - len(plan.seeds)) < 0.05


def test_only_components_and_learners_compare_variants() -> None:
    variants = {
        study
        for study in Study
        if plan_study(study, DEVELOPMENT).comparison is ComparisonRule.VARIANTS
    }
    assert variants == {Study.COMPONENTS, Study.LEARNERS}
    pairs = plan_study(Study.DETECTION, DEVELOPMENT).compared_pairs
    assert Method.LOCAL_PATROL in {comparator.method for _, comparator in pairs}


def test_a_filter_narrows_the_plan_and_names_it() -> None:
    choice = StudyChoice(
        seed=None,
        dataset=Dataset.TON_IOT,
        attack=Attack.CAMOUFLAGE,
        families=FamilySplit.VALIDATION,
    )
    plan = plan_study(Study.DETECTION, choice)
    assert plan.name == "validation_detection_ton_iot_camouflage"
    assert (plan.datasets, plan.attacks) == ((Dataset.TON_IOT,), (Attack.CAMOUFLAGE,))


@pytest.mark.parametrize(
    ("study", "dataset", "attack"),
    [(Study.SCALING, Dataset.TON_IOT, None), (Study.BUDGETS, None, Attack.BOUNDARY)],
)
def test_a_filter_outside_the_study_is_refused(
    study: Study, dataset: Dataset | None, attack: Attack | None
) -> None:
    choice = StudyChoice(seed=None, dataset=dataset, attack=attack, families=FamilySplit.VALIDATION)
    assert not has_runs(study, choice)
    with pytest.raises(ConfigurationError, match="has no runs"):
        plan_study(study, choice)


def test_save_study_merges_filtered_runs_into_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    def finish(units: tuple[WorkUnit, ...]) -> tuple[UnitResult, ...]:
        return tuple(
            UnitResult(
                unit=unit,
                outcomes=tuple(
                    run_outcome(method, unit.seed).model_copy(
                        update={"dataset": unit.layout.dataset, "attack": unit.attack}
                    )
                    for method in unit.methods
                ),
            )
            for unit in units
        )

    monkeypatch.setattr(studies, "complete_units", finish)
    ton = StudyChoice(
        seed=None,
        dataset=Dataset.TON_IOT,
        attack=Attack.CAMOUFLAGE,
        families=FamilySplit.VALIDATION,
    )
    first = save_study(Study.DETECTION, ton)
    assert isinstance(first, StudyRecord)
    assert len(first.outcomes) == 10 * len(first.plan.methods)
    assert len(run_study(plan_study(Study.DETECTION, ton)).outcomes) == 10 * len(first.plan.methods)
    gotham = StudyChoice(
        seed=None, dataset=Dataset.GOTHAM, attack=Attack.CAMOUFLAGE, families=FamilySplit.VALIDATION
    )
    revised = REPOSITORY_STUDY.replace("confirmation_seeds: 15", "confirmation_seeds: 16")
    write_study_config(revised)
    merged = save_study(Study.DETECTION, gotham)
    assert len(merged.outcomes) == 20 * len(first.plan.methods)
    assert not (
        study_report_path(FamilySplit.VALIDATION, Study.DETECTION).parent.parent / "results"
    ).exists()

    def changed_source(_: object) -> FileDigest:
        return FileDigest("different")

    monkeypatch.setattr(studies, "sources_fingerprint", changed_source)
    path = study_report_path(FamilySplit.VALIDATION, Study.DETECTION)
    original = path.read_bytes()
    with pytest.raises(DataIntegrityError, match="incompatible"):
        save_study(Study.DETECTION, gotham)
    assert path.read_bytes() == original
    refreshed = save_study(Study.DETECTION, DEVELOPMENT)
    assert {item.dataset for item in refreshed.outcomes} == set(refreshed.plan.datasets)
    assert refreshed.code != merged.code

    def concurrent_write(units: tuple[WorkUnit, ...]) -> tuple[UnitResult, ...]:
        path.write_bytes(original)
        return finish(units)

    monkeypatch.setattr(studies, "complete_units", concurrent_write)
    with pytest.raises(DataIntegrityError, match="record changed"):
        save_study(Study.DETECTION, gotham)
    assert path.read_bytes() == original


def test_corrupt_or_duplicate_record_blocks_filtered_execution_before_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(_: object) -> None:
        pytest.fail("Filtered execution started with a damaged study record")

    monkeypatch.setattr(studies, "run_study", unexpected)
    choice = StudyChoice(
        seed=None, dataset=Dataset.TON_IOT, attack=None, families=FamilySplit.VALIDATION
    )
    path = study_report_path(choice.families, Study.DETECTION)
    outcome = run_outcome(Method.FEDPATROL, 31)
    write_study_record(Study.DETECTION, (outcome, outcome))
    original = path.read_bytes()
    with pytest.raises(DataIntegrityError, match="two runs"):
        save_study(Study.DETECTION, choice)
    assert path.read_bytes() == original
    path.write_bytes(b"{")
    with pytest.raises(DataIntegrityError, match="Cannot read"):
        save_study(Study.DETECTION, choice)
    assert path.read_bytes() == b"{"


def test_incomplete_units_do_not_replace_a_study(monkeypatch: pytest.MonkeyPatch) -> None:
    def incomplete(_: object) -> tuple[()]:
        return ()

    monkeypatch.setattr(studies, "complete_units", incomplete)
    choice = StudyChoice(
        seed=None, dataset=Dataset.TON_IOT, attack=None, families=FamilySplit.VALIDATION
    )
    path = study_report_path(choice.families, Study.DETECTION)
    write_study_record(Study.DETECTION, (run_outcome(Method.FEDPATROL, 31),))
    original = path.read_bytes()
    with pytest.raises(DataIntegrityError, match="Incomplete"):
        save_study(Study.DETECTION, choice)
    assert path.read_bytes() == original


@pytest.mark.parametrize("wrong_unit", [True, False])
def test_mismatched_cached_results_are_refused(*, wrong_unit: bool) -> None:
    unit = _unit(methods=(Method.FEDPATROL,))
    inputs = unit_inputs(unit, FileDigest("fixture"))
    cached = UnitResult(
        unit=unit.model_copy(update={"seed": Seed(2)}) if wrong_unit else unit,
        outcomes=(run_outcome(Method.FEDPATROL, 2),),
    )
    reuse(CachedStage.OUTCOMES, inputs, UnitResult, lambda: cached)
    with pytest.raises(
        DataIntegrityError, match="Cached study unit" if wrong_unit else "Cached outcome"
    ):
        studies.complete_unit(inputs)


def test_local_component_keeps_the_stream_and_inspection_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study()
    digest = _use(monkeypatch, small_dataset())
    choice = StudyChoice(
        seed=None,
        dataset=Dataset.TON_IOT,
        attack=Attack.OPPORTUNISTIC,
        families=FamilySplit.VALIDATION,
    )
    plan = plan_study(Study.COMPONENTS, choice)
    units = {
        unit.condition.setting: unit for unit in study_units(plan) if unit.seed == plan.seeds[0]
    }
    shared, local = (
        compute_unit(unit_inputs(units[setting], digest)).outcomes[0].inspection
        for setting in (Setting.UNCHANGED, Setting.LOCAL_UPDATES)
    )
    assert shared is not None
    assert local is not None
    assert shared.coordination_kibibytes == local.coordination_kibibytes > 0
    assert shared.model_kibibytes > local.model_kibibytes == 0
    assert shared.novel_flows == local.novel_flows > 0
    for first, second in zip(shared.rounds, local.rounds, strict=True):
        assert first.novel == second.novel
        assert first.inspected == first.quota == second.quota == second.inspected


DEPLOYMENT_SETTINGS = (
    Setting.FIXED_THRESHOLD,
    Setting.FINAL_MODEL_ONLY,
    Setting.LINEAR_FEEDBACK,
    Setting.SYMMETRIC_FEEDBACK,
    Setting.NO_DISTANCE,
    Setting.UNCHANGED,
)


@pytest.mark.parametrize(
    "attack", [Attack.OPPORTUNISTIC, Attack.CAMOUFLAGE, Attack.BOUNDARY, Attack.INFORMED_BOUNDARY]
)
def test_deployment_reuse_preserves_every_outcome_and_cache_key(
    monkeypatch: pytest.MonkeyPatch, attack: Attack
) -> None:
    shorten_study(rounds=6)
    digest = _use(monkeypatch, small_dataset())
    monkeypatch.setattr(studies, "run_in_processes", _one_by_one)
    units = tuple(
        WorkUnit(
            layout=LAYOUT,
            attack=attack,
            families=FamilySplit.VALIDATION,
            seed=Seed(31),
            condition=_condition(setting),
            options=condition_options(_condition(setting)),
            methods=(Method.FEDPATROL,),
        )
        for setting in DEPLOYMENT_SETTINGS
    )
    expected = tuple(compute_unit(unit_inputs(unit, digest)) for unit in units)
    with patch.object(studies, "complete_rounds", wraps=complete_rounds) as train:
        actual = complete_units(units)
        train.assert_called_once()
        assert [r.model_dump_json() for r in actual] == [r.model_dump_json() for r in expected]
        train.reset_mock()
        assert complete_units(tuple(reversed(units))) == tuple(reversed(expected))
        train.assert_not_called()


def test_reuse_excludes_changed_online_policies() -> None:
    units = study_units(plan_study(Study.COMPONENTS, DEVELOPMENT))
    first = units[0]
    shared = [unit.condition.setting for unit in units if studies.training_unit(unit) == first]
    assert set(shared) == set(DEPLOYMENT_SETTINGS)
    changed = first.model_copy(update={"options": run_options(dropout=0.25)})
    assert studies.training_unit(changed) != first
