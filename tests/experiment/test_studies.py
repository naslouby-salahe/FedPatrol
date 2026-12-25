import pytest

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunCondition
from fedpatrol.experiment import studies
from fedpatrol.experiment.runs import UnitResult, WorkUnit
from fedpatrol.experiment.studies import (
    StudyChoice,
    condition_layout,
    condition_options,
    finished_study,
    has_runs,
    plan_study,
    run_study,
    study_conditions,
    study_units,
)
from fedpatrol.federation.setup import standard_options
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    CalibrationRule,
    ComparisonRule,
    ConfigurationError,
    CoordinationRule,
    Dataset,
    FamilySplit,
    HotCellSharing,
    LearnerRule,
    Measurement,
    Method,
    OodRule,
    PursuitRule,
    RunOption,
    Setting,
    Study,
)
from tests.support.outcomes import run_outcome

DEVELOPMENT = StudyChoice(dataset=None, attack=None, families=FamilySplit.VALIDATION)
CONFIRMATION = StudyChoice(dataset=None, attack=None, families=FamilySplit.CONFIRMATION)
CHANGES: dict[Setting, dict[RunOption, object]] = {
    Setting.UNCHANGED: {},
    Setting.SITE_PLANNED_PATROL: {RunOption.COORDINATION: CoordinationRule.UNCOORDINATED},
    Setting.LINEAR_CREDIT: {RunOption.COORDINATION: CoordinationRule.LINEAR},
    Setting.MIXTURE_COORDINATION: {RunOption.COORDINATION: CoordinationRule.MIXTURE},
    Setting.ENTROPIC_COORDINATION: {RunOption.COORDINATION: CoordinationRule.ENTROPIC},
    Setting.NO_SHARING: {RunOption.SHARING: HotCellSharing.WITHHELD},
    Setting.COORDINATED_PATROL: {RunOption.COORDINATION: CoordinationRule.LOG_ESCAPE},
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
    assert (layout.concentration, layout.site_count) == expected.get(setting, (None, None))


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
        (Study.COMPONENTS, 10),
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
        dataset=Dataset.TON_IOT, attack=Attack.CAMOUFLAGE, families=FamilySplit.VALIDATION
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
    choice = StudyChoice(dataset=dataset, attack=attack, families=FamilySplit.VALIDATION)
    assert not has_runs(study, choice)
    with pytest.raises(ConfigurationError, match="has no runs"):
        plan_study(study, choice)


def test_a_study_returns_the_outcomes_of_its_units(monkeypatch: pytest.MonkeyPatch) -> None:
    def finish(units: tuple[WorkUnit, ...]) -> tuple[UnitResult, ...]:
        return tuple(
            UnitResult(
                unit=unit,
                outcomes=tuple(run_outcome(method, unit.seed) for method in unit.methods),
            )
            for unit in units
        )

    def finish_first(units: tuple[WorkUnit, ...]) -> tuple[UnitResult, ...]:
        return finish(units[:1])

    monkeypatch.setattr(studies, "complete_units", finish)
    monkeypatch.setattr(studies, "completed_units", finish_first)
    choice = StudyChoice(
        dataset=Dataset.TON_IOT, attack=Attack.CAMOUFLAGE, families=FamilySplit.VALIDATION
    )
    plan = plan_study(Study.DETECTION, choice)
    assert len(run_study(plan).outcomes) == 10 * len(plan.methods)
    assert len(finished_study(plan).outcomes) == len(plan.methods)
