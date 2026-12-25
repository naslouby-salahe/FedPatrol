from collections.abc import Mapping, Sequence

from fedpatrol.config import study_config
from fedpatrol.evaluation.outcomes import RunCondition, RunOutcome
from fedpatrol.evaluation.statistics import StudyPlan
from fedpatrol.experiment.runs import WorkUnit, complete_units, completed_units
from fedpatrol.federation.setup import RunOptions, SiteLayout, standard_options
from fedpatrol.runtime.logs import stage
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    BudgetShare,
    CalibrationRule,
    ComparisonRule,
    Concentration,
    ConfigurationError,
    CoordinationRule,
    Dataset,
    DishonestCount,
    FamilySplit,
    FrozenRecord,
    HotCellSharing,
    LearnerRule,
    Measurement,
    Method,
    OodRule,
    OptionChange,
    PursuitRule,
    RunOption,
    Seed,
    Setting,
    Share,
    SiteCount,
    Study,
    StudyName,
    VerdictDelay,
)


class StudyChoice(FrozenRecord):
    dataset: Dataset | None
    attack: Attack | None
    families: FamilySplit


class StudyResult(FrozenRecord):
    plan: StudyPlan
    outcomes: tuple[RunOutcome, ...]


def _fixed_change(setting: Setting) -> OptionChange:
    conditions = study_config().experiments.conditions
    changes: Mapping[Setting, OptionChange] = {
        Setting.SITE_PLANNED_PATROL: {RunOption.COORDINATION: CoordinationRule.UNCOORDINATED},
        Setting.LINEAR_CREDIT: {RunOption.COORDINATION: CoordinationRule.LINEAR},
        Setting.MIXTURE_COORDINATION: {RunOption.COORDINATION: CoordinationRule.MIXTURE},
        Setting.ENTROPIC_COORDINATION: {RunOption.COORDINATION: CoordinationRule.ENTROPIC},
        Setting.NO_SHARING: {RunOption.SHARING: HotCellSharing.WITHHELD},
        Setting.COORDINATED_PATROL: {RunOption.COORDINATION: CoordinationRule.LOG_ESCAPE},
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
            Setting.NO_SHARING,
            Setting.LINEAR_CREDIT,
            Setting.MIXTURE_COORDINATION,
            Setting.ENTROPIC_COORDINATION,
            Setting.COORDINATED_PATROL,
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
    return StudyName("_".join(part for part in parts if part is not None))


def has_runs(study: Study, choice: StudyChoice) -> bool:
    matrix = study_config().experiments.matrices[study]
    return (choice.dataset is None or choice.dataset in matrix.datasets) and (
        choice.attack is None or choice.attack in matrix.attacks
    )


def plan_study(study: Study, choice: StudyChoice) -> StudyPlan:
    settings = study_config().experiments
    matrix = settings.matrices[study]
    if not has_runs(study, choice):
        raise ConfigurationError(f"The {study} study has no runs for {choice}")
    is_final = choice.families is FamilySplit.CONFIRMATION
    is_about_variants = study in {Study.COMPONENTS, Study.LEARNERS}
    seeds: tuple[Seed, ...] = settings.development_seeds
    if is_final:
        seeds = settings.confirmation_seeds[: matrix.confirmation_seeds]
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


@stage
def run_study(plan: StudyPlan) -> StudyResult:
    finished = complete_units(study_units(plan))
    return StudyResult(plan=plan, outcomes=tuple(run for unit in finished for run in unit.outcomes))


@stage
def finished_study(plan: StudyPlan) -> StudyResult:
    finished = completed_units(study_units(plan))
    return StudyResult(plan=plan, outcomes=tuple(run for unit in finished for run in unit.outcomes))
