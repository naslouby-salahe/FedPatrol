from collections.abc import Iterator

from fedpatrol.evaluation.outcomes import (
    DetectionQuality,
    InspectionQuality,
    RunCondition,
    RunOutcome,
)
from fedpatrol.evaluation.statistics import Scenario, StudyPlan, Treatment
from fedpatrol.types import (
    Attack,
    ComparisonRule,
    Dataset,
    FamilySplit,
    FlowCount,
    Kibibytes,
    Method,
    RoundDelay,
    Seed,
    Setting,
    Share,
    StudyName,
)

UNCHANGED = RunCondition(setting=Setting.UNCHANGED, level=None)
COMPARED = (Method.FEDPATROL, Method.LOCAL_PATROL, Method.RANDOM_PATROL)
TON_CAMOUFLAGE = Scenario(dataset=Dataset.TON_IOT, attack=Attack.CAMOUFLAGE)


def unchanged(method: Method) -> Treatment:
    return Treatment(method=method, condition=UNCHANGED)


def run_outcome(
    method: Method, seed: int, missed: float = 0.1, detected: float = 0.8
) -> RunOutcome:
    detection = DetectionQuality(
        false_positive_rate=Share(0.05),
        strict_false_positive_rate=Share(0.01),
        novel_detection=Share(detected),
        strict_novel_detection=Share(0.6),
        matched_detection=Share(0.81),
        strict_matched_detection=Share(0.61),
        weakest_family_detection=Share(0.4),
        ranking_quality=Share(0.95),
        precision_quality=Share(0.9),
        known_detection=Share(0.99),
        evader_detection=None,
        pooled_matched_detection=Share(0.82),
        attacked_site_detection=Share(0.83),
        unexposed_peer_detection=Share(0.79),
    )
    inspection = InspectionQuality(
        novel_flows=FlowCount(500),
        missed_malware=Share(missed),
        inspected_malware=Share(0.3),
        discovery_delay=RoundDelay(1.5),
        undiscovered_families=Share(0),
        mean_inspected_share=Share(0.049),
        mean_budget_violation=Share(0),
        largest_budget_violation=Share(0),
        fpr_audit_error=Share(0.004),
        quiet_audit_error=Share(0.001),
        coordination_kibibytes=Kibibytes(10.25),
        model_kibibytes=Kibibytes(80),
    )
    return RunOutcome(
        dataset=Dataset.TON_IOT,
        method=method,
        attack=Attack.CAMOUFLAGE,
        condition=UNCHANGED,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        detection=detection,
        inspection=inspection,
    )


def uninspected(method: Method, seed: int) -> RunOutcome:
    return run_outcome(method, seed).model_copy(update={"inspection": None})


def small_plan(*methods: Method, seeds: tuple[int, ...] = (1, 2, 3)) -> StudyPlan:
    return StudyPlan(
        name=StudyName("detection"),
        datasets=(Dataset.TON_IOT,),
        attacks=(Attack.CAMOUFLAGE,),
        conditions=(UNCHANGED,),
        methods=methods or COMPARED,
        families=FamilySplit.VALIDATION,
        seeds=tuple(Seed(seed) for seed in seeds),
        reference=Method.FEDPATROL,
        comparison=ComparisonRule.METHODS,
    )


def planned_outcomes(plan: StudyPlan) -> Iterator[RunOutcome]:
    for scenario in plan.scenarios:
        for position, treatment in enumerate(plan.treatments):
            for seed in plan.seeds:
                missed = 0.1 + 0.02 * position + 0.003 * seed * (1 + position)
                detected = 0.8 + 0.01 * position - 0.002 * seed
                outcome = run_outcome(treatment.method, seed, missed, detected)
                yield outcome.model_copy(
                    update={
                        "dataset": scenario.dataset,
                        "attack": scenario.attack,
                        "condition": treatment.condition,
                    }
                )
