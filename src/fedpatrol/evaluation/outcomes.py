from typing import Self

from pydantic import model_validator

from fedpatrol.types import (
    Attack,
    Dataset,
    FamilySplit,
    FlowCount,
    FrozenRecord,
    Kibibytes,
    Measurement,
    Method,
    RoundDelay,
    Seed,
    Setting,
    Share,
)


class DetectionQuality(FrozenRecord):
    false_positive_rate: Share
    strict_false_positive_rate: Share
    novel_detection: Share
    strict_novel_detection: Share
    matched_detection: Share
    strict_matched_detection: Share
    weakest_family_detection: Share
    ranking_quality: Share
    precision_quality: Share
    known_detection: Share
    evader_detection: Share | None
    pooled_matched_detection: Share
    attacked_site_detection: Share | None
    unexposed_peer_detection: Share | None


class InspectionQuality(FrozenRecord):
    novel_flows: FlowCount
    missed_malware: Share
    inspected_malware: Share
    discovery_delay: RoundDelay
    undiscovered_families: Share
    mean_inspected_share: Share
    mean_budget_violation: Share
    largest_budget_violation: Share
    fpr_audit_error: Share
    quiet_audit_error: Share
    coordination_kibibytes: Kibibytes
    model_kibibytes: Kibibytes


class RunCondition(FrozenRecord):
    setting: Setting
    level: Measurement | None

    @model_validator(mode="after")
    def only_swept_settings_have_a_level(self) -> Self:
        is_swept = self.setting in {
            Setting.CONCENTRATION,
            Setting.BUDGET,
            Setting.VERDICT_DELAY,
            Setting.WRONG_VERDICTS,
            Setting.DISHONEST_SITES,
            Setting.SITE_COUNT,
        }
        if is_swept == (self.level is None):
            raise ValueError(f"{self.setting} cannot have the level {self.level}")
        return self


class RunOutcome(FrozenRecord):
    dataset: Dataset
    method: Method
    attack: Attack
    condition: RunCondition
    families: FamilySplit
    seed: Seed
    detection: DetectionQuality
    inspection: InspectionQuality | None
