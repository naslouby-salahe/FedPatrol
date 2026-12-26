import pytest
from pydantic import ValidationError

from fedpatrol.evaluation.outcomes import InspectionQuality, RunCondition
from fedpatrol.types import FlowCount, Kibibytes, Measurement, RoundDelay, Setting, Share

SWEPT = (
    Setting.CONCENTRATION,
    Setting.BUDGET,
    Setting.VERDICT_DELAY,
    Setting.WRONG_VERDICTS,
    Setting.DISHONEST_SITES,
    Setting.SITE_COUNT,
)


def _inspection() -> InspectionQuality:
    return InspectionQuality(
        novel_flows=FlowCount(120),
        missed_malware=Share(0.25),
        inspected_malware=Share(0.5),
        discovery_delay=RoundDelay(1.5),
        undiscovered_families=Share(0),
        mean_inspected_share=Share(0.05),
        mean_budget_violation=Share(0),
        largest_budget_violation=Share(0),
        fpr_audit_error=Share(0.01),
        quiet_audit_error=Share(0.002),
        coordination_kibibytes=Kibibytes(10.25),
        model_kibibytes=Kibibytes(80),
    )


def test_an_outcome_survives_being_stored_and_read_back() -> None:
    record = _inspection()
    assert InspectionQuality.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    "damage", [("0.25", "1.25"), ("0.25", "NaN"), ("missed_malware", "misses")]
)
def test_a_stored_outcome_with_a_bad_value_or_field_is_rejected(damage: tuple[str, str]) -> None:
    text = _inspection().model_dump_json().replace(*damage)
    with pytest.raises(ValidationError):
        _ = InspectionQuality.model_validate_json(text)


@pytest.mark.parametrize("setting", list(Setting))
def test_only_swept_settings_take_a_level(setting: Setting) -> None:
    level = Measurement(0) if setting in SWEPT else None
    assert RunCondition(setting=setting, level=level).level == level
    with pytest.raises(ValidationError, match="cannot have the level"):
        _ = RunCondition(setting=setting, level=None if setting in SWEPT else Measurement(0))
