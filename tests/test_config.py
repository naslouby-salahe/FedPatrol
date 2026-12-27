import pytest

from fedpatrol.config import runtime_config_path, runtime_settings, study_config, study_config_path
from fedpatrol.types import ConfigurationError, Dataset
from tests.support import (
    REPOSITORY_STUDY,
    reload_configuration,
    write_runtime_config,
    write_study_config,
)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("    - planned_patrol\n", "comparators must include"),
        ("    - local_patrol\n", "comparators must include"),
        ("    novel_detection: Detection at site threshold\n", "paper_measures lacks"),
        ("    kafal: KAFAL\n", "reporting labels lack"),
    ],
)
def test_the_study_cannot_drop_a_required_comparison_or_label(line: str, reason: str) -> None:
    assert REPOSITORY_STUDY.count(line) == 1
    write_study_config(REPOSITORY_STUDY.replace(line, ""))
    with pytest.raises(ConfigurationError, match=reason):
        _ = study_config()


def test_the_study_names_a_raw_source_for_every_dataset() -> None:
    assert set(study_config().raw_sources) == set(Dataset)


def test_each_file_is_read_once() -> None:
    assert study_config() is study_config()
    assert runtime_settings() is runtime_settings()


@pytest.mark.parametrize("text", ["raw_sources: {}\n", "raw_sources: [\n", "unknown: 1\n"])
def test_an_invalid_study_file_is_named_in_the_error(text: str) -> None:
    write_study_config(text)
    with pytest.raises(ConfigurationError, match=str(study_config_path())):
        _ = study_config()


def test_an_impossible_runtime_value_is_rejected() -> None:
    write_runtime_config("report_every_seconds: .nan\n")
    with pytest.raises(ConfigurationError, match="report_every_seconds"):
        _ = runtime_settings()


def test_a_missing_file_is_a_configuration_error() -> None:
    runtime_config_path().unlink()
    reload_configuration()
    with pytest.raises(ConfigurationError, match=str(runtime_config_path())):
        _ = runtime_settings()


@pytest.mark.parametrize("latest", [1, 20])
def test_campaigns_must_start_in_the_observed_rounds(latest: int) -> None:
    write_study_config(REPOSITORY_STUDY.replace("latest_start: 5", f"latest_start: {latest}"))
    with pytest.raises(ConfigurationError, match="campaign starts"):
        study_config()


@pytest.mark.parametrize(
    ("original", "replacement", "reason"),
    [
        ("validation: [backdoor, injection]", "validation: []", "each require"),
        ("validation: [backdoor, injection]", "validation: [ddos]", "more than one role"),
        ("[31, 32,", "[31, 31,", "distinct seeds"),
        ("[201, 202,", "[201, 201,", "distinct seeds"),
        ("[201, 202,", "[31, 202,", "both development and confirmation"),
        ("methods: [fedpatrol]", "methods: []", "study dimensions"),
        ("methods: [fedpatrol]", "methods: [fedpatrol, fedpatrol]", "study dimensions"),
    ],
)
def test_study_rejects_invalid_protocol_before_execution(
    original: str, replacement: str, reason: str
) -> None:
    assert original in REPOSITORY_STUDY
    write_study_config(REPOSITORY_STUDY.replace(original, replacement, 1))
    with pytest.raises(ConfigurationError, match=reason):
        study_config()
