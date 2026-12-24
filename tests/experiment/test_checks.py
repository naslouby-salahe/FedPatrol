import pytest

from fedpatrol.experiment.checks import DoctorReport, check_setup
from fedpatrol.paths import doctor_report_path, raw_source
from fedpatrol.types import DataIntegrityError, Dataset
from tests.support.workspace import runtime_text, write_runtime_config


def _report() -> DoctorReport:
    check_setup()
    return DoctorReport.model_validate_json(doctor_report_path().read_bytes())


def test_the_report_lists_the_datasets_and_both_configuration_digests() -> None:
    report = _report()
    assert report.datasets == tuple(Dataset)
    assert report.study_config != report.runtime_config


def test_a_runtime_change_leaves_the_study_digest_alone() -> None:
    before = _report()
    write_runtime_config(runtime_text({"kept_run_logs": 7}))
    after = _report()
    assert after.runtime_config != before.runtime_config
    assert after.study_config == before.study_config


def test_missing_raw_data_stops_the_check_without_a_report() -> None:
    raw_source(Dataset.TON_IOT).rmdir()
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        check_setup()
    assert not doctor_report_path().exists()
