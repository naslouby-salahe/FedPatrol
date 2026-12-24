from fedpatrol.config import runtime_settings, study_config
from fedpatrol.datasets.prepare import require_raw_sources
from fedpatrol.paths import doctor_report_path
from fedpatrol.runtime.logs import stage
from fedpatrol.runtime.storage import fingerprint, write_record
from fedpatrol.types import Dataset, FileDigest, FrozenRecord


class DoctorReport(FrozenRecord):
    datasets: tuple[Dataset, ...]
    study_config: FileDigest
    runtime_config: FileDigest


@stage
def check_setup() -> None:
    report = DoctorReport(
        datasets=require_raw_sources(),
        study_config=fingerprint(study_config()),
        runtime_config=fingerprint(runtime_settings()),
    )
    write_record(doctor_report_path(), report)
