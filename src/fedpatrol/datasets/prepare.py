from fedpatrol.paths import raw_source
from fedpatrol.runtime.logs import emit, stage
from fedpatrol.types import DataIntegrityError, Dataset, LogEvent, LogField, LogLevel


@stage
def require_raw_sources() -> tuple[Dataset, ...]:
    missing = [f"{raw_source(dataset)}" for dataset in Dataset if not raw_source(dataset).exists()]
    if missing:
        raise DataIntegrityError(f"Raw data is missing: {missing}")
    for dataset in Dataset:
        emit(LogLevel.INFO, LogEvent.DATASET_FOUND, {LogField.DATASET: dataset})
    return tuple(Dataset)
