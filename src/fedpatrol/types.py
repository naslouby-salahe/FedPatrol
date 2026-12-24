import math
from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import ClassVar, NewType, Self

from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

CommitId = NewType("CommitId", str)
FailureDetail = NewType("FailureDetail", str)
FailureType = NewType("FailureType", str)
FileDigest = NewType("FileDigest", str)
FileName = NewType("FileName", str)
OperationName = NewType("OperationName", str)


class FedPatrolError(Exception):
    pass


class InvalidValueError(FedPatrolError, ValueError):
    pass


class ConfigurationError(FedPatrolError):
    pass


class DataIntegrityError(FedPatrolError):
    pass


class FiniteFloat(float):
    lowest: ClassVar[float] = -math.inf
    highest: ClassVar[float] = math.inf

    def __new__(cls, value: float) -> Self:
        if not math.isfinite(value) or not cls.lowest <= value <= cls.highest:
            raise InvalidValueError(f"{cls.__name__} cannot be {value}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type[Self], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(cls, handler(float))


class NonNegativeFloat(FiniteFloat):
    lowest: ClassVar[float] = 0


class PositiveFloat(FiniteFloat):
    lowest: ClassVar[float] = math.ulp(0)


class NonNegativeInt(int):
    lowest: ClassVar[int] = 0

    def __new__(cls, value: int) -> Self:
        if value % 1 or value < cls.lowest:
            raise InvalidValueError(f"{cls.__name__} cannot be {value}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type[Self], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(cls, handler(int))


class PositiveInt(NonNegativeInt):
    lowest: ClassVar[int] = 1


class ByteCount(NonNegativeInt):
    pass


class CallCount(NonNegativeInt):
    pass


class LogRetention(PositiveInt):
    pass


class DurationSeconds(NonNegativeFloat):
    pass


class IntervalSeconds(PositiveFloat):
    pass


class Gibibytes(NonNegativeFloat):
    pass


class Percent(NonNegativeFloat):
    highest: ClassVar[float] = 100


class FrozenRecord(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class LogLevel(IntEnum):
    DEBUG = 10
    INFO = 20
    ERROR = 40


class Unit(IntEnum):
    BYTES_PER_GIBIBYTE = 1073741824
    DECADE = 10


class DeviceIndex(IntEnum):
    PRIMARY = 0


class Dataset(StrEnum):
    TON_IOT = "ton_iot"
    NBAIOT = "nbaiot"
    EDGE_IIOT = "edge_iiot"
    GOTHAM = "gotham"


class SourcePattern(StrEnum):
    PYTHON = "*.py"
    RUN_LOG = "*.jsonl"


class GitRecord(StrEnum):
    HEAD = "HEAD"
    PACKED_REFS = "packed-refs"
    SYMBOLIC = "ref: "


class LoggerName(StrEnum):
    APPLICATION = "fedpatrol"


class LogFileFormat(StrEnum):
    RUN_STAMP = "%Y%m%dT%H%M%S%fZ.jsonl"


class LogVerbosity(StrEnum):
    INFO = "info"
    DEBUG = "debug"


class LogEvent(StrEnum):
    OPERATION_STARTED = "operation_started"
    OPERATION_FINISHED = "operation_finished"
    OPERATION_FAILED = "operation_failed"
    RUN_STARTED = "run_started"
    TIMING = "operation_timing"
    RUN_FINISHED = "run_finished"
    DATASET_FOUND = "dataset_found"
    RESOURCE_SAMPLE = "resource_sample"
    RESOURCE_SUMMARY = "resource_summary"
    RESOURCE_UNREADABLE = "resource_unreadable"


class LogField(StrEnum):
    OPERATION = "operation"
    SECONDS = "seconds"
    FAILURE_TYPE = "failure_type"
    DETAIL = "detail"
    DATASET = "dataset"
    CALLS = "calls"
    COMMIT = "commit"
    CODE = "code"
    STUDY_CONFIG = "study_config"
    RUNTIME_CONFIG = "runtime_config"
    CPU_PERCENT = "cpu_percent"
    MEMORY_GIB = "memory_gib"
    SYSTEM_MEMORY_PERCENT = "system_memory_percent"
    GPU_PERCENT = "gpu_percent"
    GPU_MEMORY_GIB = "gpu_memory_gib"


class LogTimestampFormat(StrEnum):
    ISO = "iso"


class DirectoryName(StrEnum):
    CONFIGS = "configs"
    DATA = "data"
    RAW = "raw"
    OUTPUTS = "outputs"
    LOGS = "logs"
    REPORTS = "reports"
    GIT = ".git"


class ArtifactName(StrEnum):
    STUDY_CONFIG = "study.yaml"
    RUNTIME_CONFIG = "runtime.yaml"
    DOCTOR_REPORT = "doctor.json"
    PARTIAL_SUFFIX = ".partial"


class TextEncoding(StrEnum):
    UTF8 = "utf-8"


class DigestAlgorithm(StrEnum):
    SHA256 = "sha256"


type LogFields = Mapping[
    LogField,
    OperationName
    | DurationSeconds
    | FailureType
    | FailureDetail
    | CallCount
    | Percent
    | Gibibytes
    | FileDigest
    | CommitId
    | Dataset,
]
type ResourceReading = dict[LogField, Percent | Gibibytes]
