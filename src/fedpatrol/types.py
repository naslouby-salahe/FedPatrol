import math
from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import ClassVar, NewType, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

CommitId = NewType("CommitId", str)
FailureDetail = NewType("FailureDetail", str)
FamilyName = NewType("FamilyName", str)
FeatureName = NewType("FeatureName", str)
FailureType = NewType("FailureType", str)
FileDigest = NewType("FileDigest", str)
FileName = NewType("FileName", str)
OperationName = NewType("OperationName", str)
ArrayName = NewType("ArrayName", str)
DisplayText = NewType("DisplayText", str)
PaperLabel = NewType("PaperLabel", str)
RelationName = NewType("RelationName", str)
StudyName = NewType("StudyName", str)
TableText = NewType("TableText", str)
SiteName = NewType("SiteName", str)
CategoryName = NewType("CategoryName", str)
ProtocolName = NewType("ProtocolName", str)


class FedPatrolError(Exception):
    pass


class InvalidValueError(FedPatrolError, ValueError):
    pass


class ConfigurationError(FedPatrolError):
    pass


class DataIntegrityError(FedPatrolError):
    pass


class WorkerLostError(FedPatrolError):
    pass


class PlanningError(FedPatrolError):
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


class Share(NonNegativeFloat):
    highest: ClassVar[float] = 1

    def of(self, count: NonNegativeInt) -> NonNegativeFloat:
        return NonNegativeFloat(self * count)


class NoveltyTail(Share):
    lowest: ClassVar[float] = math.ulp(1.0)


class BudgetShare(Share):
    pass


class FalsePositiveRate(Share):
    pass


class DetectionStrength(Share):
    pass


class Seed(NonNegativeInt):
    pass


class SiteCount(PositiveInt):
    pass


class SiteIndex(NonNegativeInt):
    pass


class CampaignIndex(NonNegativeInt):
    pass


class RoundCount(PositiveInt):
    pass


class RoundIndex(NonNegativeInt):
    pass


class FlowCount(NonNegativeInt):
    pass


class FeatureCount(PositiveInt):
    pass


class CellCount(PositiveInt):
    pass


class CentroidCount(PositiveInt):
    pass


class Quota(NonNegativeInt):
    pass


class StepCount(PositiveInt):
    pass


class EpochCount(PositiveInt):
    pass


class BatchSize(PositiveInt):
    pass


class LayerWidth(PositiveInt):
    pass


class StepIndex(NonNegativeInt):
    pass


class VerdictCapacity(PositiveInt):
    lowest: ClassVar[int] = 2


class LearningRate(PositiveFloat):
    pass


class Proximity(NonNegativeFloat):
    pass


class PenaltyStrength(NonNegativeFloat):
    pass


class NormLimit(PositiveFloat):
    pass


class WeightLimit(PositiveFloat):
    pass


class Tolerance(PositiveFloat):
    pass


class NeighborCount(PositiveInt):
    pass


class ClusterCount(PositiveInt):
    pass


class DishonestCount(NonNegativeInt):
    pass


class VerdictDelay(NonNegativeInt):
    pass


class SeedCount(PositiveInt):
    pass


class DividendRatio(PositiveFloat):
    pass


class TreeCount(PositiveInt):
    pass


class ScoreMargin(NonNegativeFloat):
    pass


class SuspicionSlope(PositiveFloat):
    pass


class DetectionThreshold(FiniteFloat):
    pass


class ScaledLimit(PositiveFloat):
    pass


class FeatureSpread(PositiveFloat):
    pass


class CellRadius(NonNegativeFloat):
    pass


class RestartCount(PositiveInt):
    pass


class VerdictCount(NonNegativeFloat):
    pass


class StandingLimit(PositiveFloat):
    pass


class PriorityWeight(NonNegativeFloat):
    pass


class DeviationScale(PositiveFloat):
    pass


class CampaignHorizon(PositiveFloat):
    pass


class VictimCount(PositiveFloat):
    pass


class RiskAversion(PositiveFloat):
    pass


class OverclaimFactor(PositiveFloat):
    pass


class LogRange(PositiveFloat):
    pass


class RoundingError(PositiveFloat):
    pass


class MissedShareEstimate(NonNegativeFloat):
    pass


class Objective(FiniteFloat):
    pass


class RoundDelay(NonNegativeFloat):
    pass


class Kibibytes(NonNegativeFloat):
    pass


class PanelCount(PositiveInt):
    pass


class ItemCount(NonNegativeInt):
    pass


class WorkerCount(PositiveInt):
    pass


class MemoryLimitGibibytes(PositiveFloat):
    pass


class ResampleCount(PositiveInt):
    pass


class ConfidenceLevel(Share):
    pass


class Probability(Share):
    pass


class Measurement(FiniteFloat):
    pass


class EffectSize(FiniteFloat):
    lowest: ClassVar[float] = -1
    highest: ClassVar[float] = 1


class DecimalPlaces(NonNegativeInt):
    pass


class Switch(NonNegativeInt):
    def __new__(cls, value: int) -> Self:
        if value > 1:
            raise InvalidValueError(f"{cls.__name__} must be true or false, not {value}")
        return super().__new__(cls, value)


class Coordinate(FiniteFloat):
    pass


class FileMoment(NonNegativeInt):
    pass


class Concentration(PositiveFloat):
    pass


class FrozenRecord(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class LogLevel(IntEnum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40


class Unit(IntEnum):
    BYTES_PER_KIBIBYTE = 1024
    BYTES_PER_GIBIBYTE = 1073741824
    MICROSECONDS_PER_SECOND = 1000000
    DECADE = 10


class Dataset(StrEnum):
    TON_IOT = "ton_iot"
    NBAIOT = "nbaiot"
    EDGE_IIOT = "edge_iiot"
    GOTHAM = "gotham"


class Method(StrEnum):
    FEDPATROL = "fedpatrol"
    PLANNED_PATROL = "planned_patrol"
    LOCAL_ONLY = "local_only"
    LOCAL_PATROL = "local_patrol"
    RANDOM_PATROL = "random_patrol"
    CELL_COVERAGE = "cell_coverage"
    LOGO = "logo"
    KAFAL = "kafal"
    CELEST = "celest"
    FEDMADS = "fedmads"
    IFAL = "ifal"
    NOVELTY_SAMPLING = "novelty_sampling"
    CONFORMAL_DEFERRAL = "conformal_deferral"
    SCORE_AND_RANDOM = "score_and_random"
    SCORE_RANKING = "score_ranking"
    STATIC_MODEL = "static_model"
    FULL_INSPECTION = "full_inspection"
    CENTRALIZED_NETWORK = "centralized_network"
    CENTRALIZED_TREES = "centralized_trees"


class Attack(StrEnum):
    OPPORTUNISTIC = "opportunistic"
    CAMOUFLAGE = "camouflage"
    BOUNDARY = "boundary"
    INFORMED_BOUNDARY = "informed_boundary"

    @property
    def is_evading(self) -> bool:
        return self in {Attack.BOUNDARY, Attack.INFORMED_BOUNDARY}


class FamilySplit(StrEnum):
    VALIDATION = "validation"
    CONFIRMATION = "confirmation"


class CoordinationRule(StrEnum):
    LOG_ESCAPE = "log_escape"
    ENTROPIC = "entropic"
    MIXTURE = "mixture"
    LINEAR = "linear"
    UNCOORDINATED = "uncoordinated"
    UNIFORM = "uniform"


class PursuitRule(StrEnum):
    WITHOUT_MEMORY = "without_memory"
    WITHOUT_DISCOUNT = "without_discount"
    PRIORITY_CLUSTERED = "priority_clustered"
    SECOND_OPINION = "second_opinion"
    UNSPREAD = "unspread"
    UNSIGNED = "unsigned"
    SITE_SCORE = "site_score"
    SHARED_MODEL = "shared_model"


class OodRule(StrEnum):
    LOCAL_MANIFOLD = "local_manifold"
    GLOBAL = "global"


class AlertRule(StrEnum):
    MODEL_ONLY = "model_only"
    WITHOUT_REASSIGNMENT = "without_reassignment"
    VERDICT_MEMORY = "verdict_memory"


class CalibrationRule(StrEnum):
    ONLINE_CURVED = "online_curved"
    CURVED = "curved"
    ASYMMETRIC = "asymmetric"
    COMPLEMENTARY_HT = "complementary_ht"
    FIXED = "fixed"


class LocalModelRule(StrEnum):
    LATEST = "latest"
    SEPARATE = "separate"


class LearnerRule(StrEnum):
    BUFFERED = "buffered"
    WEIGHTED_BUFFER = "weighted_buffer"
    PROXIMAL = "proximal"
    PROXIMAL_REPLAY = "proximal_replay"


class CachedStage(StrEnum):
    OUTCOMES = "outcomes"
    CAPTURES = "captures"
    STARTING_POINTS = "starting_points"
    MIXTURES = "mixtures"


class StartingArray(StrEnum):
    CENTRE = "centre"
    SPREAD = "spread"
    WEIGHTS = "weights"
    CENTROIDS = "centroids"
    CORE_RADIUS = "core_radius"


class HotCellSharing(StrEnum):
    SHARED = "shared"
    WITHHELD = "withheld"


class ArrivalPattern(StrEnum):
    STEADY = "steady"
    BURSTS = "bursts"


class UpdateRule(StrEnum):
    FEDERATED = "federated"
    LOCAL = "local"


class RunOption(StrEnum):
    UPDATES = "updates"
    BUDGET = "budget"
    BUDGET_SPREAD = "budget_spread"
    COORDINATION = "coordination"
    SHARING = "sharing"
    PATROL_SHARE = "patrol_share"
    PURSUIT = "pursuit"
    OOD = "ood"
    CALIBRATION = "calibration"
    ALERT = "alert"
    ANCHOR_SHARE = "anchor_share"
    DISTANCE_SHARE = "distance_share"
    LEARNER = "learner"
    PROXIMITY = "proximity"
    ARRIVALS = "arrivals"
    VERDICT_DELAY = "verdict_delay"
    WRONG_VERDICTS = "wrong_verdicts"
    DROPOUT = "dropout"
    DISHONEST_SITES = "dishonest_sites"


class Study(StrEnum):
    DETECTION = "detection"
    COMPONENTS = "components"
    HETEROGENEITY = "heterogeneity"
    BUDGETS = "budgets"
    ROBUSTNESS = "robustness"
    LEARNERS = "learners"
    SCALING = "scaling"


class TrafficLabel(StrEnum):
    BENIGN = "benign"


class HostField(StrEnum):
    HOST = "host"
    FAMILY = "family"
    PROTOCOL = "protocol"
    SERVICE = "service"
    STATE = "state"


class CaptureField(StrEnum):
    ROWS = "rows"
    FIRST_STARTED = "first_started"
    FAMILY = "family"
    PROTOCOL_BITS = "protocol_bits"
    COUNTED_FAMILY = "counted_family"
    OBSERVED = "observed"
    DISTINCT_FLOWS = "distinct_flows"


class FlowPart(StrEnum):
    BOOTSTRAP = "bootstrap"
    THRESHOLD = "threshold"
    STREAM = "stream"
    TEST = "test"
    ATTACK = "attack"
    ORIGIN = "origin"


class FlowMeasure(StrEnum):
    SPAN = "span"
    PACKETS = "packets"
    FORWARD_PACKETS = "forward_packets"
    BACKWARD_PACKETS = "backward_packets"
    BYTES = "bytes"
    FORWARD_BYTES = "forward_bytes"
    BACKWARD_BYTES = "backward_bytes"
    SMALLEST_PACKET = "smallest_packet"
    LARGEST_PACKET = "largest_packet"
    MEAN_SIZE = "mean_size"
    SIZE_DISPERSION = "size_dispersion"
    SIZE_DEVIATION = "size_deviation"
    PACKET_RATIO = "packet_ratio"
    BYTE_RATIO = "byte_ratio"
    DURATION = "duration"
    MEAN_GAP = "mean_gap"
    WIDEST_GAP = "widest_gap"
    LONGEST_GAP = "longest_gap"
    GAP_DISPERSION = "gap_dispersion"
    GAP_DEVIATION = "gap_deviation"
    SYN_PACKETS = "syn_packets"
    ACK_PACKETS = "ack_packets"
    FIN_PACKETS = "fin_packets"
    RST_PACKETS = "rst_packets"
    PSH_PACKETS = "psh_packets"
    URG_PACKETS = "urg_packets"
    HOP_LIMITS = "hop_limits"
    MEAN_HOP_LIMIT = "mean_hop_limit"
    RECEIVE_WINDOWS = "receive_windows"
    MEAN_RECEIVE_WINDOW = "mean_receive_window"


class ThreadLimit(StrEnum):
    OPENMP = "OMP_NUM_THREADS"
    OPENBLAS = "OPENBLAS_NUM_THREADS"
    MKL = "MKL_NUM_THREADS"


class Measure(StrEnum):
    FALSE_POSITIVE_RATE = "false_positive_rate"
    FIXED_FALSE_POSITIVE_RATE = "fixed_false_positive_rate"
    FIXED_NOVEL_DETECTION = "fixed_novel_detection"
    STREAM_FALSE_POSITIVE_RATE = "stream_false_positive_rate"
    HORIZON_MISSED_MALWARE = "horizon_missed_malware"
    STRICT_FALSE_POSITIVE_RATE = "strict_false_positive_rate"
    NOVEL_DETECTION = "novel_detection"
    STRICT_NOVEL_DETECTION = "strict_novel_detection"
    MATCHED_DETECTION = "matched_detection"
    STRICT_MATCHED_DETECTION = "strict_matched_detection"
    WEAKEST_FAMILY_DETECTION = "weakest_family_detection"
    RANKING_QUALITY = "ranking_quality"
    PRECISION_QUALITY = "precision_quality"
    KNOWN_DETECTION = "known_detection"
    EVADER_DETECTION = "evader_detection"
    POOLED_MATCHED_DETECTION = "pooled_matched_detection"
    ATTACKED_SITE_DETECTION = "attacked_site_detection"
    UNEXPOSED_PEER_DETECTION = "unexposed_peer_detection"
    NOVEL_FLOWS = "novel_flows"
    MISSED_MALWARE = "missed_malware"
    INSPECTED_MALWARE = "inspected_malware"
    DISCOVERY_DELAY = "discovery_delay"
    UNDISCOVERED_FAMILIES = "undiscovered_families"
    MEAN_INSPECTED_SHARE = "mean_inspected_share"
    MEAN_BUDGET_VIOLATION = "mean_budget_violation"
    LARGEST_BUDGET_VIOLATION = "largest_budget_violation"
    FPR_AUDIT_ERROR = "fpr_audit_error"
    PROJECTED_FPR_AUDIT_ERROR = "projected_fpr_audit_error"
    ASSISTED_FPR_AUDIT_ERROR = "assisted_fpr_audit_error"
    QUIET_AUDIT_ERROR = "quiet_audit_error"
    COORDINATION_KIBIBYTES = "coordination_kibibytes"
    MODEL_KIBIBYTES = "model_kibibytes"


class Setting(StrEnum):
    UNCHANGED = "unchanged"
    SITE_PLANNED_PATROL = "site_planned_patrol"
    LOCAL_UPDATES = "local_updates"
    NO_SHARING = "no_sharing"
    LOCAL_WITHOUT_SHARING = "local_without_sharing"
    LINEAR_CREDIT = "linear_credit"
    MIXTURE_COORDINATION = "mixture_coordination"
    ENTROPIC_COORDINATION = "entropic_coordination"
    COORDINATED_PATROL = "coordinated_patrol"
    NO_MEMORY = "no_memory"
    NO_DISCOUNT = "no_discount"
    NO_REASSIGNMENT = "no_reassignment"
    MODEL_ALERTS = "model_alerts"
    FINAL_MODEL_ONLY = "final_model_only"
    NO_DISTANCE = "no_distance"
    ONLINE_FEEDBACK = "online_feedback"
    LINEAR_FEEDBACK = "linear_feedback"
    SYMMETRIC_FEEDBACK = "symmetric_feedback"
    NO_SECOND_OPINION = "no_second_opinion"
    NO_SPREADING = "no_spreading"
    DOUBT_SPREADING = "doubt_spreading"
    GLOBAL_OOD = "global_ood"
    FIXED_THRESHOLD = "fixed_threshold"
    UNSIGNED_OPINION = "unsigned_opinion"
    SITE_SCORE_ONLY = "site_score_only"
    PURSUIT_ONLY = "pursuit_only"
    PATROL_ONLY = "patrol_only"
    PROXIMAL_LEARNER = "proximal_learner"
    PROXIMAL_REPLAY = "proximal_replay"
    WEIGHTED_BUFFER = "weighted_buffer"
    PROXIMITY_PENALTY = "proximity_penalty"
    MIXED_BUDGETS = "mixed_budgets"
    BURSTS = "bursts"
    DROPOUT = "dropout"
    CONCENTRATION = "concentration"
    BUDGET = "budget"
    VERDICT_DELAY = "verdict_delay"
    WRONG_VERDICTS = "wrong_verdicts"
    DISHONEST_SITES = "dishonest_sites"
    SITE_COUNT = "site_count"


class ComparisonRule(StrEnum):
    METHODS = "methods"
    VARIANTS = "variants"


class ComparisonDirection(StrEnum):
    REFERENCE_BETTER = "reference_better"
    REFERENCE_WORSE = "reference_worse"
    EQUAL = "equal"


class TableEntry(StrEnum):
    MISSING = "missing"
    NOT_MEASURED = "not measured"
    NO_LEVEL = "none"


class PaperFile(StrEnum):
    CATALOG = "catalog.json"
    STYLE = "journal.mplstyle"


class Extension(StrEnum):
    PDF = ".pdf"
    SVG = ".svg"
    PNG = ".png"
    CSV = ".csv"
    TEX = ".tex"


class Geometry(StrEnum):
    STEP = "step"
    LINE = "line"
    DOT = "dot"
    STRIP = "strip"
    RANGE = "range"
    LINK = "link"
    MATRIX = "matrix"
    DRAWING = "drawing"


class Element(StrEnum):
    TEXT = "text"
    ARROW = "arrow"
    RULE = "rule"
    DOT = "dot"


class Ink(StrEnum):
    BLUE = "#124e84"
    RED = "#af451d"
    TEAL = "#128177"
    BLACK = "#1d2632"
    GREY = "#556273"
    GRID = "#dbe0e5"


class Alignment(StrEnum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class LabelWeight(StrEnum):
    REGULAR = "normal"
    BOLD = "bold"


class LineStyle(StrEnum):
    DASH = "--"
    NO_LINE = "none"


class AxisScale(StrEnum):
    LINEAR = "linear"
    LOG = "log"


class ArrowOption(StrEnum):
    STYLE = "arrowstyle"
    WIDTH = "lw"
    INK = "color"


class ExportDate(StrEnum):
    PDF = "CreationDate"
    SVG = "Date"


class TableFormat(StrEnum):
    EMPHASIS = "!"
    NEW_LINE = "\n"


class PublicationArea(StrEnum):
    METHODOLOGY = "methodology"
    DATASETS = "datasets"
    DETECTION = "detection"
    COMPONENTS = "components"
    BUDGETS = "budgets"
    HETEROGENEITY = "heterogeneity"
    ROBUSTNESS = "robustness"
    LEARNERS = "learners"
    SCALING = "scaling"
    REPRODUCIBILITY = "reproducibility"


class SourcePattern(StrEnum):
    PYTHON = "*.py"
    RUN_LOG = "*.jsonl"
    TRAFFIC_TABLE = "*.csv"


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
    PROGRESS = "progress"
    WORKER_LOGS_ENDED = "worker_logs_ended"
    RESULT_REUSED = "result_reused"
    RESULT_UNREADABLE = "result_unreadable"
    RUNS_MISSING = "runs_missing"
    SITE_DROPPED = "site_dropped"
    FAMILY_DROPPED = "family_dropped"
    SHARED_FLOWS_DROPPED = "shared_flows_dropped"
    TEST_FLOWS_SEEN_ELSEWHERE = "test_flows_seen_elsewhere"
    DATASET_PREPARED = "dataset_prepared"
    QUIET_MALWARE_ESTIMATED = "quiet_malware_estimated"
    GATE_FAILED = "gate_failed"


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
    KEY = "key"
    DONE = "done"
    PLANNED = "planned"
    STUDY = "study"
    MISSING = "missing"
    SITE = "site"
    SITES = "sites"
    FAMILY = "family"
    FLOWS = "flows"
    METHOD = "method"
    ESTIMATED = "estimated"
    ACTUAL = "actual"


class LogTimestampFormat(StrEnum):
    ISO = "iso"


class DirectoryName(StrEnum):
    REPORTING = "reporting"
    CONFIGS = "configs"
    DATA = "data"
    RAW = "raw"
    OUTPUTS = "outputs"
    LOGS = "logs"
    REPORTS = "reports"
    GIT = ".git"
    CACHE = "cache"
    RESULTS = "results"
    PUBLICATION = "publication"
    STUDIES = "studies"
    FIGURES = "figures"
    TABLES = "tables"
    BACKUP = "saved_results"
    PREPARED = "prepared"
    DATASETS = "datasets"
    SPILL = "spill"
    EDGE_NORMAL_TRAFFIC = "Normal traffic"
    EDGE_ATTACK_TRAFFIC = "Attack traffic"


class ArtifactName(StrEnum):
    INDEX = "index.html"
    STUDY_CONFIG = "study.yaml"
    RUNTIME_CONFIG = "runtime.yaml"
    DOCTOR_REPORT = "doctor.json"
    GATE_REPORT = "gates.json"
    PARTIAL_SUFFIX = ".partial"
    RECORD_SUFFIX = ".json"
    ARRAYS_SUFFIX = ".npz"
    BENIGN_TRAFFIC = "benign_traffic.csv"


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
    | ItemCount
    | FlowCount
    | SiteCount
    | StudyName
    | SiteName
    | FamilyName
    | Dataset
    | Method
    | Share
    | MissedShareEstimate,
]
type ResourceReading = dict[LogField, Percent | Gibibytes]

type OptionChange = Mapping[
    RunOption,
    CoordinationRule
    | HotCellSharing
    | PursuitRule
    | OodRule
    | AlertRule
    | CalibrationRule
    | UpdateRule
    | LearnerRule
    | ArrivalPattern
    | Share
    | Proximity,
]

type StoredArray = NDArray[np.generic]
type FeatureMatrix = NDArray[np.float64]
type LabelTexts = NDArray[np.str_]
type MomentVector = NDArray[np.int64]
type FlowCounts = NDArray[np.int64]
type MeasureVector = NDArray[np.float64]
type ResampleWeights = NDArray[np.float64]
type FlowMatrix = NDArray[np.float32]
type FeatureVector = NDArray[np.float32]
type EmbeddingMatrix = NDArray[np.float32]
type ModelWeights = NDArray[np.float32]
type DropoutScales = NDArray[np.float32]
type LayerShape = tuple[LayerWidth, LayerWidth]
type ModelBatch = NDArray[np.float32]
type RowWeights = NDArray[np.float32]
type RowSchedule = NDArray[np.int64]
type DesignMatrix = NDArray[np.float64]
type WeightSchedule = NDArray[np.float32]
type ScoreVector = NDArray[np.float64]
type LabelVector = NDArray[np.bool_]
type SelectionMask = NDArray[np.bool_]
type CellMask = NDArray[np.bool_]
type SiteMask = NDArray[np.bool_]
type SiteCellMask = NDArray[np.bool_]
type CellVector = NDArray[np.int64]
type RowIndices = NDArray[np.int64]
type InclusionVector = NDArray[np.float64]
type CellRates = NDArray[np.float64]
type CellCounts = NDArray[np.float64]
type SiteCellMatrix = NDArray[np.float64]
type SiteVector = NDArray[np.float64]
type CampaignLabels = NDArray[np.int64]
type GroupSizes = NDArray[np.int64]
type BlendVector = NDArray[np.float32]
type PaperRow = tuple[PaperLabel, ...]
type PointRow = tuple[Coordinate, Coordinate, PaperLabel, PaperLabel]
type NumericValue = Measurement | Share | DividendRatio | Probability | EffectSize
type RangeCenter = Measurement | Share | DividendRatio
