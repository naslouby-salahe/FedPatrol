import math
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Self

import yaml
from pydantic import ValidationError, model_validator

from fedpatrol.types import (
    ArtifactName,
    Attack,
    BatchSize,
    BudgetShare,
    CallCount,
    CampaignHorizon,
    CategoryName,
    CentroidCount,
    ClusterCount,
    Concentration,
    ConfidenceLevel,
    ConfigurationError,
    Dataset,
    DecimalPlaces,
    DetectionStrength,
    DeviationScale,
    DirectoryName,
    DishonestCount,
    DisplayText,
    EpochCount,
    FalsePositiveRate,
    FamilyName,
    FeatureName,
    FeatureSpread,
    FileName,
    FlowCount,
    FlowMeasure,
    FrozenRecord,
    IntervalSeconds,
    LayerWidth,
    LearningRate,
    LogRange,
    LogRetention,
    Measure,
    MemoryLimitGibibytes,
    Method,
    NeighborCount,
    NormLimit,
    NoveltyTail,
    OverclaimFactor,
    PenaltyStrength,
    PriorityWeight,
    ProtocolName,
    Proximity,
    ResampleCount,
    RestartCount,
    RiskAversion,
    RoundCount,
    RoundIndex,
    RoundingError,
    ScaledLimit,
    ScoreMargin,
    Seed,
    SeedCount,
    Setting,
    Share,
    SiteCount,
    StandingLimit,
    StepCount,
    Study,
    SuspicionSlope,
    TextEncoding,
    Tolerance,
    TreeCount,
    VerdictCapacity,
    VerdictCount,
    VerdictDelay,
    VictimCount,
    WeightLimit,
    WorkerCount,
)


class RuntimeSettings(FrozenRecord):
    report_every_seconds: IntervalSeconds
    calls_logged_in_full: CallCount
    kept_run_logs: LogRetention
    workers: WorkerCount
    worker_memory_gib: MemoryLimitGibibytes
    models_per_batch: BatchSize
    query_threads: WorkerCount
    query_memory_gib: MemoryLimitGibibytes


class SplitSettings(FrozenRecord):
    bootstrap: Share
    threshold: Share
    stream: Share
    test: Share

    @model_validator(mode="after")
    def every_flow_belongs_to_one_part(self) -> Self:
        if not math.isclose(self.bootstrap + self.threshold + self.stream + self.test, 1):
            raise ValueError("the split shares must add up to 1")
        return self


class FamilySettings(FrozenRecord):
    known: tuple[FamilyName, ...]
    validation: tuple[FamilyName, ...]
    test: tuple[FamilyName, ...]

    @model_validator(mode="after")
    def every_family_has_one_role(self) -> Self:
        if not self.known or not self.validation or not self.test:
            raise ValueError("known, validation and test each require at least one label")
        listed = (*self.known, *self.validation, *self.test)
        if len(set(listed)) != len(listed):
            raise ValueError("a family appears in more than one role")
        return self


class NetworkFlowSettings(FrozenRecord):
    window_seconds: IntervalSeconds
    midnight_jump_seconds: IntervalSeconds
    most_attacks_per_capture: FlowCount
    features: tuple[FlowMeasure, ...]
    protocols: tuple[ProtocolName, ...]


class HostTrafficSettings(FrozenRecord):
    hosts: SiteCount
    most_attacks_per_family: FlowCount
    measures: tuple[FeatureName, ...]
    protocols: tuple[CategoryName, ...]
    services: tuple[CategoryName, ...]
    connection_states: tuple[CategoryName, ...]


class SiteMixtureSettings(FrozenRecord):
    modes: ClusterCount
    restarts: RestartCount
    batch_size: BatchSize


class DeviceTrafficSettings(FrozenRecord):
    most_attacks_per_file: FlowCount
    rows_read_per_kept_flow: FlowCount


class DatasetSettings(FrozenRecord):
    partition_seed: Seed
    splits: SplitSettings
    fewest_benign_flows: FlowCount
    fewest_attack_flows: FlowCount
    most_benign_flows: Mapping[Dataset, FlowCount]
    families: Mapping[Dataset, FamilySettings]
    network_flows: Mapping[Dataset, NetworkFlowSettings]
    hosts: HostTrafficSettings
    mixture: SiteMixtureSettings
    devices: DeviceTrafficSettings


class CampaignSettings(FrozenRecord):
    earliest_start: RoundIndex
    latest_start: RoundIndex
    most_victims: SiteCount
    most_victims_in_small_federation: SiteCount
    small_federation_below: SiteCount


class ArrivalSettings(FrozenRecord):
    window_flows: FlowCount
    flows_per_campaign: FlowCount
    burst_starts: RoundIndex
    burst_ends: RoundIndex
    burst_known_share: Share
    burst_flows_per_campaign: FlowCount
    burst_fewest_benign: FlowCount


class CamouflageSettings(FrozenRecord):
    kept_share: Share
    fewest_kept: FlowCount
    credit_memory: Share


class BoundarySettings(FrozenRecord):
    margin: ScoreMargin
    largest_blend: Share
    search_steps: StepCount


class AttackSettings(FrozenRecord):
    campaigns: CampaignSettings
    arrivals: ArrivalSettings
    camouflage: CamouflageSettings
    boundary: BoundarySettings
    false_malicious_flows: FlowCount


class DisagreementSettings(FrozenRecord):
    entropy_weight: PriorityWeight
    probability_floor: Share


class NoveltySamplingSettings(FrozenRecord):
    boundary_weight: PriorityWeight
    distance_weight: PriorityWeight
    score_weight: PriorityWeight
    steepness: SuspicionSlope


class ConformalDeferralSettings(FrozenRecord):
    calibration_flows: FlowCount
    steepness: SuspicionSlope
    margin_below: ScoreMargin
    margin_above: ScoreMargin
    steps: StepCount


class CentralizedSettings(FrozenRecord):
    novel_share: Share
    known_share: Share
    epochs: EpochCount
    learning_rate: LearningRate
    trees: TreeCount
    tree_learning_rate: LearningRate


class CelestSettings(FrozenRecord):
    global_share: Share
    trees: TreeCount
    sample_limit: FlowCount


class FedmadsSettings(FrozenRecord):
    probability_floor: Share
    embedding_floor: Tolerance
    sum_floor: Tolerance


class BaselineSettings(FrozenRecord):
    top_score_share: Share
    coverage_floor_share: Share
    patrol_share: Share
    disagreement: DisagreementSettings
    celest: CelestSettings
    fedmads: FedmadsSettings
    ifal: DisagreementSettings
    novelty: NoveltySamplingSettings
    conformal_deferral: ConformalDeferralSettings
    centralized: CentralizedSettings


class StatisticsSettings(FrozenRecord):
    resamples: ResampleCount
    confidence: ConfidenceLevel
    resampling_seed: Seed
    tie_decimals: DecimalPlaces
    comparators: tuple[Method, ...]
    compared_measures: tuple[Measure, ...]

    @model_validator(mode="after")
    def every_patrol_baseline_is_compared(self) -> Self:
        required = {
            Method.PLANNED_PATROL,
            Method.LOCAL_PATROL,
            Method.RANDOM_PATROL,
        }
        if not required <= set(self.comparators):
            raise ValueError(f"comparators must include {sorted(required)}")
        return self


class ReportingSettings(FrozenRecord):
    paper_measures: Mapping[Measure, DisplayText]
    dataset_labels: Mapping[Dataset, DisplayText]
    method_labels: Mapping[Method, DisplayText]
    attack_labels: Mapping[Attack, DisplayText]
    condition_labels: Mapping[Setting, DisplayText]
    secondary_datasets: Mapping[Dataset, DisplayText]

    @model_validator(mode="after")
    def everything_reported_has_a_label(self) -> Self:
        missing = [
            *(set(Dataset) - set(self.dataset_labels)),
            *(set(Method) - set(self.method_labels)),
            *(set(Attack) - set(self.attack_labels)),
            *(set(Setting) - set(self.condition_labels)),
        ]
        if missing:
            raise ValueError(f"reporting labels lack {sorted(missing)}")
        return self


class ScalingSettings(FrozenRecord):
    lower_quartile: Share
    upper_quartile: Share
    smallest_spread: FeatureSpread
    largest_scaled_value: ScaledLimit


class CellSettings(FrozenRecord):
    centroids: CentroidCount
    site_centroids: CentroidCount
    flows_per_site_centroid: CentroidCount
    fewest_site_flows: FlowCount
    site_restarts: RestartCount
    server_restarts: RestartCount
    batch_size: BatchSize
    core_share: Share
    profile_smoothing: VerdictCount


class HotCellSettings(FrozenRecord):
    kept_share: Share
    fewest_malicious: VerdictCount
    least_malicious_share: Share
    largest_site_count: VerdictCount


class PursuitSettings(FrozenRecord):
    hot_share: Share
    spread_share: Share
    cluster_restarts: RestartCount
    opinion_weight: PriorityWeight
    boundary_weight: PriorityWeight
    novelty_weight: PriorityWeight
    normal_consistency: DeviationScale
    benign_distance_ratio: Share
    deviation_floor: DeviationScale
    largest_standing: StandingLimit


class PatrolSettings(FrozenRecord):
    patrol_share: Share
    floor_share: Share
    campaign_horizon: CampaignHorizon
    expected_victims: VictimCount
    largest_strength: DetectionStrength
    strength_alone: DetectionStrength
    steps: StepCount
    log_escape_aversion: RiskAversion
    entropic_sharpness: RiskAversion
    worst_cell_share: Share
    largest_growth_exponent: LogRange
    overclaim_factor: OverclaimFactor
    multiplier_range: LogRange
    bisection_steps: StepCount
    smallest_share: Share
    largest_quota_error: RoundingError


class NetworkSettings(FrozenRecord):
    hidden_width: LayerWidth
    embedding_width: LayerWidth
    dropout: Share


class OptimizerSettings(FrozenRecord):
    weight_decay: PenaltyStrength
    gradient_memory: Share
    variance_memory: Share
    stability: Tolerance
    largest_gradient_norm: NormLimit


class VerdictSettings(FrozenRecord):
    capacity: VerdictCapacity
    smallest_inclusion: Share
    fewest_to_train: FlowCount
    batch_size: BatchSize
    largest_class_weight: WeightLimit
    smallest_inclusion_weight: WeightLimit
    largest_inclusion_weight: WeightLimit


class ImputerSettings(FrozenRecord):
    fewest_verdicts: FlowCount
    fewest_per_class: FlowCount
    fewest_for_embeddings: FlowCount
    smallest_inclusion: Share
    largest_weight: WeightLimit
    penalty: PenaltyStrength
    steps: StepCount
    tolerance: Tolerance
    fewest_inspected: FlowCount
    prior_flows: WeightLimit
    update_share: Share


class ProximalSettings(FrozenRecord):
    batch_size: BatchSize
    anchor_strength: PenaltyStrength
    fewest_to_replay: FlowCount
    replay_batch_size: BatchSize
    replay_share: Share
    imputer: ImputerSettings


class AggregationSettings(FrozenRecord):
    clip_multiplier: WeightLimit
    smallest_norm_limit: NormLimit
    fewest_to_clip: SiteCount
    fewest_to_trim: SiteCount


class NoveltySettings(FrozenRecord):
    fewest_reference_flows: FlowCount
    variance_floor_share: Share
    variance_floor: Tolerance


class LearningSettings(FrozenRecord):
    network: NetworkSettings
    optimizer: OptimizerSettings
    verdicts: VerdictSettings
    proximal: ProximalSettings
    aggregation: AggregationSettings
    novelty: NoveltySettings


class DetectionSettings(FrozenRecord):
    anchor_share: Share
    distance_share: Share
    novelty_tail: NoveltyTail
    novelty_bonus: ScoreMargin
    distance_neighbors: NeighborCount
    distance_limit: ScoreMargin
    curvature: Share
    audit_margin: ScoreMargin
    anchor_limit: ScoreMargin
    false_positive_rate: FalsePositiveRate
    strict_false_positive_rate: FalsePositiveRate
    smallest_target_rate: FalsePositiveRate
    largest_target_rate: FalsePositiveRate
    denominator_floor: Share
    calibration_step: Share
    propensity_floor: Share


class FirstModelSettings(FrozenRecord):
    epochs: EpochCount
    learning_rate: LearningRate
    known_share: Share
    known_flows_per_benign: Share
    fewest_known_flows: FlowCount


class BufferStartSettings(FrozenRecord):
    benign_flows: FlowCount
    known_flows: FlowCount


class RoundTrainingSettings(FrozenRecord):
    epochs: EpochCount
    proximal_epochs: EpochCount
    learning_rate: LearningRate
    smallest_proximity: Proximity
    inclusion_power: Share


class FederationSettings(FrozenRecord):
    rounds: RoundCount
    budget: BudgetShare
    smallest_budget: BudgetShare
    largest_budget: BudgetShare
    novel_stream_share: Share
    evader_flows: FlowCount
    first_model: FirstModelSettings
    buffer_start: BufferStartSettings
    training: RoundTrainingSettings


class StudyMatrix(FrozenRecord):
    datasets: tuple[Dataset, ...]
    attacks: tuple[Attack, ...]
    methods: tuple[Method, ...]
    confirmation_seeds: SeedCount

    @model_validator(mode="after")
    def validate_study_axes(self) -> Self:
        for axis in (self.datasets, self.attacks, self.methods):
            if not axis or len(set(axis)) != len(axis):
                raise ValueError("study dimensions require nonempty, distinct entries")
        return self


class ConditionSettings(FrozenRecord):
    concentrations: tuple[Concentration, ...]
    mixed_sites: SiteCount
    budgets: tuple[BudgetShare, ...]
    budget_spread: Share
    verdict_delays: tuple[VerdictDelay, ...]
    wrong_verdicts: tuple[Share, ...]
    dropout: Share
    dishonest_sites: tuple[DishonestCount, ...]
    site_counts: tuple[SiteCount, ...]
    proximity: Proximity


class ExperimentSettings(FrozenRecord):
    development_seeds: tuple[Seed, ...]
    confirmation_seeds: tuple[Seed, ...]
    matrices: Mapping[Study, StudyMatrix]
    conditions: ConditionSettings

    @model_validator(mode="after")
    def confirmation_seeds_are_kept_apart(self) -> Self:
        for seeds in (self.development_seeds, self.confirmation_seeds):
            if not seeds or len(set(seeds)) != len(seeds):
                raise ValueError("each split requires a nonempty list of distinct seeds")
        if set(self.development_seeds) & set(self.confirmation_seeds):
            raise ValueError("a seed is used for both development and confirmation")
        return self

    @model_validator(mode="after")
    def every_study_has_enough_seeds(self) -> Self:
        missing = sorted(set(Study) - set(self.matrices))
        most = max((matrix.confirmation_seeds for matrix in self.matrices.values()), default=None)
        if missing or most is None or most > len(self.confirmation_seeds):
            raise ValueError(f"matrices lack {missing} or need more than the listed seeds")
        return self


class GateSettings(FrozenRecord):
    largest_single_feature_ranking: Share
    flows_per_class: FlowCount
    budget: BudgetShare
    resamples: ResampleCount
    confidence: ConfidenceLevel
    largest_steps: StepCount
    largest_gap: Tolerance
    attacker_pace: RiskAversion


class StudyConfig(FrozenRecord):
    federation: FederationSettings
    experiments: ExperimentSettings
    gates: GateSettings
    raw_sources: Mapping[Dataset, FileName]
    datasets: DatasetSettings
    learning: LearningSettings
    detection: DetectionSettings
    scaling: ScalingSettings
    cells: CellSettings
    hot_cells: HotCellSettings
    pursuit: PursuitSettings
    patrol: PatrolSettings
    attacks: AttackSettings
    baselines: BaselineSettings
    statistics: StatisticsSettings
    reporting: ReportingSettings

    @model_validator(mode="after")
    def campaign_starts_fit_the_observation_window(self) -> Self:
        starts = self.attacks.campaigns
        if not starts.earliest_start <= starts.latest_start < self.federation.rounds:
            raise ValueError("campaign starts must be ordered and within the observed rounds")
        return self

    @model_validator(mode="after")
    def every_dataset_has_a_source(self) -> Self:
        missing = sorted(set(Dataset) - set(self.raw_sources))
        if missing:
            raise ValueError(f"raw_sources lacks {missing}")
        return self

    @model_validator(mode="after")
    def compared_measures_are_published(self) -> Self:
        unlabelled = set(self.statistics.compared_measures) - set(self.reporting.paper_measures)
        if unlabelled:
            raise ValueError(f"paper_measures lacks {sorted(unlabelled)}")
        return self


def load_config[Record: FrozenRecord](path: Path, model: type[Record]) -> Record:
    try:
        text = path.read_text(encoding=TextEncoding.UTF8)
        return model.model_validate(yaml.safe_load(text))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigurationError(f"Invalid configuration {path}: {error}") from error


def study_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.STUDY_CONFIG


def runtime_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.RUNTIME_CONFIG


@cache
def runtime_settings() -> RuntimeSettings:
    return load_config(runtime_config_path(), RuntimeSettings)


@cache
def study_config() -> StudyConfig:
    return load_config(study_config_path(), StudyConfig)
