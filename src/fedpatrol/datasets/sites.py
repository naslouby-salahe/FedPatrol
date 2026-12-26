from __future__ import annotations

import resource
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import runtime_settings, study_config
from fedpatrol.paths import query_spill_directory
from fedpatrol.runtime.logs import emit, step
from fedpatrol.types import (
    DataIntegrityError,
    Dataset,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    FlowCount,
    FlowMatrix,
    LabelTexts,
    LogEvent,
    LogField,
    LogLevel,
    RowIndices,
    Share,
    SiteName,
    StoredArray,
    Unit,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


@dataclass(frozen=True, slots=True)
class SiteFlows:
    name: SiteName
    bootstrap: FlowMatrix
    threshold: FlowMatrix
    stream: FlowMatrix
    test: FlowMatrix

    def trainable(self) -> tuple[FlowMatrix, ...]:
        return (self.bootstrap, self.threshold, self.stream)


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    dataset: Dataset
    features: tuple[FeatureName, ...]
    sites: tuple[SiteFlows, ...]
    attacks: Mapping[FamilyName, FlowMatrix]
    known_families: tuple[FamilyName, ...]
    validation_families: tuple[FamilyName, ...]
    test_families: tuple[FamilyName, ...]
    attack_origins: Mapping[FamilyName, LabelTexts]
    duplicate_share: Share


@dataclass(frozen=True, slots=True)
class AttackPool:
    rows: FeatureMatrix
    origins: LabelTexts


@dataclass(frozen=True, slots=True)
class LabelledFlows:
    flows: Mapping[FamilyName, FlowMatrix]
    origins: Mapping[FamilyName, LabelTexts]


@dataclass(frozen=True, slots=True)
class MeasuredTraffic:
    dataset: Dataset
    features: tuple[FeatureName, ...]
    benign: Mapping[SiteName, FeatureMatrix]
    attacks: Mapping[FamilyName, AttackPool]
    duplicate_share: Share


@step
def configure_query_db(db: DuckDBPyConnection) -> None:
    settings = runtime_settings()
    spill = query_spill_directory()
    spill.mkdir(parents=True, exist_ok=True)
    soft_limit = resource.getrlimit(resource.RLIMIT_DATA)[0]
    limit_gib = settings.query_memory_gib
    if soft_limit > 0 and soft_limit != resource.RLIM_INFINITY:
        limit_gib = min(limit_gib, soft_limit / Unit.BYTES_PER_GIBIBYTE / 2)
    db.execute("set threads = ?", [settings.query_threads])
    db.execute("set memory_limit = ?", [f"{limit_gib:.2f}GiB"])
    db.execute("set temp_directory = ?", [spill.as_posix()])


def _row_keys(rows: FeatureMatrix) -> StoredArray:
    cells = np.ascontiguousarray(rows + 0.0)
    return cells.view(np.dtype(f"V{cells.shape[1] * cells.itemsize}")).ravel()


def first_occurrences(rows: FeatureMatrix) -> RowIndices:
    return np.sort(np.unique(_row_keys(rows), return_index=True)[1]).astype(np.int64)


def without_gaps(rows: FeatureMatrix) -> FeatureMatrix:
    return np.nan_to_num(rows, nan=0, posinf=0, neginf=0)


def compress(rows: FeatureMatrix) -> FlowMatrix:
    return (np.sign(rows) * np.log1p(np.abs(rows))).astype(np.float32)


def split_site(name: SiteName, rows: FeatureMatrix) -> SiteFlows:
    if len(first_occurrences(rows)) != len(rows):
        raise DataIntegrityError(f"Site {name} would share flows between its splits")
    shares = study_config().datasets.splits
    ends = np.cumsum([shares.bootstrap, shares.threshold, shares.stream]) * len(rows)
    bootstrap, threshold, stream, test = np.split(compress(rows), np.rint(ends).astype(np.int64))
    return SiteFlows(name, bootstrap, threshold, stream, test)


def _split_sites(traffic: MeasuredTraffic) -> tuple[SiteFlows, ...]:
    settings = study_config().datasets
    sites: list[SiteFlows] = []
    for name, measured in traffic.benign.items():
        unique = measured[first_occurrences(measured)]
        if len(unique) < settings.fewest_benign_flows:
            fields = {
                LogField.DATASET: traffic.dataset,
                LogField.SITE: name,
                LogField.FLOWS: FlowCount(len(unique)),
            }
            emit(LogLevel.WARNING, LogEvent.SITE_DROPPED, fields)
            continue
        sites.append(split_site(name, unique[: settings.most_benign_flows[traffic.dataset]]))
    return tuple(sites)


def _report_shared_test_flows(dataset: Dataset, sites: tuple[SiteFlows, ...]) -> None:
    for site in sites:
        others = [part for other in sites if other is not site for part in other.trainable()]
        if not others:
            continue
        elsewhere = np.unique(_row_keys(np.concatenate(others).astype(np.float64)))
        shared = np.isin(_row_keys(site.test.astype(np.float64)), elsewhere)
        fields = {
            LogField.DATASET: dataset,
            LogField.SITE: site.name,
            LogField.FLOWS: FlowCount(len(np.flatnonzero(shared))),
        }
        emit(LogLevel.INFO, LogEvent.TEST_FLOWS_SEEN_ELSEWHERE, fields)


def _report_loss(
    traffic: MeasuredTraffic, family: FamilyName, event: LogEvent, count: FlowCount
) -> None:
    level = LogLevel.WARNING if event is LogEvent.FAMILY_DROPPED else LogLevel.INFO
    fields = {
        LogField.DATASET: traffic.dataset,
        LogField.FAMILY: family,
        LogField.FLOWS: count,
    }
    emit(level, event, fields)


def _separate_families(traffic: MeasuredTraffic) -> LabelledFlows:
    settings = study_config().datasets
    roles = settings.families[traffic.dataset]
    empty = np.empty((0, len(traffic.features)), dtype=np.float64)
    seen_keys = _row_keys(empty)
    absent = AttackPool(empty, np.empty(0, dtype=np.str_))
    flows: dict[FamilyName, FlowMatrix] = {}
    origins: dict[FamilyName, LabelTexts] = {}
    for family in (*roles.known, *roles.validation, *roles.test):
        pool = traffic.attacks.get(family, absent)
        if not len(pool.rows):
            _report_loss(traffic, family, LogEvent.FAMILY_DROPPED, FlowCount(0))
            continue
        pool_keys = _row_keys(pool.rows)
        unique_indices = np.sort(np.unique(pool_keys, return_index=True)[1]).astype(np.int64)
        unique_keys = pool_keys[unique_indices]
        own = unique_indices[~np.isin(unique_keys, seen_keys)]
        shared = FlowCount(len(unique_indices) - len(own))
        seen_keys = np.concatenate([seen_keys, pool_keys[own]])
        if shared:
            _report_loss(traffic, family, LogEvent.SHARED_FLOWS_DROPPED, shared)
        if len(own) < settings.fewest_attack_flows:
            _report_loss(traffic, family, LogEvent.FAMILY_DROPPED, FlowCount(len(own)))
            continue
        flows[family] = compress(pool.rows[own])
        if len(pool.origins):
            origins[family] = pool.origins[own]
    return LabelledFlows(flows, origins)


def assemble(traffic: MeasuredTraffic) -> PreparedDataset:
    sites = _split_sites(traffic)
    if not sites:
        raise DataIntegrityError(f"No site of {traffic.dataset} has enough unique benign flows")
    _report_shared_test_flows(traffic.dataset, sites)
    attacks = _separate_families(traffic)
    roles = study_config().datasets.families[traffic.dataset]
    return PreparedDataset(
        dataset=traffic.dataset,
        features=traffic.features,
        sites=sites,
        attacks=attacks.flows,
        known_families=tuple(family for family in roles.known if family in attacks.flows),
        validation_families=tuple(family for family in roles.validation if family in attacks.flows),
        test_families=tuple(family for family in roles.test if family in attacks.flows),
        attack_origins=attacks.origins,
        duplicate_share=traffic.duplicate_share,
    )
