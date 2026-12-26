import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import (
    runtime_settings,
    study_config,
)
from fedpatrol.core.cells import (
    Codebook,
    FlowScaler,
    cell_profile,
    fit_codebook,
    fit_scaler,
)
from fedpatrol.core.patrol import (
    PatrolProblem,
    best_response,
    coverage_credit,
    detection_strength,
)
from fedpatrol.datasets.flows import PreparedDataset
from fedpatrol.datasets.prepare import (
    prepare_dataset,
    require_raw_sources,
)
from fedpatrol.paths import (
    doctor_report_path,
    experiment_source_files,
    gate_report_path,
    prepared_manifest_path,
)
from fedpatrol.runtime.execution import (
    experiment_fingerprint,
    file_digest,
    fingerprint,
    read_record,
    run_in_processes,
    sources_fingerprint,
    write_record,
)
from fedpatrol.runtime.logs import (
    emit,
    stage,
    step,
)
from fedpatrol.types import (
    CellVector,
    DataIntegrityError,
    Dataset,
    DividendRatio,
    FailureDetail,
    FamilyName,
    FeatureName,
    FileDigest,
    FlowMatrix,
    FrozenRecord,
    ItemCount,
    LogEvent,
    LogField,
    LogLevel,
    OperationName,
    ScoreVector,
    Share,
    SiteCellMatrix,
    SiteCount,
)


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


class FeatureLeak(FrozenRecord):
    feature: FeatureName
    ranking_quality: Share


class SiteDifferences(FrozenRecord):
    mean_profile_distance: Share
    dividend: DividendRatio
    largest_possible_dividend: DividendRatio
    resampled_lower: DividendRatio
    resampled_upper: DividendRatio


class FamilyCoherence(FrozenRecord):
    family: FamilyName
    sites_compared: ItemCount
    core_share: Share
    likeness_across_sites: Share | None


class GateReport(FrozenRecord):
    dataset: Dataset
    leaks: tuple[FeatureLeak, ...]
    differences: SiteDifferences
    coherence: tuple[FamilyCoherence, ...]


class GateInputs(FrozenRecord):
    code: FileDigest
    manifests: Mapping[Dataset, FileDigest]


class GateSummary(FrozenRecord):
    reports: tuple[GateReport, ...]
    study_config: FileDigest


class GateReports(GateSummary):
    inputs: GateInputs


@dataclass(frozen=True, slots=True)
class Dividends:
    achieved: ScoreVector
    possible: ScoreVector


@dataclass(frozen=True, slots=True)
class CellMap:
    scaler: FlowScaler
    codebook: Codebook

    def cells(self, flows: FlowMatrix) -> CellVector:
        return self.codebook.assign(self.scaler.apply(flows))


def _open_families(prepared: PreparedDataset) -> tuple[FamilyName, ...]:
    return (*prepared.known_families, *prepared.validation_families)


@step
def find_leaks(prepared: PreparedDataset) -> tuple[FeatureLeak, ...]:
    from sklearn.metrics import roc_auc_score

    settings = study_config()
    generator = np.random.default_rng(settings.datasets.partition_seed)
    benign = np.concatenate([site.bootstrap for site in prepared.sites])
    attacks = np.concatenate([prepared.attacks[family] for family in _open_families(prepared)])
    count = min(settings.gates.flows_per_class, len(benign), len(attacks))
    sample = np.concatenate(
        [generator.permutation(benign)[:count], generator.permutation(attacks)[:count]]
    )
    labels = (np.arange(len(sample)) >= count).astype(np.float64)
    rankings = [
        Share(min(roc_auc_score(labels, sample[:, [column]].ravel()), 1))
        for column in range(len(prepared.features))
    ]
    either_way = [Share(max(ranking, 1 - ranking)) for ranking in rankings]
    return tuple(
        FeatureLeak(feature=feature, ranking_quality=ranking)
        for feature, ranking in zip(prepared.features, either_way, strict=True)
        if ranking >= settings.gates.largest_single_feature_ranking
    )


@step
def coordination_dividends(profiles: SiteCellMatrix, sites: SiteCount) -> Dividends:
    settings = study_config().gates
    strength = detection_strength(sites)
    problem = PatrolProblem(
        profiles=profiles,
        budgets=np.full(len(profiles), settings.budget),
        strength=strength,
        overclaiming=np.zeros_like(profiles, dtype=np.bool_),
    )

    def total_credit(rates: SiteCellMatrix) -> SiteCellMatrix:
        by_group = coverage_credit(rates, strength).reshape(-1, sites, np.size(rates, axis=1))
        return np.sum(by_group, axis=1)

    average = np.full_like(profiles, settings.budget)
    seen: SiteCellMatrix = np.zeros_like(total_credit(average))
    prices = np.full_like(seen, 1 / np.size(seen, axis=1))
    highest = np.full(len(seen), np.inf)
    lowest = np.min(total_credit(average), axis=1)
    for turn in range(1, settings.largest_steps + 1):
        rates = best_response(np.repeat(prices, sites, axis=0), problem)
        credit = total_credit(rates)
        highest = np.minimum(highest, np.sum(prices * credit, axis=1))
        pace = 2 / (turn + 1)
        average = average + pace * (rates - average)
        seen = seen + pace * (credit - seen)
        lowest = np.maximum(lowest, np.min(total_credit(average), axis=1))
        if np.all(highest - lowest <= settings.largest_gap * highest):
            break
        expected = seen + pace * credit
        pull = settings.attacker_pace * math.sqrt(turn)
        weights = np.exp(-pull * (expected - np.min(expected, axis=1, keepdims=True)))
        prices = weights / np.sum(weights, axis=1, keepdims=True)
    alone = -np.expm1(-np.min(total_credit(np.full_like(profiles, settings.budget)), axis=1))
    return Dividends(achieved=-np.expm1(-lowest) / alone, possible=-np.expm1(-highest) / alone)


@step
def measure_site_differences(
    prepared: PreparedDataset, site_cells: Sequence[CellVector], codebook: Codebook
) -> SiteDifferences:
    settings = study_config()
    generator = np.random.default_rng(settings.datasets.partition_seed)
    count = codebook.cell_count
    profiles = np.stack([cell_profile(cells, count) for cells in site_cells])
    resampled = [
        cell_profile(generator.choice(cells, size=len(cells)), count)
        for _ in range(settings.gates.resamples)
        for cells in site_cells
    ]
    dividends = coordination_dividends(
        np.concatenate([profiles, np.stack(resampled)]), SiteCount(len(prepared.sites))
    )
    tail = (1 - settings.gates.confidence) / 2
    pairs = len(profiles) * (len(profiles) - 1)
    gaps: SiteCellMatrix = np.abs(np.expand_dims(profiles, 1) - profiles)
    distance = np.sum(gaps) / (2 * pairs)
    return SiteDifferences(
        mean_profile_distance=Share(min(distance, 1)),
        dividend=DividendRatio(np.mean(dividends.achieved[:1])),
        largest_possible_dividend=DividendRatio(np.mean(dividends.possible[:1])),
        resampled_lower=DividendRatio(np.quantile(dividends.achieved[1:], tail)),
        resampled_upper=DividendRatio(np.quantile(dividends.achieved[1:], 1 - tail)),
    )


def _likeness(histograms: SiteCellMatrix) -> Share | None:
    sites = len(histograms)
    if sites <= 1:
        return None
    own = np.sum(histograms**2)
    across = np.sum(np.sum(histograms, axis=0) ** 2) - own
    return Share(min(across / ((sites - 1) * own), 1))


@step
def measure_coherence(prepared: PreparedDataset, places: CellMap) -> tuple[FamilyCoherence, ...]:
    fewest = study_config().datasets.fewest_attack_flows
    count = places.codebook.cell_count
    centroids = len(places.codebook.centroids)
    measured: list[FamilyCoherence] = []
    for family in _open_families(prepared):
        cells = places.cells(prepared.attacks[family])
        origins = prepared.attack_origins.get(family, np.empty(0, dtype=np.str_))
        names, owners = np.unique(origins, return_inverse=True)
        by_site = [cells[np.isin(owners, site)] for site in range(len(names))]
        compared = [own for own in by_site if len(own) >= fewest]
        shares = [np.bincount(own, minlength=count) / len(own) for own in compared]
        measured.append(
            FamilyCoherence(
                family=family,
                sites_compared=ItemCount(len(compared)),
                core_share=Share(np.mean(cells < centroids)),
                likeness_across_sites=_likeness(np.stack(shares)) if shares else None,
            )
        )
    return tuple(measured)


@step
def inspect_dataset(dataset: Dataset) -> GateReport:
    prepared = prepare_dataset(dataset)
    pools = [site.bootstrap for site in prepared.sites]
    scaler = fit_scaler(pools)
    codebook = fit_codebook(
        [scaler.apply(pool) for pool in pools], study_config().datasets.partition_seed
    )
    places = CellMap(scaler, codebook)
    report = GateReport(
        dataset=prepared.dataset,
        leaks=find_leaks(prepared),
        differences=measure_site_differences(
            prepared, [places.cells(site.stream) for site in prepared.sites], codebook
        ),
        coherence=measure_coherence(prepared, places),
    )
    for leak in report.leaks:
        fields = {
            LogField.DATASET: report.dataset,
            LogField.DETAIL: FailureDetail(f"{leak.feature} alone ranks {leak.ranking_quality}"),
        }
        emit(LogLevel.WARNING, LogEvent.GATE_FAILED, fields)
    return report


def bound_gates(reports: tuple[GateReport, ...]) -> GateReports:
    inputs = GateInputs(
        code=sources_fingerprint(experiment_source_files()),
        manifests={
            report.dataset: file_digest(prepared_manifest_path(report.dataset))
            for report in reports
        },
    )
    return GateReports(reports=reports, study_config=experiment_fingerprint(), inputs=inputs)


def current_gates() -> tuple[GateReport, ...]:
    path = gate_report_path()
    if not path.is_file():
        return ()
    try:
        saved = read_record(path, GateReports)
    except DataIntegrityError:
        _ = read_record(path, GateSummary)
        emit(
            LogLevel.WARNING,
            LogEvent.RESULT_UNREADABLE,
            {LogField.DETAIL: FailureDetail("Omitting gates without source and manifest hashes")},
        )
        return ()
    inputs = saved.inputs
    if saved.study_config != experiment_fingerprint() or inputs.code != sources_fingerprint(
        experiment_source_files()
    ):
        emit(
            LogLevel.WARNING,
            LogEvent.RESULT_UNREADABLE,
            {LogField.DETAIL: FailureDetail("Omitting gates with outdated or missing provenance")},
        )
        return ()
    return tuple(
        report
        for report in saved.reports
        if (manifest := prepared_manifest_path(report.dataset)).is_file()
        and inputs.manifests.get(report.dataset) == file_digest(manifest)
    )


@stage
def check_gates(chosen: Sequence[Dataset]) -> None:
    label = OperationName(inspect_dataset.__qualname__)
    reports = run_in_processes(inspect_dataset, chosen, label)
    retained = {report.dataset: report for report in current_gates()}
    retained.update((report.dataset, report) for report in reports)
    ordered = tuple(retained[dataset] for dataset in Dataset if dataset in retained)
    write_record(gate_report_path(), bound_gates(ordered))
