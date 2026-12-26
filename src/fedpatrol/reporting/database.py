from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from io import StringIO
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from fedpatrol.config import StudyConfig, study_config, study_config_path
from fedpatrol.datasets.prepare import PreparedManifest
from fedpatrol.evaluation import (
    Contrast,
    Interval,
    MeasureSummary,
    PairedComparison,
    RunCondition,
    RunOutcome,
    Scenario,
    StudyPlan,
    Treatment,
    compare_treatments,
    measured,
    runs_by_scenario,
    summarize,
)
from fedpatrol.experiment.gates import GateReport, current_gates
from fedpatrol.experiment.studies import StudyRecord, study_manifests
from fedpatrol.paths import (
    every_source_file,
    gate_report_path,
    prepared_manifest_path,
    publication_file,
    study_report_path,
)
from fedpatrol.runtime.execution import file_digest, read_record
from fedpatrol.runtime.logs import emit, step
from fedpatrol.types import (
    ArtifactName,
    Coordinate,
    DataIntegrityError,
    Dataset,
    DisplayText,
    FamilySplit,
    FileDigest,
    FileName,
    FrozenRecord,
    ItemCount,
    LogEvent,
    LogField,
    LogLevel,
    Measure,
    Measurement,
    NumericValue,
    PaperFile,
    PaperLabel,
    PaperRow,
    PointRow,
    PublicationArea,
    RangeCenter,
    RelationName,
    Seed,
    Study,
    TableEntry,
    TableFormat,
    TableText,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


class MissingRuns(FrozenRecord):
    scenario: Scenario
    treatment: Treatment
    seeds: tuple[Seed, ...]


class StudyBundle(FrozenRecord):
    study: Study
    record: StudyRecord
    summaries: tuple[MeasureSummary, ...]
    comparisons: tuple[PairedComparison, ...]
    missing: tuple[MissingRuns, ...]
    withheld: tuple[Contrast, ...]


@dataclass(frozen=True, slots=True)
class TableData:
    columns: PaperRow
    rows: tuple[PaperRow, ...]


@cache
def _points_adapter() -> TypeAdapter[list[PointRow]]:
    return TypeAdapter(list[PointRow])


@cache
def _labels_adapter() -> TypeAdapter[list[tuple[PaperLabel]]]:
    return TypeAdapter(list[tuple[PaperLabel]])


@dataclass(frozen=True, slots=True)
class PublicationStore:
    db: DuckDBPyConnection
    tables: dict[RelationName, TableData]

    def write_table(self, name: RelationName, columns: PaperRow, rows: Sequence[PaperRow]) -> None:
        self.tables[name] = TableData(columns=columns, rows=tuple(rows))

    def write_points(self, name: RelationName, rows: Sequence[PointRow]) -> None:
        if rows:
            self.db.execute(
                "INSERT INTO points SELECT ?, unnest(?), unnest(?), unnest(?), unnest(?)",
                [
                    name,
                    [x for x, _, _, _ in rows],
                    [y for _, y, _, _ in rows],
                    [series for _, _, series, _ in rows],
                    [tag for _, _, _, tag in rows],
                ],
            )

    def write_labels(self, name: RelationName, labels: Sequence[PaperLabel]) -> None:
        if labels:
            self.db.execute(
                "INSERT INTO labels SELECT ?, unnest(?), unnest(?)",
                [name, list(range(len(labels))), list(labels)],
            )

    def points(self, name: RelationName) -> list[PointRow]:
        rows = self.db.execute(
            "SELECT x, y, series, tag FROM points WHERE relation = ? ORDER BY rowid",
            [name],
        ).fetchall()
        return _points_adapter().validate_python(rows)

    def labels(self, name: RelationName) -> list[PaperLabel]:
        rows = self.db.execute(
            "SELECT label FROM labels WHERE relation = ? ORDER BY pos",
            [name],
        ).fetchall()
        validated = _labels_adapter().validate_python(rows)
        return [label for (label,) in validated]


@dataclass(frozen=True, slots=True)
class PreparedPublication:
    store: PublicationStore
    sources: dict[FileName, FileDigest]
    areas: frozenset[PublicationArea]


def init_store(db: DuckDBPyConnection) -> PublicationStore:
    db.execute(
        "CREATE TABLE points (relation VARCHAR, x DOUBLE, y DOUBLE, series VARCHAR, tag VARCHAR)"
    )
    db.execute("CREATE TABLE labels (relation VARCHAR, pos INTEGER, label VARCHAR)")
    return PublicationStore(db=db, tables={})


def run_purpose(families: FamilySplit) -> DisplayText:
    match families:
        case FamilySplit.VALIDATION:
            return DisplayText("development")
        case FamilySplit.CONFIRMATION:
            return DisplayText("confirmation")


def seed_ranges(seeds: Sequence[Seed]) -> DisplayText:
    ordered = sorted(seeds)
    parts: list[DisplayText] = []
    for _, group in groupby(enumerate(ordered), key=lambda item: item[1] - item[0]):
        members = [seed for _, seed in group]
        first, last = members[0], members[-1]
        parts.append(DisplayText(f"{first}" if first == last else f"{first}-{last}"))
    separator = ", "
    return DisplayText(separator.join(parts) or TableEntry.MISSING)


def scenario_label(scenario: Scenario) -> DisplayText:
    labels = study_config().reporting
    dataset = labels.dataset_labels[scenario.dataset]
    return DisplayText(f"{dataset}, {labels.attack_labels[scenario.attack].lower()} attack")


def condition_label(condition: RunCondition) -> DisplayText:
    label = study_config().reporting.condition_labels[condition.setting]
    return label if condition.level is None else DisplayText(f"{label} {condition.level:g}")


def treatment_label(plan: StudyPlan, treatment: Treatment) -> DisplayText:
    method = study_config().reporting.method_labels[treatment.method]
    if len(plan.conditions) == 1:
        return method
    condition = condition_label(treatment.condition)
    return condition if len(plan.methods) == 1 else DisplayText(f"{condition}: {method}")


def dataset_label(dataset: Dataset) -> PaperLabel:
    return PaperLabel(study_config().reporting.dataset_labels[dataset])


def _fmt3(value: NumericValue | None) -> PaperLabel:
    return PaperLabel(TableEntry.NOT_MEASURED if value is None else f"{value:.3f}")


def _fmt4(value: NumericValue | None) -> PaperLabel:
    return PaperLabel(TableEntry.NOT_MEASURED if value is None else f"{value:.4g}")


def _numeric_text(value: NumericValue | None) -> PaperLabel:
    return PaperLabel(TableEntry.NOT_MEASURED if value is None else f"{value:.17g}")


def range_tag(low: RangeCenter | None, high: RangeCenter | None, center: RangeCenter) -> PaperLabel:
    lower = center if low is None else low
    upper = center if high is None else high
    return PaperLabel(f"{lower:.10g}|{upper:.10g}")


def _interval_text(mean: Measurement, interval: Interval | None) -> PaperLabel:
    if interval is None:
        return _fmt3(mean)
    return PaperLabel(f"{mean:.3f} [{interval.lower:.3f}, {interval.upper:.3f}]")


def level_text(condition: RunCondition) -> PaperLabel:
    if condition.level is None:
        return PaperLabel(TableEntry.NO_LEVEL)
    return PaperLabel(f"{condition.level:g}")


def _measure_label(measure: Measure) -> PaperLabel:
    text = study_config().reporting.paper_measures.get(measure, DisplayText(measure))
    return PaperLabel(text)


def missing_runs(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> tuple[MissingRuns, ...]:
    runs = runs_by_scenario(outcomes)
    gaps: list[MissingRuns] = []
    for scenario in plan.scenarios:
        for treatment in plan.treatments:
            completed = runs.get(scenario, {}).get(treatment, {})
            seeds = tuple(seed for seed in plan.seeds if seed not in completed)
            if seeds:
                gaps.append(MissingRuns(scenario=scenario, treatment=treatment, seeds=seeds))
    return tuple(gaps)


def _incomplete(plan: StudyPlan, missing: Sequence[MissingRuns]) -> tuple[Contrast, ...]:
    gaps = {(gap.scenario, gap.treatment) for gap in missing}
    return tuple(
        contrast
        for contrast in plan.contrasts
        if gaps
        & {(contrast.scenario, contrast.reference), (contrast.scenario, contrast.comparator)}
    )


def _ordered_outcomes(plan: StudyPlan, outcomes: Sequence[RunOutcome]) -> tuple[RunOutcome, ...]:
    runs = runs_by_scenario(outcomes)
    ordered = tuple(
        runs[scenario][treatment][seed]
        for scenario in plan.scenarios
        for treatment in plan.treatments
        for seed in plan.seeds
        if seed in runs.get(scenario, {}).get(treatment, {})
    )
    if len(ordered) != len(outcomes):
        raise DataIntegrityError(f"Saved outcomes do not match the {plan.name} study plan")
    return ordered


def study_bundle(study: Study, record: StudyRecord) -> StudyBundle:
    plan = record.plan
    ordered = _ordered_outcomes(plan, record.outcomes)
    missing = missing_runs(plan, ordered)
    if missing:
        absent = ItemCount(sum(len(item.seeds) for item in missing))
        fields = {LogField.STUDY: plan.name, LogField.MISSING: absent}
        emit(LogLevel.WARNING, LogEvent.RUNS_MISSING, fields)
    withheld = _incomplete(plan, missing)
    compared_measures = study_config().statistics.compared_measures if plan.compared_pairs else ()
    summaries = summarize(plan, ordered)
    comparisons = tuple(
        item
        for measure in compared_measures
        for item in compare_treatments(plan, ordered, measure, withheld)
    )
    return StudyBundle(
        study=study,
        record=record,
        summaries=summaries,
        comparisons=comparisons,
        missing=missing,
        withheld=withheld,
    )


def validation_snapshot() -> Path:
    base = study_report_path(FamilySplit.VALIDATION, Study.DETECTION)
    return base.with_name(ArtifactName.STUDY_CONFIG).with_suffix(ArtifactName.RECORD_SUFFIX)


def _is_validation_snapshot(digest: FileDigest) -> bool:
    path = validation_snapshot()
    if not path.is_file():
        return False
    snapshot = read_record(path, StudyConfig)
    encoded = snapshot.model_dump_json(exclude={"reporting"}).encode()
    if hashlib.sha256(encoded).hexdigest() != digest:
        return False
    active = study_config()
    first, second = snapshot.experiments, active.experiments
    return (
        snapshot.model_dump(exclude={"reporting", "experiments"})
        == active.model_dump(exclude={"reporting", "experiments"})
        and first.model_dump(exclude={"matrices"}) == second.model_dump(exclude={"matrices"})
        and all(
            first.matrices[study].model_dump(exclude={"confirmation_seeds"})
            == second.matrices[study].model_dump(exclude={"confirmation_seeds"})
            for study in Study
        )
    )


def _has_complete_manifests(record: StudyRecord) -> bool:
    datasets = {run.dataset for run in record.outcomes}
    return len(record.manifests) == len(datasets) and record.manifests == study_manifests(
        record.outcomes
    )


def is_publishable_record(
    record: StudyRecord, study: Study, plan: StudyPlan, code: FileDigest
) -> bool:
    if record.is_current(study, plan, code):
        return True
    return (
        plan.families is FamilySplit.VALIDATION
        and record.study is study
        and record.plan == plan
        and record.code == code
        and all(run.families is plan.families for run in record.outcomes)
        and _has_complete_manifests(record)
        and _is_validation_snapshot(record.study_config)
    )


def publication_inputs(families: FamilySplit) -> dict[FileName, FileDigest]:
    paths = [
        *(publication_file(item) for item in PaperFile),
        study_config_path(),
        *(study_report_path(families, study) for study in Study),
        gate_report_path(),
        *(prepared_manifest_path(dataset) for dataset in Dataset),
    ]
    if families is FamilySplit.VALIDATION:
        paths.append(validation_snapshot())
    digests = {FileName(path.as_posix()): file_digest(path) for path in paths if path.is_file()}
    digests.update({name: file_digest(path) for name, path in every_source_file().items()})
    return digests


def _write_pair(
    store: PublicationStore, stem: RelationName, columns: PaperRow, rows: Sequence[PaperRow]
) -> None:
    store.write_table(RelationName(f"table_{stem}"), columns, rows)
    store.write_table(RelationName(f"summary_{stem}"), columns, rows)


def _dataset_row(dataset: Dataset, manifest: PreparedManifest) -> PaperRow:
    return (
        dataset_label(dataset),
        PaperLabel(f"{len(manifest.sites)}"),
        PaperLabel(f"{len(manifest.features)}"),
        PaperLabel(f"{len(manifest.known_families)}"),
        PaperLabel(f"{len(manifest.validation_families)}"),
        PaperLabel(f"{len(manifest.test_families)}"),
        PaperLabel(f"{manifest.duplicate_share:.1%}"),
    )


def _dataset_points(
    index: ItemCount, manifest: PreparedManifest
) -> tuple[list[PointRow], list[PointRow]]:
    y = Coordinate(index)
    blank = PaperLabel("")
    dims: list[PointRow] = [
        (Coordinate(len(manifest.sites)), y, PaperLabel("Sites"), blank),
        (Coordinate(len(manifest.features)), y, PaperLabel("Features"), blank),
    ]
    families: list[PointRow] = [
        (Coordinate(len(manifest.known_families)), y, PaperLabel("Known"), blank),
        (Coordinate(len(manifest.validation_families)), y, PaperLabel("Validation"), blank),
        (Coordinate(len(manifest.test_families)), y, PaperLabel("Test"), blank),
    ]
    return dims, families


def dataset_tables(store: PublicationStore) -> frozenset[PublicationArea]:
    rows: list[PaperRow] = []
    dim_points: list[PointRow] = []
    fam_points: list[PointRow] = []
    labels: list[PaperLabel] = []
    for dataset in Dataset:
        path = prepared_manifest_path(dataset)
        if not path.is_file():
            continue
        manifest = read_record(path, PreparedManifest)
        dims, fams = _dataset_points(ItemCount(len(labels)), manifest)
        labels.append(dataset_label(dataset))
        rows.append(_dataset_row(dataset, manifest))
        dim_points.extend(dims)
        fam_points.extend(fams)
    if not rows:
        return frozenset()
    cols = tuple(
        PaperLabel(name)
        for name in ("dataset", "sites", "features", "known", "validation", "test", "duplicates")
    )
    _write_pair(store, RelationName("datasets"), cols, rows)
    store.write_points(RelationName("plot_dataset_dims"), dim_points)
    store.write_points(RelationName("plot_dataset_families"), fam_points)
    store.write_labels(RelationName("labels_datasets"), labels)
    return _gate_tables(store) | {PublicationArea.DATASETS}


def _gate_details(store: PublicationStore, reports: tuple[GateReport, ...]) -> None:
    store.write_table(
        RelationName("gate_features"),
        tuple(map(PaperLabel, ("dataset", "feature", "ranking_quality"))),
        [
            (
                PaperLabel(report.dataset),
                PaperLabel(leak.feature),
                _numeric_text(leak.ranking_quality),
            )
            for report in reports
            for leak in report.leaks
        ],
    )
    store.write_table(
        RelationName("gate_families"),
        tuple(
            map(
                PaperLabel,
                ("dataset", "family", "sites_compared", "core_share", "likeness_across_sites"),
            )
        ),
        [
            (
                PaperLabel(report.dataset),
                PaperLabel(item.family),
                PaperLabel(f"{item.sites_compared}"),
                _numeric_text(item.core_share),
                _numeric_text(item.likeness_across_sites),
            )
            for report in reports
            for item in report.coherence
        ],
    )


def _gate_tables(store: PublicationStore) -> frozenset[PublicationArea]:
    reports = current_gates()
    if not reports:
        return frozenset()
    _gate_details(store, reports)
    rows: list[PaperRow] = []
    div_points: list[PointRow] = []
    coh_points: list[PointRow] = []
    labels: list[PaperLabel] = []
    for index, report in enumerate(reports):
        labels.append(dataset_label(report.dataset))
        diff = report.differences
        likeness = [
            item.likeness_across_sites
            for item in report.coherence
            if item.likeness_across_sites is not None
        ]
        mean_coh = Measurement(sum(likeness) / len(likeness)) if likeness else None
        ci_text = PaperLabel(f"[{diff.resampled_lower:.3f}, {diff.resampled_upper:.3f}]")
        rows.append(
            (
                labels[-1],
                PaperLabel(f"{len(report.leaks)}"),
                _fmt3(diff.mean_profile_distance),
                _fmt3(diff.dividend),
                ci_text,
                _fmt3(mean_coh),
            )
        )
        tag = range_tag(diff.resampled_lower, diff.resampled_upper, diff.dividend)
        div_points.append((Coordinate(diff.dividend), Coordinate(index), PaperLabel("G1"), tag))
        if mean_coh is not None:
            coh_points.append(
                (Coordinate(mean_coh), Coordinate(index), PaperLabel("G2"), PaperLabel(""))
            )
    cols = tuple(
        PaperLabel(name)
        for name in ("dataset", "leaks", "distance", "dividend", "interval", "coherence")
    )
    _write_pair(store, RelationName("gates"), cols, rows)
    store.write_points(RelationName("plot_gate_dividend"), div_points)
    store.write_points(RelationName("plot_gate_coherence"), coh_points)
    store.write_labels(RelationName("labels_gates"), labels)
    return frozenset()


def settings_table(store: PublicationStore) -> None:
    cfg = study_config()
    rows: list[PaperRow] = [
        (PaperLabel("rounds"), PaperLabel(f"{cfg.federation.rounds}")),
        (PaperLabel("anchor_share"), PaperLabel(f"{cfg.detection.anchor_share}")),
        (PaperLabel("anchor_limit"), PaperLabel(f"{cfg.detection.anchor_limit}")),
        (PaperLabel("distance_share"), PaperLabel(f"{cfg.detection.distance_share}")),
        (PaperLabel("distance_neighbors"), PaperLabel(f"{cfg.detection.distance_neighbors}")),
        (PaperLabel("novelty_tail"), PaperLabel(f"{cfg.detection.novelty_tail}")),
        (PaperLabel("novelty_bonus"), PaperLabel(f"{cfg.detection.novelty_bonus}")),
        (PaperLabel("distance_limit"), PaperLabel(f"{cfg.detection.distance_limit}")),
        (PaperLabel("curvature"), PaperLabel(f"{cfg.detection.curvature}")),
        (PaperLabel("audit_margin"), PaperLabel(f"{cfg.detection.audit_margin}")),
        (PaperLabel("budget"), PaperLabel(f"{cfg.federation.budget}")),
        (PaperLabel("patrol_share"), PaperLabel(f"{cfg.patrol.patrol_share}")),
        (PaperLabel("floor_share"), PaperLabel(f"{cfg.patrol.floor_share}")),
        (PaperLabel("centroids"), PaperLabel(f"{cfg.cells.centroids}")),
        (PaperLabel("false_positive_rate"), PaperLabel(f"{cfg.detection.false_positive_rate}")),
        (
            PaperLabel(Measure.STRICT_FALSE_POSITIVE_RATE),
            PaperLabel(f"{cfg.detection.strict_false_positive_rate}"),
        ),
        (PaperLabel("smallest_target_rate"), PaperLabel(f"{cfg.detection.smallest_target_rate}")),
        (PaperLabel("largest_target_rate"), PaperLabel(f"{cfg.detection.largest_target_rate}")),
        (PaperLabel("calibration_step"), PaperLabel(f"{cfg.detection.calibration_step}")),
        (PaperLabel("denominator_floor"), PaperLabel(f"{cfg.detection.denominator_floor}")),
        (PaperLabel("propensity_floor"), PaperLabel(f"{cfg.detection.propensity_floor}")),
        (PaperLabel("resampling_seed"), PaperLabel(f"{cfg.statistics.resampling_seed}")),
        (PaperLabel("tie_decimals"), PaperLabel(f"{cfg.statistics.tie_decimals}")),
        (PaperLabel("bootstrap_resamples"), PaperLabel(f"{cfg.statistics.resamples}")),
        (PaperLabel("confidence"), PaperLabel(f"{cfg.statistics.confidence}")),
    ]
    _write_pair(
        store,
        RelationName("settings"),
        (PaperLabel("parameter"), PaperLabel("value")),
        rows,
    )


def _run_rows(bundle: StudyBundle) -> tuple[PaperRow, list[PaperRow]]:
    purpose = run_purpose(bundle.record.plan.families)
    cols = (
        PaperLabel("dataset"),
        PaperLabel("attack"),
        PaperLabel("runs"),
        PaperLabel("setting"),
        PaperLabel("level"),
        PaperLabel("method"),
        PaperLabel("seed"),
        *(PaperLabel(measure) for measure in Measure),
    )
    rows = [
        (
            PaperLabel(outcome.dataset),
            PaperLabel(outcome.attack),
            PaperLabel(purpose),
            PaperLabel(outcome.condition.setting),
            level_text(outcome.condition),
            PaperLabel(outcome.method),
            PaperLabel(f"{outcome.seed}"),
            *map(_numeric_text, measured(outcome).values()),
        )
        for outcome in bundle.record.outcomes
    ]
    return cols, rows


def _comparison_rows(bundle: StudyBundle) -> list[PaperRow]:
    plan = bundle.record.plan
    return [
        (
            PaperLabel(scenario_label(item.contrast.scenario)),
            PaperLabel(treatment_label(plan, item.contrast.comparator)),
            _measure_label(item.measure),
            PaperLabel(f"{item.difference:+.4g}"),
            _fmt4(item.adjusted_p_value),
            PaperLabel(f"[{item.interval.lower:.3g}, {item.interval.upper:.3g}]"),
        )
        for item in bundle.comparisons
    ]


@step
def study_tables(store: PublicationStore, bundle: StudyBundle) -> None:
    name = bundle.study
    plan = bundle.record.plan
    run_cols, run_rows = _run_rows(bundle)
    store.write_table(RelationName(f"table_{name}_runs"), run_cols, run_rows)
    miss_cols = tuple(
        PaperLabel(col) for col in ("dataset", "attack", "setting", "level", "method", "missing")
    )
    miss_rows = [
        (
            PaperLabel(item.scenario.dataset),
            PaperLabel(item.scenario.attack),
            PaperLabel(item.treatment.condition.setting),
            level_text(item.treatment.condition),
            PaperLabel(item.treatment.method),
            PaperLabel(seed_ranges(item.seeds)),
        )
        for item in bundle.missing
    ]
    store.write_table(RelationName(f"table_{name}_missing"), miss_cols, miss_rows)
    sum_cols = tuple(
        PaperLabel(col) for col in ("scenario", "treatment", "measure", "seeds", "mean_interval")
    )
    paper_measures = study_config().reporting.paper_measures
    sum_rows = [
        (
            PaperLabel(scenario_label(item.scenario)),
            PaperLabel(treatment_label(plan, item.treatment)),
            _measure_label(item.measure),
            PaperLabel(f"{len(item.seeds)}"),
            _interval_text(item.mean, item.interval),
        )
        for item in bundle.summaries
        if item.measure in paper_measures and item.mean is not None
    ]
    store.write_table(RelationName(f"summary_{name}_summary"), sum_cols, sum_rows)
    _summary_data(store, bundle)
    cmp_cols = tuple(
        PaperLabel(col)
        for col in (
            "scenario",
            "comparator",
            "measure",
            "difference",
            "adjusted_p",
            "paired_interval",
        )
    )
    store.write_table(
        RelationName(f"summary_{name}_comparisons"), cmp_cols, _comparison_rows(bundle)
    )
    _comparison_data(store, bundle)


def _summary_data(store: PublicationStore, bundle: StudyBundle) -> None:
    columns = tuple(
        map(
            PaperLabel,
            (
                "dataset",
                "attack",
                "setting",
                "level",
                "method",
                "measure",
                "planned_seeds",
                "completed_seeds",
                "measured_seeds",
                "seeds",
                "mean",
                "standard_deviation",
                "interval_lower",
                "interval_upper",
            ),
        )
    )
    rows: list[PaperRow] = []
    for item in bundle.summaries:
        interval = item.interval
        rows.append(
            (
                PaperLabel(item.scenario.dataset),
                PaperLabel(item.scenario.attack),
                PaperLabel(item.treatment.condition.setting),
                level_text(item.treatment.condition),
                PaperLabel(item.treatment.method),
                PaperLabel(item.measure),
                PaperLabel(f"{len(bundle.record.plan.seeds)}"),
                PaperLabel(f"{len(item.seeds)}"),
                PaperLabel(f"{len(item.seeds) if item.mean is not None else 0}"),
                PaperLabel(seed_ranges(item.seeds)),
                _numeric_text(item.mean),
                _numeric_text(item.deviation),
                _numeric_text(interval.lower if interval else None),
                _numeric_text(interval.upper if interval else None),
            )
        )
    store.write_table(RelationName(f"table_{bundle.study}_summary"), columns, rows)


def _comparison_data(store: PublicationStore, bundle: StudyBundle) -> None:
    columns = tuple(
        PaperLabel(label)
        for label in (
            "dataset",
            "attack",
            "runs",
            "reference",
            "reference_setting",
            "reference_level",
            "comparator",
            "comparator_setting",
            "comparator_level",
            "measure",
            "seeds",
            "family_size",
            "nonzero_pairs",
            "reference_mean",
            "comparator_mean",
            "difference",
            "interval_lower",
            "interval_upper",
            "p_value",
            "adjusted_p_value",
            "cliffs_delta",
            "direction",
            "minimum_raw_p_given_nonzero",
            "minimum_first_holm_p_all_seeds",
        )
    )
    rows: list[PaperRow] = []
    for item in bundle.comparisons:
        contrast = item.contrast
        first, second = contrast.reference, contrast.comparator
        rows.append(
            (
                PaperLabel(contrast.scenario.dataset),
                PaperLabel(contrast.scenario.attack),
                PaperLabel(run_purpose(bundle.record.plan.families)),
                PaperLabel(first.method),
                PaperLabel(first.condition.setting),
                level_text(first.condition),
                PaperLabel(second.method),
                PaperLabel(second.condition.setting),
                level_text(second.condition),
                PaperLabel(item.measure),
                PaperLabel(seed_ranges(item.seeds)),
                PaperLabel(f"{item.family_size}"),
                PaperLabel(f"{item.nonzero_pairs}"),
                _numeric_text(item.reference_mean),
                _numeric_text(item.comparator_mean),
                _numeric_text(item.difference),
                _numeric_text(item.interval.lower),
                _numeric_text(item.interval.upper),
                _numeric_text(item.p_value),
                _numeric_text(item.adjusted_p_value),
                _numeric_text(item.cliffs_delta),
                PaperLabel(item.direction),
                PaperLabel(f"{min(1, math.ldexp(1.0, 1 - item.nonzero_pairs)):.17g}"),
                PaperLabel(f"{min(1, math.ldexp(item.family_size, 1 - len(item.seeds))):.17g}"),
            )
        )
    store.write_table(RelationName(f"table_{bundle.study}_comparisons"), columns, rows)


def csv_text(data: TableData) -> TableText:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator=TableFormat.NEW_LINE)
    writer.writerow(data.columns)
    writer.writerows(data.rows)
    return TableText(buffer.getvalue())
