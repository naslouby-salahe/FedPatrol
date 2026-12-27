from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING

from fedpatrol.config import study_config
from fedpatrol.evaluation import (
    MeasureSummary,
    RunCondition,
    Scenario,
    measured,
)
from fedpatrol.experiment.studies import StudyChoice, StudyRecord, plan_study
from fedpatrol.paths import experiment_source_files, study_report_path
from fedpatrol.reporting.database import (
    PreparedPublication,
    PublicationStore,
    StudyBundle,
    condition_label,
    dataset_label,
    dataset_tables,
    init_store,
    publication_inputs,
    range_tag,
    scenario_label,
    settings_table,
    study_bundle,
    study_tables,
)
from fedpatrol.reporting.evidence import (
    coverage_row,
    diagnostic_tables,
    publication_tables,
    workload_table,
)
from fedpatrol.runtime.execution import read_record, sources_fingerprint
from fedpatrol.runtime.logs import stage, step
from fedpatrol.types import (
    Attack,
    Coordinate,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    ItemCount,
    Measure,
    Method,
    PaperLabel,
    PaperRow,
    PointRow,
    PublicationArea,
    RelationName,
    RoundIndex,
    Setting,
    Study,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


@dataclass(frozen=True, slots=True)
class SummaryKey:
    dataset: Dataset
    attack: Attack
    method: Method
    setting: Setting
    measure: Measure


@dataclass(frozen=True, slots=True)
class TradeoffScope:
    methods: list[Method]
    datasets: list[Dataset]
    attack: Attack


def _method_label(method: Method) -> PaperLabel:
    return PaperLabel(study_config().reporting.method_labels[method])


def _attack_label(attack: Attack) -> PaperLabel:
    return PaperLabel(study_config().reporting.attack_labels[attack])


def _summary_index(bundle: StudyBundle) -> Mapping[SummaryKey, MeasureSummary]:
    return {
        SummaryKey(
            dataset=item.scenario.dataset,
            attack=item.scenario.attack,
            method=item.treatment.method,
            setting=item.treatment.condition.setting,
            measure=item.measure,
        ): item
        for item in bundle.summaries
    }


def _summary_point(summary: MeasureSummary, row: Coordinate, series: PaperLabel) -> PointRow | None:
    if summary.mean is None or summary.interval is None:
        return None
    tag = range_tag(summary.interval.lower, summary.interval.upper, summary.mean)
    return (Coordinate(summary.mean), row, series, tag)


def _sweep_points(
    bundle: StudyBundle, dataset: Dataset, setting: Setting, measure: Measure
) -> list[PointRow]:
    points = [
        (
            Coordinate(item.treatment.condition.level),
            Coordinate(item.mean),
            _method_label(item.treatment.method),
            PaperLabel(""),
        )
        for item in bundle.summaries
        if item.scenario.dataset is dataset
        and item.treatment.condition.setting is setting
        and item.treatment.condition.level is not None
        and item.measure is measure
        and item.mean is not None
    ]
    points.sort(key=lambda row: row[0])
    return points


def _detection_range_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    index = _summary_index(bundle)
    plan = bundle.record.plan
    primary = [dataset for dataset in plan.datasets if dataset is not Dataset.EDGE_IIOT]
    measure_prefixes = (
        (Measure.MISSED_MALWARE, "plot_det_missed"),
        (Measure.NOVEL_DETECTION, "plot_det_novel"),
        (Measure.FIXED_NOVEL_DETECTION, "plot_det_fixed_recall"),
        (Measure.FIXED_FALSE_POSITIVE_RATE, "plot_det_fixed_fpr"),
        (Measure.STREAM_FALSE_POSITIVE_RATE, "plot_det_stream_fpr"),
        (Measure.MATCHED_DETECTION, "plot_det_matched"),
        (Measure.FALSE_POSITIVE_RATE, "plot_det_fpr"),
        (Measure.STRICT_MATCHED_DETECTION, "plot_det_strict"),
        (Measure.WEAKEST_FAMILY_DETECTION, "plot_det_weak"),
        (Measure.PRECISION_QUALITY, "plot_det_precision"),
        (Measure.KNOWN_DETECTION, "plot_det_known"),
        (Measure.UNDISCOVERED_FAMILIES, "plot_det_undiscovered"),
    )
    for attack in Attack:
        methods = [
            method
            for method in plan.methods
            if any(
                SummaryKey(ds, attack, method, Setting.UNCHANGED, Measure.MISSED_MALWARE) in index
                for ds in primary
            )
        ]
        store.write_labels(
            RelationName(f"labels_det_{attack}"), [_method_label(m) for m in methods]
        )
        for measure, prefix in measure_prefixes:
            pts = [
                point
                for row, method in enumerate(methods)
                for dataset in primary
                if (
                    found := index.get(
                        SummaryKey(dataset, attack, method, Setting.UNCHANGED, measure)
                    )
                )
                is not None
                and (point := _summary_point(found, Coordinate(row), dataset_label(dataset)))
                is not None
            ]
            store.write_points(RelationName(f"{prefix}_{attack}"), pts)
        _detection_tradeoff(store, index, TradeoffScope(methods, primary, attack))


def _detection_tradeoff(
    store: PublicationStore,
    index: Mapping[SummaryKey, MeasureSummary],
    scope: TradeoffScope,
) -> None:
    pts: list[PointRow] = []
    for method in scope.methods:
        for dataset in scope.datasets:
            miss = index.get(
                SummaryKey(dataset, scope.attack, method, Setting.UNCHANGED, Measure.MISSED_MALWARE)
            )
            fpr = index.get(
                SummaryKey(
                    dataset, scope.attack, method, Setting.UNCHANGED, Measure.FALSE_POSITIVE_RATE
                )
            )
            if (
                miss is not None
                and miss.mean is not None
                and fpr is not None
                and fpr.mean is not None
            ):
                pts.append(
                    (
                        Coordinate(fpr.mean),
                        Coordinate(miss.mean),
                        dataset_label(dataset),
                        _method_label(method),
                    )
                )
    store.write_points(RelationName(f"plot_det_tradeoff_{scope.attack}"), pts)


def _detection_paired_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    plan = bundle.record.plan
    primary = [dataset for dataset in plan.datasets if dataset is not Dataset.EDGE_IIOT]
    for attack in Attack:
        ordered = list(
            dict.fromkeys(
                contrast.comparator.method
                for contrast in plan.contrasts
                if contrast.scenario.attack is attack and contrast.scenario.dataset in primary
            )
        )
        store.write_labels(
            RelationName(f"labels_pair_{attack}"), [_method_label(m) for m in ordered]
        )
        for measure, prefix in (
            (Measure.MISSED_MALWARE, "plot_pair_missed"),
            (Measure.NOVEL_DETECTION, "plot_pair_novel"),
            (Measure.MATCHED_DETECTION, "plot_pair_matched"),
        ):
            pts = [
                (
                    Coordinate(item.difference),
                    Coordinate(ordered.index(item.contrast.comparator.method)),
                    dataset_label(item.contrast.scenario.dataset),
                    range_tag(item.interval.lower, item.interval.upper, item.difference),
                )
                for item in bundle.comparisons
                if item.measure is measure
                and item.contrast.scenario.attack is attack
                and item.contrast.scenario.dataset in primary
            ]
            store.write_points(RelationName(f"{prefix}_{attack}"), pts)
    _win_loss_matrix(store, bundle)


def _win_loss_matrix(store: PublicationStore, bundle: StudyBundle) -> None:
    ds_order = list(Dataset)
    atk_order = list(Attack)
    rows = [
        (
            Coordinate(atk_order.index(item.contrast.scenario.attack)),
            Coordinate(ds_order.index(item.contrast.scenario.dataset)),
            PaperLabel(f"{item.difference:.17g}"),
            PaperLabel(f"{item.difference:+.2%}".removesuffix("%")),
        )
        for item in bundle.comparisons
        if item.measure is Measure.MISSED_MALWARE
        and item.contrast.comparator.method is Method.LOCAL_PATROL
    ]
    store.write_points(RelationName("plot_win_loss_matrix"), rows)


def _key_methods(bundle: StudyBundle) -> list[Method]:
    wanted = (
        Method.FEDPATROL,
        Method.LOCAL_PATROL,
        Method.RANDOM_PATROL,
        Method.LOCAL_ONLY,
        Method.LOGO,
        Method.KAFAL,
    )
    return [method for method in wanted if method in bundle.record.plan.methods]


def _seed_and_exposure(store: PublicationStore, bundle: StudyBundle, present: list[Method]) -> None:
    index = _summary_index(bundle)
    for dataset in (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.GOTHAM):
        strips: list[PointRow] = []
        ecdfs: list[PointRow] = []
        links: list[PointRow] = []
        for row, method in enumerate(present):
            numeric = sorted(
                value
                for outcome in bundle.record.outcomes
                if outcome.dataset is dataset
                and outcome.attack is Attack.CAMOUFLAGE
                and outcome.method is method
                and (value := measured(outcome)[Measure.MISSED_MALWARE]) is not None
            )
            label = _method_label(method)
            for pos, value in enumerate(numeric):
                strips.append((Coordinate(value), Coordinate(row), label, PaperLabel("")))
                share = Coordinate((pos + 1) / len(numeric))
                ecdfs.append((Coordinate(value), share, label, PaperLabel("")))
            links.extend(_exposure_pair(index, dataset, method, Coordinate(row)))
        store.write_points(RelationName(f"plot_seed_strip_{dataset}"), strips)
        store.write_points(RelationName(f"plot_seed_ecdf_{dataset}"), ecdfs)
        store.write_points(RelationName(f"plot_exposure_{dataset}"), links)


def _exposure_pair(
    index: Mapping[SummaryKey, MeasureSummary], dataset: Dataset, method: Method, row: Coordinate
) -> list[PointRow]:
    atk = index.get(
        SummaryKey(
            dataset, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, Measure.ATTACKED_SITE_DETECTION
        )
    )
    peer = index.get(
        SummaryKey(
            dataset, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, Measure.UNEXPOSED_PEER_DETECTION
        )
    )
    if atk is None or atk.mean is None or peer is None or peer.mean is None:
        return []
    return [
        (Coordinate(atk.mean), row, PaperLabel("Attacked site"), PaperLabel(f"{peer.mean:.10g}")),
        (Coordinate(peer.mean), row, PaperLabel("Unexposed peer"), PaperLabel(f"{atk.mean:.10g}")),
    ]


def _audit_plots(store: PublicationStore, bundle: StudyBundle, present: list[Method]) -> None:
    index = _summary_index(bundle)
    for measure, name in (
        (Measure.FPR_AUDIT_ERROR, "plot_audit_fpr"),
        (Measure.PROJECTED_FPR_AUDIT_ERROR, "plot_projected_audit_fpr"),
        (Measure.ASSISTED_FPR_AUDIT_ERROR, "plot_assisted_audit_fpr"),
        (Measure.QUIET_AUDIT_ERROR, "plot_audit_quiet"),
    ):
        pts = [
            point
            for row, method in enumerate(present)
            for dataset in (Dataset.TON_IOT, Dataset.NBAIOT, Dataset.GOTHAM)
            if (
                found := index.get(
                    SummaryKey(dataset, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, measure)
                )
            )
            is not None
            and (point := _summary_point(found, Coordinate(row), dataset_label(dataset)))
            is not None
        ]
        store.write_points(RelationName(name), pts)


def _compliance_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    index = _summary_index(bundle)
    methods = [
        method
        for method in bundle.record.plan.methods
        if SummaryKey(
            Dataset.TON_IOT, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, Measure.MISSED_MALWARE
        )
        in index
    ]
    for measure, name in (
        (Measure.MEAN_INSPECTED_SHARE, "plot_budget_share"),
        (Measure.LARGEST_BUDGET_VIOLATION, "plot_budget_violation"),
        (Measure.DISCOVERY_DELAY, "plot_discovery_delay"),
    ):
        pts = [
            (
                Coordinate(found.mean),
                Coordinate(row),
                dataset_label(Dataset.TON_IOT),
                PaperLabel(""),
            )
            for row, method in enumerate(methods)
            if (
                found := index.get(
                    SummaryKey(
                        Dataset.TON_IOT, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, measure
                    )
                )
            )
            is not None
            and found.mean is not None
        ]
        store.write_points(RelationName(name), pts)
    _comm_kib_plot(store, index, methods)


def _comm_kib_plot(
    store: PublicationStore,
    index: Mapping[SummaryKey, MeasureSummary],
    methods: list[Method],
) -> None:
    comm_pts = [
        (Coordinate(found.mean), Coordinate(row), series, PaperLabel(""))
        for row, method in enumerate(methods)
        for measure, series in (
            (Measure.COORDINATION_KIBIBYTES, PaperLabel("Coordination")),
            (Measure.MODEL_KIBIBYTES, PaperLabel("Model")),
        )
        if (
            found := index.get(
                SummaryKey(Dataset.TON_IOT, Attack.CAMOUFLAGE, method, Setting.UNCHANGED, measure)
            )
        )
        is not None
        and found.mean is not None
    ]
    store.write_points(RelationName("plot_comm_kib"), comm_pts)


def _evasion_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    index = _summary_index(bundle)
    for attack, name in (
        (Attack.BOUNDARY, "plot_evader_boundary"),
        (Attack.INFORMED_BOUNDARY, "plot_evader_informed_boundary"),
    ):
        pts = [
            point
            for row, method in enumerate(bundle.record.plan.methods)
            if (
                found := index.get(
                    SummaryKey(
                        Dataset.TON_IOT, attack, method, Setting.UNCHANGED, Measure.EVADER_DETECTION
                    )
                )
            )
            is not None
            and (point := _summary_point(found, Coordinate(row), _attack_label(attack))) is not None
        ]
        store.write_points(RelationName(name), pts)


def _component_dataset(store: PublicationStore, bundle: StudyBundle, dataset: Dataset) -> None:
    index = _summary_index(bundle)
    settings = [
        condition.setting
        for condition in bundle.record.plan.conditions
        if SummaryKey(
            dataset,
            Attack.CAMOUFLAGE,
            Method.FEDPATROL,
            condition.setting,
            Measure.MISSED_MALWARE,
        )
        in index
    ]
    store.write_labels(
        RelationName(f"labels_comp_{dataset}"),
        [PaperLabel(condition_label(RunCondition(setting=s, level=None))) for s in settings],
    )
    for measure, prefix in (
        (Measure.MISSED_MALWARE, "plot_comp_missed"),
        (Measure.NOVEL_DETECTION, "plot_comp_novel"),
        (Measure.FALSE_POSITIVE_RATE, "plot_comp_fpr"),
    ):
        pts = [
            point
            for row, setting in enumerate(settings)
            if (
                found := index.get(
                    SummaryKey(dataset, Attack.CAMOUFLAGE, Method.FEDPATROL, setting, measure)
                )
            )
            is not None
            and (point := _summary_point(found, Coordinate(row), dataset_label(dataset)))
            is not None
        ]
        store.write_points(RelationName(f"{prefix}_{dataset}"), pts)


def _component_pairs(store: PublicationStore, bundle: StudyBundle, dataset: Dataset) -> None:
    comp_items = [
        item
        for item in bundle.comparisons
        if item.measure is Measure.MISSED_MALWARE
        and item.contrast.reference.condition.setting is Setting.UNCHANGED
        and item.contrast.scenario == Scenario(dataset=dataset, attack=Attack.CAMOUFLAGE)
    ]
    store.write_labels(
        RelationName(f"labels_comp_pair_{dataset}"),
        [PaperLabel(condition_label(item.contrast.comparator.condition)) for item in comp_items],
    )
    pair_pts = [
        (
            Coordinate(item.difference),
            Coordinate(row),
            dataset_label(dataset),
            range_tag(item.interval.lower, item.interval.upper, item.difference),
        )
        for row, item in enumerate(comp_items)
    ]
    store.write_points(RelationName(f"plot_comp_pair_{dataset}"), pair_pts)


def _endpoint_table(store: PublicationStore, bundle: StudyBundle) -> None:
    plan = bundle.record.plan
    values = {
        (item.scenario, item.treatment.method, item.measure): PaperLabel(f"{item.mean:.4f}")
        for item in bundle.summaries
        if item.mean is not None and set(item.seeds) == set(plan.seeds)
    }
    columns = (
        (Method.FEDPATROL, Measure.MISSED_MALWARE),
        (Method.LOGO, Measure.MISSED_MALWARE),
        (Method.PLANNED_PATROL, Measure.MISSED_MALWARE),
        (Method.LOCAL_ONLY, Measure.MISSED_MALWARE),
        (Method.FEDPATROL, Measure.MATCHED_DETECTION),
        (Method.FEDPATROL, Measure.FALSE_POSITIVE_RATE),
    )
    rows: list[PaperRow] = []
    for scenario in plan.scenarios:
        if scenario.dataset in study_config().reporting.secondary_datasets:
            continue
        scores = tuple(values.get((scenario, *pair), PaperLabel("")) for pair in columns)
        if any(scores):
            rows.append((dataset_label(scenario.dataset), _attack_label(scenario.attack), *scores))
    store.write_table(
        RelationName("primary_endpoints"),
        tuple(
            map(
                PaperLabel,
                (
                    "dataset",
                    "attack",
                    "fed_miss",
                    "logo_miss",
                    "plan_miss",
                    "local_miss",
                    "fed_matched",
                    "fed_fpr",
                ),
            )
        ),
        rows,
    )


@dataclass(frozen=True, slots=True, order=True)
class RoundKey:
    attack: Attack
    index: RoundIndex


def _round_samples(bundle: StudyBundle, dataset: Dataset) -> dict[RoundKey, list[Coordinate]]:
    samples: dict[RoundKey, list[Coordinate]] = {}
    for run in bundle.record.outcomes:
        if (
            run.dataset is not dataset
            or run.method is not Method.FEDPATROL
            or run.inspection is None
        ):
            continue
        for step_record in run.inspection.rounds:
            if step_record.novel:
                key = RoundKey(run.attack, step_record.index)
                samples.setdefault(key, []).append(
                    Coordinate(step_record.missed / step_record.novel)
                )
    return samples


def _round_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    for dataset in bundle.record.plan.datasets:
        if dataset in study_config().reporting.secondary_datasets:
            continue
        samples = _round_samples(bundle, dataset)
        points = [
            (
                Coordinate(key.index + 1),
                Coordinate(fmean(values)),
                _attack_label(key.attack),
                PaperLabel(""),
            )
            for key, values in sorted(samples.items())
            if len(values) == len(bundle.record.plan.seeds)
        ]
        store.write_points(RelationName(f"plot_round_misses_{dataset}"), points)


def _component_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    for dataset in bundle.record.plan.datasets:
        _component_dataset(store, bundle, dataset)
        _component_pairs(store, bundle, dataset)


def _budget_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    methods = list(bundle.record.plan.methods)
    store.write_labels(RelationName("labels_budget_methods"), [_method_label(m) for m in methods])
    for dataset in bundle.record.plan.datasets:
        curve = _sweep_points(bundle, dataset, Setting.BUDGET, Measure.MISSED_MALWARE)
        store.write_points(RelationName(f"plot_budget_curve_{dataset}"), curve)
        for measure in (
            Measure.MATCHED_DETECTION,
            Measure.QUIET_AUDIT_ERROR,
            Measure.FPR_AUDIT_ERROR,
        ):
            store.write_points(
                RelationName(f"plot_budget_{measure}_{dataset}"),
                _sweep_points(bundle, dataset, Setting.BUDGET, measure),
            )
        mixed = [
            point
            for item in bundle.summaries
            if item.scenario.dataset is dataset
            and item.treatment.condition.setting is Setting.MIXED_BUDGETS
            and item.measure is Measure.MISSED_MALWARE
            and (
                point := _summary_point(
                    item, Coordinate(methods.index(item.treatment.method)), dataset_label(dataset)
                )
            )
            is not None
        ]
        store.write_points(RelationName(f"plot_mixed_budget_{dataset}"), mixed)


def _robustness_setting(
    store: PublicationStore, bundle: StudyBundle, setting: Setting, name: RelationName
) -> None:
    methods = list(bundle.record.plan.methods)
    pts = [
        point
        for item in bundle.summaries
        if item.scenario.dataset is Dataset.TON_IOT
        and item.treatment.condition.setting is setting
        and item.measure is Measure.MISSED_MALWARE
        and (
            point := _summary_point(
                item,
                Coordinate(methods.index(item.treatment.method)),
                _method_label(item.treatment.method),
            )
        )
        is not None
    ]
    store.write_points(name, pts)


def _robustness_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    methods = list(bundle.record.plan.methods)
    store.write_labels(RelationName("labels_rob_methods"), [_method_label(m) for m in methods])
    for dataset in bundle.record.plan.datasets:
        byz = _sweep_points(bundle, dataset, Setting.DISHONEST_SITES, Measure.MISSED_MALWARE)
        store.write_points(RelationName(f"plot_rob_byz_{dataset}"), byz)
        for setting in (Setting.WRONG_VERDICTS, Setting.VERDICT_DELAY):
            store.write_points(
                RelationName(f"plot_rob_{setting}_{dataset}"),
                _sweep_points(bundle, dataset, setting, Measure.MISSED_MALWARE),
            )
        store.write_points(
            RelationName(f"plot_rob_horizon_{dataset}"),
            _sweep_points(bundle, dataset, Setting.VERDICT_DELAY, Measure.HORIZON_MISSED_MALWARE),
        )
        fpr_pts = [
            (
                Coordinate(item.mean),
                Coordinate(methods.index(item.treatment.method)),
                PaperLabel(condition_label(item.treatment.condition)),
                PaperLabel(""),
            )
            for item in bundle.summaries
            if item.scenario.dataset is dataset
            and item.measure is Measure.FALSE_POSITIVE_RATE
            and item.mean is not None
        ]
        store.write_points(RelationName(f"plot_rob_fpr_{dataset}"), fpr_pts)
    delay = _sweep_points(bundle, Dataset.TON_IOT, Setting.VERDICT_DELAY, Measure.MISSED_MALWARE)
    wrong = _sweep_points(bundle, Dataset.TON_IOT, Setting.WRONG_VERDICTS, Measure.MISSED_MALWARE)
    store.write_points(RelationName("plot_rob_delay"), delay)
    store.write_points(RelationName("plot_rob_wrong"), wrong)
    _robustness_setting(store, bundle, Setting.BURSTS, RelationName("plot_rob_bursts"))
    _robustness_setting(store, bundle, Setting.DROPOUT, RelationName("plot_rob_dropout"))


def _learner_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    scenarios = list(bundle.record.plan.scenarios)
    store.write_labels(
        RelationName("labels_learners"), [PaperLabel(scenario_label(s)) for s in scenarios]
    )
    for measure, name in (
        (Measure.MISSED_MALWARE, "plot_learn_missed"),
        (Measure.NOVEL_DETECTION, "plot_learn_novel"),
        (Measure.FALSE_POSITIVE_RATE, "plot_learn_fpr"),
    ):
        pts = [
            point
            for item in bundle.summaries
            if item.measure is measure
            and (
                point := _summary_point(
                    item,
                    Coordinate(scenarios.index(item.scenario)),
                    PaperLabel(condition_label(item.treatment.condition)),
                )
            )
            is not None
        ]
        store.write_points(RelationName(name), pts)


def _heterogeneity_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    missed = _sweep_points(bundle, Dataset.TON_IOT, Setting.CONCENTRATION, Measure.MISSED_MALWARE)
    novel = _sweep_points(bundle, Dataset.TON_IOT, Setting.CONCENTRATION, Measure.NOVEL_DETECTION)
    store.write_points(RelationName("plot_het_missed"), missed)
    store.write_points(RelationName("plot_het_novel"), novel)


def _scaling_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    missed = _sweep_points(bundle, Dataset.GOTHAM, Setting.SITE_COUNT, Measure.MISSED_MALWARE)
    novel = _sweep_points(bundle, Dataset.GOTHAM, Setting.SITE_COUNT, Measure.NOVEL_DETECTION)
    comm = _sweep_points(bundle, Dataset.GOTHAM, Setting.SITE_COUNT, Measure.COORDINATION_KIBIBYTES)
    store.write_points(RelationName("plot_scale_missed"), missed)
    store.write_points(RelationName("plot_scale_novel"), novel)
    store.write_points(RelationName("plot_scale_comm"), comm)


def study_area(study: Study) -> PublicationArea:
    areas: Mapping[Study, PublicationArea] = {
        Study.DETECTION: PublicationArea.DETECTION,
        Study.COMPONENTS: PublicationArea.COMPONENTS,
        Study.BUDGETS: PublicationArea.BUDGETS,
        Study.HETEROGENEITY: PublicationArea.HETEROGENEITY,
        Study.ROBUSTNESS: PublicationArea.ROBUSTNESS,
        Study.LEARNERS: PublicationArea.LEARNERS,
        Study.SCALING: PublicationArea.SCALING,
    }
    return areas[study]


@step
def populate_study_plots(store: PublicationStore, bundle: StudyBundle) -> None:
    match bundle.study:
        case Study.DETECTION:
            present = _key_methods(bundle)
            store.write_labels(
                RelationName("labels_key_methods"), [_method_label(m) for m in present]
            )
            _endpoint_table(store, bundle)
            _round_plots(store, bundle)
            _detection_range_plots(store, bundle)
            _detection_paired_plots(store, bundle)
            _seed_and_exposure(store, bundle, present)
            _audit_plots(store, bundle, present)
            _compliance_plots(store, bundle)
            _evasion_plots(store, bundle)
        case Study.COMPONENTS:
            _component_plots(store, bundle)
        case Study.BUDGETS:
            _budget_plots(store, bundle)
        case Study.HETEROGENEITY:
            _heterogeneity_plots(store, bundle)
        case Study.ROBUSTNESS:
            _robustness_plots(store, bundle)
        case Study.LEARNERS:
            _learner_plots(store, bundle)
        case Study.SCALING:
            _scaling_plots(store, bundle)


@stage
def prepare_database(db: DuckDBPyConnection, families: FamilySplit) -> PreparedPublication:
    store = init_store(db)
    sources = publication_inputs(families)
    areas: set[PublicationArea] = {PublicationArea.METHODOLOGY, PublicationArea.REPRODUCIBILITY}
    areas.update(dataset_tables(store))
    settings_table(store)
    code = sources_fingerprint(experiment_source_files())
    choice = StudyChoice(seed=None, dataset=None, attack=None, families=families)
    coverage: list[PaperRow] = []
    workload: list[PaperRow] = []
    points: list[PaperRow] = []
    for study in Study:
        plan = plan_study(study, choice)
        path = study_report_path(families, study)
        if not path.is_file():
            coverage.append(coverage_row(study, plan, ItemCount(0)))
            continue
        record = read_record(path, StudyRecord)
        if not record.is_current(study, plan, code):
            raise DataIntegrityError(f"Stale or mismatched {families} record for {study}")
        coverage.append(coverage_row(study, plan, ItemCount(len(record.outcomes))))
        if not record.outcomes:
            continue
        bundle = study_bundle(study, record)
        study_tables(store, bundle)
        workload.extend(diagnostic_tables(store, bundle, points))
        populate_study_plots(store, bundle)
        areas.add(study_area(study))
    workload_table(store, workload, points)
    publication_tables(store, coverage)
    manifest_rows = [
        (PaperLabel(name), PaperLabel(digest)) for name, digest in sorted(sources.items())
    ]
    store.write_table(
        RelationName("reproducibility_manifest"),
        (PaperLabel("source"), PaperLabel("sha256")),
        manifest_rows,
    )
    return PreparedPublication(store=store, sources=sources, areas=frozenset(areas))
