from collections.abc import Iterator
from pathlib import Path
from statistics import fmean
from xml.etree.ElementTree import Element, SubElement, tostring

from fedpatrol.evaluation import AuditEvidence, FamilyEvidence, RoundEvidence, RunOutcome, StudyPlan
from fedpatrol.paths import published_artifact, published_index
from fedpatrol.reporting.catalog import Chart, Library, library
from fedpatrol.reporting.database import (
    PublicationStore,
    StudyBundle,
    level_text,
    run_purpose,
    seed_ranges,
)
from fedpatrol.reporting.overlap import BenignOverlap, detection_overlap
from fedpatrol.runtime.execution import write_text
from fedpatrol.types import (
    DataIntegrityError,
    Dataset,
    DirectoryName,
    Extension,
    FamilySplit,
    FlowCount,
    ItemCount,
    PaperLabel,
    PaperRow,
    RelationName,
    Share,
    SiteIndex,
    Study,
    TableEntry,
    TableText,
)


def _coverage_name() -> RelationName:
    return RelationName("study_coverage")


def coverage_row(study: Study, plan: StudyPlan, completed: ItemCount) -> PaperRow:
    planned = len(plan.scenarios) * len(plan.treatments) * len(plan.seeds)
    return (
        PaperLabel(study),
        PaperLabel(plan.families),
        PaperLabel(seed_ranges(plan.seeds)),
        PaperLabel(f"{planned}"),
        PaperLabel(f"{completed}"),
        PaperLabel(f"{planned - completed}"),
    )


def _family_row(family: FamilyEvidence) -> PaperRow:
    return tuple(
        map(
            PaperLabel,
            (
                f"{family.site}",
                family.family,
                f"{family.benign_count}",
                f"{family.novel_count}",
                f"{family.false_positives}",
                f"{family.matched_false_positives}",
                f"{family.detected}",
                f"{family.matched}",
                "" if family.target_rate is None else f"{family.target_rate}",
                "" if family.exposed is None else f"{family.exposed}",
                f"{family.strict_matched_false_positives}",
                f"{family.strict_matched}",
                f"{family.matched_benign_ties}",
                f"{family.strict_matched_benign_ties}",
                f"{family.known_count}",
                f"{family.known_matched}",
                "" if family.evader_count is None else f"{family.evader_count}",
                "" if family.evader_matched is None else f"{family.evader_matched}",
            ),
        )
    )


def _audit_row(record: AuditEvidence) -> PaperRow:
    return tuple(
        map(
            PaperLabel,
            (
                f"{record.site}",
                f"{record.site_rounds}",
                f"{record.eligible}",
                f"{record.unsupported}",
                f"{record.ht_numerator}",
                f"{record.ht_denominator}",
                f"{record.projected_numerator}",
                f"{record.projected_denominator}",
                f"{record.assisted_numerator}",
                f"{record.assisted_denominator}",
                f"{record.false_alerts}",
                f"{record.true_benign}",
                f"{record.quiet_estimated}",
                f"{record.quiet_actual}",
                f"{record.quiet_absolute_error}",
                f"{record.active_benign}",
                f"{record.active_alerts}",
                f"{record.active_false_positives}",
                f"{record.active_novel}",
                f"{record.active_missed}",
                f"{record.extra_alerts}",
                f"{record.extra_false_positives}",
                f"{record.extra_novel_caught}",
                f"{record.swapped_alerts}",
                f"{record.promoted_false_positives}",
                f"{record.displaced_false_positives}",
                f"{record.promoted_novel_caught}",
                f"{record.displaced_novel_caught}",
                f"{record.absent_flows}",
                f"{record.absent_benign}",
                f"{record.absent_alerts}",
                f"{record.absent_false_positives}",
                f"{record.absent_novel}",
                f"{record.absent_missed}",
            ),
        )
    )


def _alert_changes(sites: tuple[AuditEvidence, ...]) -> PaperRow:
    changes = (
        sum(site.extra_alerts for site in sites),
        sum(site.swapped_alerts for site in sites),
        sum(
            site.extra_false_positives
            + site.promoted_false_positives
            - site.displaced_false_positives
            for site in sites
        ),
        sum(
            site.extra_novel_caught + site.promoted_novel_caught - site.displaced_novel_caught
            for site in sites
        ),
    )
    return tuple(PaperLabel(f"{count}") for count in changes)


def _active_counts(sites: tuple[AuditEvidence, ...]) -> tuple[FlowCount, ...]:
    eligible = sum(site.eligible for site in sites)
    unsupported = sum(site.unsupported for site in sites)
    alerts = sum(site.active_alerts for site in sites)
    false = sum(site.active_false_positives for site in sites)
    benign = sum(site.active_benign for site in sites)
    novel = sum(site.active_novel for site in sites)
    missed = sum(site.active_missed for site in sites)
    return tuple(map(FlowCount, (eligible, unsupported, alerts, false, benign, novel, missed)))


def _absent_counts(sites: tuple[AuditEvidence, ...]) -> tuple[FlowCount, ...]:
    absent = sum(site.absent_flows for site in sites)
    absent_alerts = sum(site.absent_alerts for site in sites)
    absent_false = sum(site.absent_false_positives for site in sites)
    absent_benign = sum(site.absent_benign for site in sites)
    absent_novel = sum(site.absent_novel for site in sites)
    absent_missed = sum(site.absent_missed for site in sites)
    return tuple(
        map(
            FlowCount,
            (absent, absent_alerts, absent_false, absent_benign, absent_novel, absent_missed),
        )
    )


def _workload_totals(sites: tuple[AuditEvidence, ...]) -> PaperRow:
    active_counts = _active_counts(sites)
    absent_counts = _absent_counts(sites)
    eligible, unsupported, alerts, false, benign, novel, missed = active_counts
    absent, absent_alerts, absent_false, absent_benign, absent_novel, absent_missed = absent_counts
    windows = sum(site.site_rounds for site in sites)
    totals = (*active_counts, *absent_counts, windows)
    ratios = (
        (unsupported, eligible),
        (alerts, eligible),
        (false, eligible),
        (false, benign),
        (alerts - false, alerts),
        (missed, novel),
        (absent_alerts, absent),
        (absent_false, absent),
        (absent_false, absent_benign),
        (absent_alerts - absent_false, absent_alerts),
        (absent_missed, absent_novel),
        (sum(site.quiet_absolute_error for site in sites), windows),
    )
    return (
        *(PaperLabel(f"{count}") for count in totals),
        *_alert_changes(sites),
        *(
            PaperLabel(f"{num / den:.17g}" if den else TableEntry.NOT_MEASURED)
            for num, den in ratios
        ),
    )


def _round_row(record: RoundEvidence) -> PaperRow:
    return tuple(
        map(
            PaperLabel,
            (
                f"{record.index}",
                f"{record.novel}",
                f"{record.missed}",
                f"{record.inspected_novel}",
                f"{record.inspected}",
                f"{record.quota}",
                f"{record.eligible}",
                f"{record.unsupported}",
                f"{record.absent}",
                f"{record.extra_alerts}",
                f"{record.extra_false_positives}",
                f"{record.extra_novel_caught}",
                f"{record.swapped_alerts}",
                f"{record.promoted_false_positives}",
                f"{record.displaced_false_positives}",
                f"{record.promoted_novel_caught}",
                f"{record.displaced_novel_caught}",
            ),
        )
    )


def round_rows(records: tuple[RoundEvidence, ...], key: PaperRow) -> Iterator[PaperRow]:
    prior_totals = (0, 0, 0)
    for index, record in enumerate(records):
        if record.index != index:
            raise DataIntegrityError(f"{key} expected round {index}, received {record.index}")
        current = record.novel, record.missed, record.inspected_novel
        novel, missed, inspected = (a - b for a, b in zip(current, prior_totals, strict=True))
        if not (0 <= missed <= novel and 0 <= inspected <= min(novel, record.inspected)):
            raise DataIntegrityError(f"{key} inconsistent malware counts in round {index}")
        prior_totals = current
        yield (
            *key,
            *_round_row(record),
            PaperLabel(f"{novel}"),
            PaperLabel(f"{missed}"),
            PaperLabel(f"{inspected}"),
            PaperLabel(f"{missed / novel:.17g}" if novel else TableEntry.NOT_MEASURED),
            PaperLabel(f"{inspected / novel:.17g}" if novel else TableEntry.NOT_MEASURED),
        )


def _site_row(
    families: list[FamilyEvidence], audit: AuditEvidence | None, key: PaperRow
) -> PaperRow:
    first = families[0]
    support = first.benign_count
    held = first.false_positives / support
    stream = (
        audit.false_alerts / audit.true_benign if audit is not None and audit.true_benign else None
    )
    values = (
        first.target_rate,
        held,
        stream,
        None if stream is None else held - stream,
        first.matched_false_positives / support,
        first.strict_matched_false_positives / support,
        fmean(f.detected / f.novel_count for f in families),
        fmean(f.matched / f.novel_count for f in families),
        fmean(f.strict_matched / f.novel_count for f in families),
    )
    return (
        *key,
        PaperLabel(f"{first.site}"),
        PaperLabel(f"{support}"),
        PaperLabel(f"{len(families)}"),
        *(
            PaperLabel(TableEntry.NOT_MEASURED if value is None else f"{value:.17g}")
            for value in values
        ),
    )


def _overlap_columns() -> PaperRow:
    return tuple(
        map(
            PaperLabel,
            (
                "scaled_same_site_matches",
                "scaled_any_site_matches",
                "unmatched_benign_count",
                "unmatched_fpr_lower",
                "unmatched_fpr_upper",
                "calibration_count",
                "calibration_rank_step",
                "target_below_rank_step",
            ),
        )
    )


def _sensitivity(family: FamilyEvidence, counts: tuple[BenignOverlap, ...]) -> PaperRow:
    if not counts:
        return (PaperLabel(TableEntry.NOT_MEASURED),) * len(_overlap_columns())
    if family.site >= len(counts) or family.benign_count != counts[family.site].support:
        raise DataIntegrityError(f"Detection support differs from prepared site {family.site}")
    site = counts[family.site]
    return (*site.bounds(family.false_positives), *site.resolution(family.target_rate))


def _disparity(rates: list[Share]) -> PaperRow:
    if not rates:
        return (PaperLabel(TableEntry.NOT_MEASURED), PaperLabel(TableEntry.NOT_MEASURED))
    peak = max(rates)
    return (PaperLabel(f"{peak:.17g}"), PaperLabel(f"{peak - fmean(rates):.17g}"))


def _site_points(
    run: RunOutcome, key: PaperRow, counts: tuple[BenignOverlap, ...]
) -> list[PaperRow]:
    audits = {} if run.inspection is None else {a.site: a for a in run.inspection.audits}
    groups: dict[SiteIndex, list[FamilyEvidence]] = {}
    for family in run.detection.families:
        groups.setdefault(family.site, []).append(family)
    if not groups:
        return []
    held = _disparity([Share(fs[0].false_positives / fs[0].benign_count) for fs in groups.values()])
    stream = [Share(a.false_alerts / a.true_benign) for a in audits.values() if a.true_benign > 0]
    online = _disparity(stream)
    rows: list[PaperRow] = []
    for site, families in groups.items():
        rows.append(
            (
                *_site_row(families, audits.get(site), key),
                *held,
                PaperLabel(f"{len(stream)}"),
                *online,
                *_sensitivity(families[0], counts),
            )
        )
    return rows


def _run_keys() -> PaperRow:
    return tuple(map(PaperLabel, ("dataset", "attack", "setting", "level", "method", "seed")))


def diagnostic_tables(
    store: PublicationStore, bundle: StudyBundle, points: list[PaperRow]
) -> list[PaperRow]:
    keys = _run_keys()
    workload: list[PaperRow] = []
    audit_rows: list[PaperRow] = []
    family_rows: list[PaperRow] = []
    rounds: list[PaperRow] = []
    overlaps = {
        dataset: detection_overlap(dataset)
        for dataset in {run.dataset for run in bundle.record.outcomes}
        if bundle.study is Study.DETECTION
    }
    for run in bundle.record.outcomes:
        key = (
            PaperLabel(run.dataset),
            PaperLabel(run.attack),
            PaperLabel(run.condition.setting),
            level_text(run.condition),
            PaperLabel(run.method),
            PaperLabel(f"{run.seed}"),
        )
        points.extend(
            _site_points(run, (PaperLabel(bundle.study), *key), overlaps.get(run.dataset, ()))
        )
        family_rows.extend((*key, *_family_row(family)) for family in run.detection.families)
        if run.inspection is not None:
            if run.inspection.audits:
                workload.append(
                    (PaperLabel(bundle.study), *key, *_workload_totals(run.inspection.audits))
                )
            audit_rows.extend((*key, *_audit_row(record)) for record in run.inspection.audits)
            rounds.extend(round_rows(run.inspection.rounds, key))
    store.write_table(
        RelationName(f"table_{bundle.study}_audits"),
        (*keys, *map(PaperLabel, AuditEvidence.model_fields)),
        audit_rows,
    )
    store.write_table(
        RelationName(f"table_{bundle.study}_families"),
        (*keys, *map(PaperLabel, FamilyEvidence.model_fields)),
        family_rows,
    )
    store.write_table(
        RelationName(f"table_{bundle.study}_rounds"),
        (
            *keys,
            *map(PaperLabel, RoundEvidence.model_fields),
            PaperLabel("round_novel"),
            PaperLabel("round_missed"),
            PaperLabel("round_inspected_novel"),
            PaperLabel("round_miss_rate"),
            PaperLabel("round_novel_inspection_rate"),
        ),
        rounds,
    )
    return workload


def workload_table(store: PublicationStore, rows: list[PaperRow], points: list[PaperRow]) -> None:
    keys = (PaperLabel("study"), *_run_keys())
    headings = (
        "site",
        "benign_count",
        "family_count",
        "target_rate",
        "held_out_fpr",
        "stream_fpr",
        "held_out_minus_stream_fpr",
        "matched_fpr",
        "strict_matched_fpr",
        "novel_detection",
        "matched_detection",
        "strict_matched_detection",
        "run_max_site_fpr",
        "run_max_minus_mean_site_fpr",
        "run_stream_sites",
        "run_max_site_stream_fpr",
        "run_max_minus_mean_site_stream_fpr",
        *_overlap_columns(),
    )
    store.write_table(
        RelationName("site_operating_points"), (*keys, *map(PaperLabel, headings)), points
    )
    columns = (
        "eligible",
        "unsupported",
        "active_alerts",
        "active_false_positives",
        "active_benign",
        "active_novel",
        "active_missed",
        "absent_flows",
        "absent_alerts",
        "absent_false_positives",
        "absent_benign",
        "absent_novel",
        "absent_missed",
        "site_rounds",
        "extra_alerts",
        "swapped_alerts",
        "net_false_positives",
        "net_novel_caught",
        "unsupported_share",
        "active_alert_share",
        "active_false_alarms_per_flow",
        "active_pooled_fpr",
        "active_precision",
        "active_miss_rate",
        "absent_alert_share",
        "absent_false_alarms_per_flow",
        "absent_pooled_fpr",
        "absent_precision",
        "absent_miss_rate",
        "quiet_window_mae",
    )
    store.write_table(RelationName("operator_workload"), (*keys, *map(PaperLabel, columns)), rows)


def publication_tables(store: PublicationStore, coverage: list[PaperRow]) -> None:
    store.write_table(
        _coverage_name(),
        tuple(map(PaperLabel, ("study", "split", "seeds", "planned", "completed", "missing"))),
        coverage,
    )
    points: list[PaperRow] = []
    labels: list[PaperRow] = []
    for figure in library().figures:
        for index, panel in enumerate(figure.panels, 1):
            if panel.source is None:
                continue
            prefix = (PaperLabel(figure.name), PaperLabel(f"{index}"), PaperLabel(panel.source))
            for x, y, series, tag in store.points(panel.source):
                points.append(
                    (*prefix, PaperLabel(f"{x:.17g}"), PaperLabel(f"{y:.17g}"), series, tag)
                )
            names = panel.categories if panel.labels is None else store.labels(panel.labels)
            for position, name in enumerate(names):
                labels.append((*prefix, PaperLabel(f"{position}"), name))
    store.write_table(
        RelationName("figure_points"),
        tuple(map(PaperLabel, ("figure", "panel", "relation", "x", "y", "series", "tag"))),
        points,
    )
    store.write_table(
        RelationName("figure_labels"),
        tuple(map(PaperLabel, ("figure", "panel", "relation", "position", "label"))),
        labels,
    )


def _assets(body: Element, root: Path, catalog: Library) -> None:
    for kind, items, extension in (
        (DirectoryName.FIGURES, catalog.figures, Extension.PDF),
        (DirectoryName.TABLES, catalog.tables, Extension.CSV),
    ):
        SubElement(body, "h2").text = kind.title()
        listings = SubElement(body, "ul")
        for item in items:
            path = published_artifact(root, kind, item.area, item.name).with_suffix(extension)
            entry = SubElement(listings, "li")
            if path.is_file():
                link = SubElement(entry, "a", href=path.relative_to(root).as_posix())
                link.text = item.name
            else:
                link = SubElement(entry, "span")
                link.text = f"{item.name} (unavailable)"
            description = item.caption if isinstance(item, Chart) else item.title
            link.tail = f" — {description}"


def write_index(
    root: Path, families: FamilySplit, store: PublicationStore, catalog: Library
) -> None:
    coverage = store.tables[_coverage_name()]
    complete = len(coverage.rows) == len(Study) and all(
        planned == done for _, _, _, planned, done, _ in coverage.rows
    )
    status = "All planned runs present" if complete else "Incomplete study coverage"
    page = Element("html", lang="en")
    head = SubElement(page, "head")
    SubElement(head, "meta", charset="utf-8")
    SubElement(head, "title").text = "FedPatrol evidence"
    SubElement(head, "style").text = """
body{font:16px system-ui;line-height:1.55;color:#183447;margin:4% auto;width:88%;max-width:980px}
a{color:#006857}li{margin-bottom:.65em}span{color:#705340}
td,th{padding:.4em .8em;border-bottom:1px solid #ccc;text-align:right}
td:first-child{text-align:left}"""
    body = SubElement(page, "body")
    SubElement(body, "h1").text = f"FedPatrol · {run_purpose(families)}"
    SubElement(body, "strong").text = status
    gates = store.tables.get(RelationName("table_gates"))
    covered = len(gates.rows) if gates else 0
    SubElement(
        body, "p"
    ).text = f"Current dataset gate reports available for {covered} of {len(Dataset)} datasets."
    SubElement(body, "p").text = """The replication unit is the seed. Counts give outcomes.
Development results are exploratory. Check input hashes, gates and missing runs before quoting
any value. Edge-IIoTset is secondary."""
    table = SubElement(body, "table")
    for index, row in enumerate((coverage.columns, *coverage.rows)):
        cells = SubElement(table, "tr")
        for value in row:
            SubElement(cells, "th" if index == 0 else "td").text = value
    SubElement(body, "p").text = """Rates are fractions. Family rows repeat benign and known counts.
Ties count benign scores equal to the empirical quantile.
Known and evader hits use the ordinary matched threshold.
Round novel, missed and inspected-novel counts are cumulative. Other counts describe one round.
Eligible and unsupported refer to participating sites. Absent counts flows at other sites.
Extra alerts count only newly flagged flows. Extra novel catches exclude confirmed positives.
Audit totals sum within-window shares at each site. Missing measurements are unknown."""
    _assets(body, root, catalog)
    write_text(published_index(root), TableText(tostring(page, encoding="unicode", method="html")))
