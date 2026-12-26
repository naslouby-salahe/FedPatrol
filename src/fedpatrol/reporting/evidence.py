from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from fedpatrol.evaluation import FamilyEvidence, RoundEvidence, StudyPlan
from fedpatrol.paths import published_artifact, published_index
from fedpatrol.reporting.catalog import Chart, Library, library
from fedpatrol.reporting.database import PublicationStore, StudyBundle, run_purpose, seed_ranges
from fedpatrol.runtime.execution import write_text
from fedpatrol.types import (
    DirectoryName,
    Extension,
    FamilySplit,
    ItemCount,
    PaperLabel,
    PaperRow,
    RelationName,
    Study,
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


def diagnostic_tables(store: PublicationStore, bundle: StudyBundle) -> None:
    keys = tuple(map(PaperLabel, ("dataset", "attack", "setting", "level", "method", "seed")))
    family_rows: list[PaperRow] = []
    round_rows: list[PaperRow] = []
    for run in bundle.record.outcomes:
        key = (
            PaperLabel(run.dataset),
            PaperLabel(run.attack),
            PaperLabel(run.condition.setting),
            PaperLabel("" if run.condition.level is None else f"{run.condition.level:g}"),
            PaperLabel(run.method),
            PaperLabel(f"{run.seed}"),
        )
        family_rows.extend(
            (
                *key,
                *map(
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
                    ),
                ),
            )
            for family in run.detection.families
        )
        if run.inspection is not None:
            round_rows.extend(
                (
                    *key,
                    *map(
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
                        ),
                    ),
                )
                for record in run.inspection.rounds
            )
    store.write_table(
        RelationName(f"table_{bundle.study}_families"),
        (*keys, *map(PaperLabel, FamilyEvidence.model_fields)),
        family_rows,
    )
    store.write_table(
        RelationName(f"table_{bundle.study}_rounds"),
        (*keys, *map(PaperLabel, RoundEvidence.model_fields)),
        round_rows,
    )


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
    SubElement(body, "p").text = """The replication unit is the seed. Counts give outcomes.
Development results are exploratory. Check input hashes, gates and missing runs before quoting
any value. Edge-IIoTset is secondary."""
    table = SubElement(body, "table")
    for index, row in enumerate((coverage.columns, *coverage.rows)):
        cells = SubElement(table, "tr")
        for value in row:
            SubElement(cells, "th" if index == 0 else "td").text = value
    SubElement(body, "p").text = """Rates are fractions. Family rows repeat benign counts.
Round novel, missed and inspected-novel counts are cumulative. Other counts describe one round.
Eligible and unsupported refer to participating sites. Absent counts flows at other sites.
Missing measurements are unknown."""
    _assets(body, root, catalog)
    write_text(published_index(root), TableText(tostring(page, encoding="unicode", method="html")))
