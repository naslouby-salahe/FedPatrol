from datetime import UTC, datetime
from pathlib import Path

from fedpatrol.config import study_config
from fedpatrol.paths import (
    cached_arrays_path,
    cached_record_path,
    every_source_file,
    partial_path,
    published_figure,
    published_table,
    raw_source,
    run_log_path,
)
from fedpatrol.types import (
    CachedStage,
    Dataset,
    FigureFormat,
    FigureKind,
    FileDigest,
    FileName,
    Measure,
    PublishedTable,
    StudyName,
)


def test_cached_work_is_filed_by_kind_and_key() -> None:
    key = FileDigest("abc")
    assert cached_record_path(CachedStage.OUTCOMES, key) == Path("outputs/cache/outcomes/abc.json")
    assert cached_arrays_path(CachedStage.OUTCOMES, key) == Path("outputs/cache/outcomes/abc.npz")


def test_everything_published_sits_in_the_results_folder_of_its_study() -> None:
    study = StudyName("detection")
    tables = [published_table(study, table) for table in PublishedTable]
    figures = [
        published_figure(study, measure, kind, extension)
        for measure in Measure
        for kind in FigureKind
        for extension in FigureFormat
    ]
    assert {path.parent for path in (*tables, *figures)} == {Path("results/detection")}
    assert len({*tables, *figures}) == len(tables) + len(figures)
    assert Path("results/detection/missed_malware_summary.pdf") in figures


def test_raw_sources_sit_under_the_raw_data_folder() -> None:
    for dataset in Dataset:
        expected = Path("data/raw") / study_config().raw_sources[dataset]
        assert raw_source(dataset) == expected


def test_a_partial_file_sits_beside_its_target() -> None:
    target = Path("outputs/reports/doctor.json")
    partial = partial_path(target)
    assert partial.parent == target.parent
    assert partial.name.startswith(target.name)
    assert partial != target


def test_run_logs_are_named_by_their_start_and_sort_by_time() -> None:
    first = run_log_path(datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC))
    second = run_log_path(datetime(2026, 1, 2, 3, 4, 5, 7, tzinfo=UTC))
    assert first == Path("outputs/logs/20260102T030405000006Z.jsonl")
    assert first < second


def test_every_source_file_is_listed_by_its_place_in_the_package() -> None:
    files = every_source_file()
    assert FileName("cli.py") in files
    assert FileName("runtime/logs.py") in files
    assert all(path.is_file() for path in files.values())
