from datetime import UTC, datetime
from pathlib import Path

from fedpatrol.config import study_config
from fedpatrol.paths import (
    cached_arrays_path,
    cached_record_path,
    every_source_file,
    experiment_source_files,
    partial_path,
    publication_file,
    published_artifact,
    published_root,
    raw_source,
    reserved_copy,
    run_log_path,
    study_report_path,
)
from fedpatrol.types import (
    CachedStage,
    Dataset,
    DirectoryName,
    FamilySplit,
    FileDigest,
    FileName,
    PaperFile,
    PublicationArea,
    Study,
)


def test_cached_work_is_filed_by_kind_and_key() -> None:
    key = FileDigest("abc")
    assert cached_record_path(CachedStage.OUTCOMES, key) == Path("outputs/cache/outcomes/abc.json")
    assert cached_arrays_path(CachedStage.OUTCOMES, key) == Path("outputs/cache/outcomes/abc.npz")


def test_publication_paths_separate_outputs_and_results() -> None:
    assert publication_file(PaperFile.CATALOG) == Path("configs/publication/catalog.json")
    assert publication_file(PaperFile.STYLE) == Path("configs/publication/journal.mplstyle")
    assert study_report_path(FamilySplit.VALIDATION, Study.DETECTION) == Path(
        "outputs/studies/validation/detection.json"
    )
    assert published_root(FamilySplit.VALIDATION) == Path("results/validation")
    assert published_artifact(
        published_root(FamilySplit.VALIDATION),
        DirectoryName.FIGURES,
        PublicationArea.DETECTION,
        FileName("tradeoff"),
    ) == Path("results/validation/figures/detection/tradeoff")
    assert reserved_copy(Path("tmp")) == Path("tmp/saved_results")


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


def test_only_rendering_modules_are_outside_the_experiment_digest() -> None:

    excluded = set(every_source_file()) - set(experiment_source_files())
    assert "reporting/render.py" in excluded
    assert all(name.startswith("reporting/") for name in excluded)
    assert "learning.py" in experiment_source_files()
