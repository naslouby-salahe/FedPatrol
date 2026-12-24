import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from fedpatrol.datasets import prepare
from fedpatrol.datasets.prepare import prepare_all, prepare_dataset, require_raw_sources
from fedpatrol.datasets.sites import PreparedDataset
from fedpatrol.paths import (
    prepared_arrays_path,
    prepared_manifest_path,
    raw_source,
    run_log_directory,
)
from fedpatrol.types import DataIntegrityError, Dataset, LogEvent
from tests.support.raw_data import (
    every_host_flow,
    write_edge,
    write_gotham,
    write_hosts,
    write_nbaiot,
)

DEVICE = {"Doorbell": ("gafgyt_tcp", "gafgyt_scan", "mirai_scan")}


def refuse(dataset: Dataset) -> PreparedDataset:
    raise AssertionError(f"{dataset} was rebuilt")


def assert_same(first: PreparedDataset, second: PreparedDataset) -> None:
    assert first.features == second.features
    assert first.duplicate_share == second.duplicate_share
    assert (first.known_families, first.validation_families, first.test_families) == (
        second.known_families,
        second.validation_families,
        second.test_families,
    )
    assert list(first.attacks) == list(second.attacks)
    for family, rows in first.attacks.items():
        np.testing.assert_array_equal(rows, second.attacks[family], strict=True)
        np.testing.assert_array_equal(
            first.attack_origins[family], second.attack_origins[family], strict=True
        )
    for one, other in zip(first.sites, second.sites, strict=True):
        assert one.name == other.name
        np.testing.assert_array_equal(one.bootstrap, other.bootstrap, strict=True)
        np.testing.assert_array_equal(one.threshold, other.threshold, strict=True)
        np.testing.assert_array_equal(one.stream, other.stream, strict=True)
        np.testing.assert_array_equal(one.test, other.test, strict=True)


def test_a_second_call_reads_the_stored_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    write_nbaiot(DEVICE)
    first = prepare_dataset(Dataset.NBAIOT)
    monkeypatch.setattr(prepare, "_load", refuse)
    assert_same(first, prepare_dataset(Dataset.NBAIOT))


def test_changed_raw_files_are_prepared_again() -> None:
    write_nbaiot(DEVICE)
    prepare_dataset(Dataset.NBAIOT)
    write_nbaiot({**DEVICE, "Webcam": DEVICE["Doorbell"]})
    assert len(prepare_dataset(Dataset.NBAIOT).sites) == 2


@pytest.mark.parametrize("target", [prepared_arrays_path, prepared_manifest_path])
def test_a_damaged_copy_is_logged_and_rebuilt(
    target: Callable[[Dataset], Path],
) -> None:
    write_nbaiot(DEVICE)
    first = prepare_dataset(Dataset.NBAIOT)
    target(Dataset.NBAIOT).write_bytes(b"damaged")
    assert_same(first, prepare_dataset(Dataset.NBAIOT))
    logs = "".join(path.read_text("utf-8") for path in run_log_directory().glob("*.jsonl"))
    events = [json.loads(line)["event"] for line in logs.splitlines()]
    assert events.count(LogEvent.RESULT_UNREADABLE) == 1


def test_every_dataset_can_be_prepared() -> None:
    write_hosts(every_host_flow(("ddos", "backdoor", "mitm")))
    write_nbaiot(DEVICE)
    write_edge(("DDoS_HTTP_Flood", "Uploading", "XSS"))
    write_gotham(("TCP Scan", "Reporting", "Telnet Brute Force"))
    prepare_all(tuple(Dataset))
    for dataset in Dataset:
        prepared = prepare_dataset(dataset)
        assert prepared.dataset is dataset
        assert prepared.known_families
        assert prepared.test_families
        width = len(prepared.features)
        assert all(site.stream.shape[1] == width for site in prepared.sites)
        assert all(rows.shape[1] == width for rows in prepared.attacks.values())


def test_an_empty_source_is_reported() -> None:
    with pytest.raises(DataIntegrityError, match="missing"):
        prepare_dataset(Dataset.GOTHAM)


def test_a_missing_source_is_named() -> None:
    raw_source(Dataset.GOTHAM).rmdir()
    with pytest.raises(DataIntegrityError, match="Gotham"):
        require_raw_sources()
    raw_source(Dataset.GOTHAM).mkdir()
    assert require_raw_sources() == tuple(Dataset)
