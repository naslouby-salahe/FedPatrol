import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.datasets import prepare
from fedpatrol.datasets.flows import (
    PreparedDataset,
    flow_features,
)
from fedpatrol.datasets.prepare import (
    device_sites,
    host_features,
    load_edge_iiot,
    load_gotham,
    load_nbaiot,
    load_ton_iot,
    mixed_sites,
    prepare_all,
    prepare_dataset,
    read_host_traffic,
    require_raw_sources,
)
from fedpatrol.paths import (
    prepared_arrays_path,
    prepared_manifest_path,
    raw_source,
    run_log_directory,
)
from fedpatrol.types import (
    Concentration,
    DataIntegrityError,
    Dataset,
    FamilyName,
    FeatureName,
    FlowMatrix,
    LogEvent,
    Seed,
    SiteCount,
)
from tests.support import (
    HOSTS,
    every_host_flow,
    host_flow,
    write_edge,
    write_gotham,
    write_hosts,
    write_nbaiot,
    write_table,
)

EDGE_FAMILIES = ("DDoS_HTTP_Flood", "Uploading", "XSS")


def test_each_sensor_with_readable_times_becomes_a_site() -> None:
    write_edge(EDGE_FAMILIES)
    prepared = load_edge_iiot()
    assert [site.name for site in prepared.sites] == ["Distance", "phValue"]
    assert prepared.features == flow_features(Dataset.EDGE_IIOT)


def test_attack_files_name_their_family() -> None:
    write_edge((*EDGE_FAMILIES, "OS_Fingerprinting"))
    prepared = load_edge_iiot()
    assert prepared.known_families == ("DDoS_HTTP_Flood",)
    assert prepared.validation_families == ("Uploading",)
    assert prepared.test_families == ("XSS",)
    assert set(prepared.attacks) == set(EDGE_FAMILIES)
    assert not prepared.attack_origins


def test_features_missing_from_the_capture_are_not_offered() -> None:
    features = study_config().datasets.network_flows[Dataset.EDGE_IIOT].features
    assert not [name for name in features if name.endswith(("hop_limit", "receive_window"))]


GOTHAM_FAMILIES = ("TCP Scan", "Reporting", "Telnet Brute Force")


def test_devices_of_one_type_form_one_site() -> None:
    write_gotham(GOTHAM_FAMILIES)
    prepared = load_gotham()
    assert [site.name for site in prepared.sites] == ["camera", "meter"]
    assert prepared.known_families == ("TCP Scan",)
    assert prepared.validation_families == ("Reporting",)
    assert prepared.test_families == ("Telnet Brute Force",)
    assert set(prepared.attack_origins[FamilyName("TCP Scan")]) == {"camera"}


def test_flows_repeated_across_devices_of_a_type_are_kept_once() -> None:
    write_gotham(GOTHAM_FAMILIES)
    site = load_gotham().sites[0]
    parts = (site.bootstrap, site.threshold, site.stream, site.test)
    assert sum(len(part) for part in parts) == 210


def test_single_devices_become_sites_and_small_ones_are_skipped() -> None:
    write_gotham(GOTHAM_FAMILIES)
    prepared = device_sites(SiteCount(2))
    assert [site.name for site in prepared.sites] == ["camera-1", "meter-1"]
    assert set(prepared.attack_origins[FamilyName("Reporting")]) == {"camera-1"}


def test_a_larger_federation_contains_the_smaller_one() -> None:
    write_gotham(GOTHAM_FAMILIES)
    small = {site.name for site in device_sites(SiteCount(1)).sites}
    assert small < {site.name for site in device_sites(SiteCount(2)).sites}


def test_attacks_do_not_depend_on_the_chosen_devices() -> None:
    write_gotham(GOTHAM_FAMILIES)
    assert set(device_sites(SiteCount(1)).attacks) == set(GOTHAM_FAMILIES)


def test_more_sites_than_usable_devices_are_refused() -> None:
    write_gotham(GOTHAM_FAMILIES)
    with pytest.raises(DataIntegrityError, match="2 Gotham devices"):
        device_sites(SiteCount(3))


EVERY = ("gafgyt_tcp", "gafgyt_udp", "mirai_scan")


def test_a_device_without_mirai_files_is_still_a_site() -> None:
    write_nbaiot({"Doorbell": EVERY, "Webcam": EVERY[:2]})
    prepared = load_nbaiot()
    assert [site.name for site in prepared.sites] == ["Doorbell", "Webcam"]
    assert set(prepared.attack_origins[FamilyName("mirai_scan")]) == {"Doorbell"}
    assert prepared.features == ("MI_dir_L5_weight", "MI_dir_L5_mean")


def test_families_that_collapse_in_single_precision_survive() -> None:
    write_nbaiot({"Doorbell": EVERY})
    columns = ["MI_dir_L5_weight", "MI_dir_L5_mean"]
    path = raw_source(Dataset.NBAIOT) / "Doorbell" / "gafgyt_attacks" / "tcp.csv"
    values = [1.5e14 + index for index in range(40)]
    write_table(path, columns, [{columns[0]: value, columns[1]: 60} for value in values])
    assert len(np.unique(np.array(values, dtype=np.float32))) < 20
    assert len(load_nbaiot().attacks[FamilyName("gafgyt_tcp")]) == 40


def test_benign_flows_stay_in_capture_order() -> None:
    write_nbaiot({"Doorbell": EVERY})
    site = load_nbaiot().sites[0]
    weights = np.concatenate([site.bootstrap, site.threshold, site.stream, site.test])[:, 0]
    assert (np.diff(weights) > 0).all()


def test_each_file_gives_at_most_the_configured_attack_flows() -> None:
    write_nbaiot({"Doorbell": EVERY})
    most = study_config().datasets.devices.most_attacks_per_file
    columns = ["MI_dir_L5_weight", "MI_dir_L5_mean"]
    path = raw_source(Dataset.NBAIOT) / "Doorbell" / "gafgyt_attacks" / "udp.csv"
    write_table(path, columns, [{columns[0]: 7e6 + index, columns[1]: 1} for index in range(2000)])
    assert len(load_nbaiot().attacks[FamilyName("gafgyt_udp")]) == most


def test_devices_with_different_columns_are_rejected() -> None:
    write_nbaiot({"Doorbell": EVERY, "Webcam": EVERY})
    path = raw_source(Dataset.NBAIOT) / "Webcam" / "benign_traffic.csv"
    write_table(path, ["other"], [{"other": index} for index in range(210)])
    with pytest.raises(DataIntegrityError, match="column layouts"):
        load_nbaiot()


TON_FAMILIES = ("ddos", "backdoor", "mitm")


def every_site_row(prepared: PreparedDataset) -> FlowMatrix:
    parts = [
        part
        for site in prepared.sites
        for part in (site.bootstrap, site.threshold, site.stream, site.test)
    ]
    return np.concatenate(parts)


def test_the_byte_order_mark_is_not_part_of_the_first_column() -> None:
    write_hosts([host_flow("10.0.0.1", 5)])
    assert read_host_traffic().hosts.tolist() == ["10.0.0.1"]


def test_categories_become_fixed_indicators() -> None:
    write_hosts([host_flow("h", 5, service="smb;gssapi"), host_flow("h", 5, service="unheard")])
    names = host_features()
    rows = read_host_traffic().rows
    assert len(names) == rows.shape[1]
    first = {names[place] for place in np.flatnonzero(rows[:1])}
    assert first == {"src_bytes", "protocol_tcp", "service_smb", "service_gssapi", "state_SF"}
    assert rows[1, [name.startswith("service_") for name in names]].tolist() == [0] * 7


def test_unreadable_measures_become_zero() -> None:
    write_hosts([host_flow("h", 5, duration="-"), host_flow("h", 5, duration="nan")])
    column = host_features().index(FeatureName("duration"))
    assert read_host_traffic().rows[:, column].tolist() == [0, 0]


def test_the_eight_hosts_with_most_flows_become_sites() -> None:
    write_hosts(every_host_flow(TON_FAMILIES))
    prepared = load_ton_iot()
    assert {site.name for site in prepared.sites} == set(HOSTS[2:])
    assert prepared.known_families == ("ddos",)
    assert prepared.validation_families == ("backdoor",)
    assert prepared.test_families == ("mitm",)
    assert not prepared.attack_origins
    assert prepared.duplicate_share == 0


def test_the_partition_is_reproducible_and_shuffled() -> None:
    write_hosts(every_host_flow(TON_FAMILIES))
    first, second = load_ton_iot(), load_ton_iot()
    assert np.array_equal(every_site_row(first), every_site_row(second))
    column = host_features().index(FeatureName("src_bytes"))
    assert (np.diff(first.sites[0].stream[:, column]) < 0).any()


def test_the_duplicate_share_counts_repeated_benign_flows() -> None:
    rows = [host_flow("h", index) for index in range(200)]
    write_hosts([*rows, *rows, host_flow("h", 1, label=1, type="ddos")])
    assert load_ton_iot().duplicate_share == pytest.approx(0.5)


def test_mixed_sites_share_out_every_flow_once() -> None:
    write_hosts([host_flow("h", 10 * index % 7001) for index in range(2400)])
    prepared = mixed_sites(Concentration(50), Seed(1), SiteCount(4))
    rows = every_site_row(prepared)
    assert len(prepared.sites) == 4
    assert prepared.dataset is Dataset.TON_IOT
    assert len(rows) == len(np.unique(rows, axis=0)) == 2400


def test_a_low_concentration_gives_less_even_sites() -> None:
    write_hosts([host_flow("h", 1.01**index) for index in range(2400)])
    sizes = {
        concentration: [
            len(site.stream)
            for site in mixed_sites(Concentration(concentration), Seed(2), SiteCount(4)).sites
        ]
        for concentration in (0.2, 100)
    }
    assert np.ptp(sizes[0.2]) > np.ptp(sizes[100])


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
