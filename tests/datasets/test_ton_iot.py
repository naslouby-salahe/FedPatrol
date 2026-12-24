import numpy as np
import pytest

from fedpatrol.datasets.sites import PreparedDataset
from fedpatrol.datasets.ton_iot import (
    host_features,
    load_ton_iot,
    mixed_sites,
    read_host_traffic,
)
from fedpatrol.types import Concentration, Dataset, FeatureName, FlowMatrix, Seed, SiteCount
from tests.support.raw_data import HOSTS, every_host_flow, host_flow, write_hosts

FAMILIES = ("ddos", "backdoor", "mitm")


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
    write_hosts(every_host_flow(FAMILIES))
    prepared = load_ton_iot()
    assert {site.name for site in prepared.sites} == set(HOSTS[2:])
    assert prepared.known_families == ("ddos",)
    assert prepared.validation_families == ("backdoor",)
    assert prepared.test_families == ("mitm",)
    assert not prepared.attack_origins
    assert prepared.duplicate_share == 0


def test_the_partition_is_reproducible_and_shuffled() -> None:
    write_hosts(every_host_flow(FAMILIES))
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
