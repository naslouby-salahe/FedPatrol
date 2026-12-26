from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from fedpatrol.config import study_config
from fedpatrol.datasets.flows import (
    AttackPool,
    Capture,
    CaptureFlows,
    MeasuredTraffic,
    assemble,
    benign_counts,
    benign_flows,
    capture_flows,
    compress,
    describe_flows,
    family_flows,
    first_occurrences,
    flow_features,
    split_site,
    without_gaps,
)
from fedpatrol.paths import run_log_directory
from fedpatrol.types import (
    DataIntegrityError,
    Dataset,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    FlowCount,
    FlowMeasure,
    LogEvent,
    Share,
    SiteName,
)
from tests.support import (
    EDGE_COLUMNS,
    GOTHAM_COLUMNS,
    Row,
    edge_packet,
    edge_sensor_file,
    gotham_file,
    gotham_packet,
    write_table,
)

KNOWN, NOVEL = FamilyName("ddos"), FamilyName("mitm")


def numbered(start: float, count: int) -> FeatureMatrix:
    return np.column_stack([np.arange(start, start + count), np.ones(count)])


def pool(rows: FeatureMatrix, origin: str = "a") -> AttackPool:
    return AttackPool(rows, np.full(len(rows), origin, dtype=np.str_))


def traffic(
    benign: Mapping[str, FeatureMatrix], attacks: Mapping[FamilyName, AttackPool]
) -> MeasuredTraffic:
    return MeasuredTraffic(
        dataset=Dataset.TON_IOT,
        features=(FeatureName("size"), FeatureName("constant")),
        benign={SiteName(name): rows for name, rows in benign.items()},
        attacks=attacks,
        duplicate_share=Share(0),
    )


class LoggedEvent(BaseModel):
    event: str
    flows: int = 0


def logged_events() -> list[LoggedEvent]:
    lines = "".join(path.read_text("utf-8") for path in run_log_directory().glob("*.jsonl"))
    return [LoggedEvent.model_validate_json(line) for line in lines.splitlines()]


def flows_logged(event: LogEvent) -> list[int]:
    return [entry.flows for entry in logged_events() if entry.event == event]


def test_the_first_copy_of_each_row_is_kept_in_order() -> None:
    rows = np.array([[3.0, 1], [1, 1], [3, 1], [2, 1], [1, 1]])
    assert first_occurrences(rows).tolist() == [0, 1, 3]


def test_negative_zero_is_the_same_flow_as_zero() -> None:
    assert first_occurrences(np.array([[0.0], [-0.0]])).tolist() == [0]


def test_flows_that_differ_only_beyond_single_precision_are_kept_apart() -> None:
    rows = np.array([[1e9 + step] for step in range(8)])
    assert len(np.unique(rows.astype(np.float32))) == 1
    assert len(first_occurrences(rows)) == 8
    sites = assemble(traffic({"a": 1e9 + numbered(0, 200)}, {})).sites
    assert sum(len(part) for part in (sites[0].bootstrap, sites[0].threshold)) == 70


def test_missing_and_infinite_values_become_zero() -> None:
    assert not without_gaps(np.array([[np.nan, np.inf, -np.inf]])).any()


def test_compression_keeps_sign_and_order() -> None:
    values = compress(np.array([[-10.0], [-1], [0], [1], [10]]))
    assert values.dtype == np.float32
    assert np.allclose(values, -values[::-1])
    assert (np.diff(values, axis=0) > 0).all()


def test_the_four_parts_are_disjoint_ordered_and_complete() -> None:
    rows = numbered(0, 1000)
    site = split_site(SiteName("a"), rows)
    parts = (site.bootstrap, site.threshold, site.stream, site.test)
    assert [len(part) for part in parts] == [200, 150, 450, 200]
    assert np.array_equal(np.concatenate(parts), compress(rows))


def test_repeated_flows_never_reach_two_parts() -> None:
    site, flows = SiteName("a"), np.repeat(numbered(0, 100), 2, axis=0)
    with pytest.raises(DataIntegrityError, match="share flows"):
        split_site(site, flows)


def test_a_site_with_too_few_unique_flows_is_dropped_and_logged() -> None:
    repeated = np.repeat(numbered(0, 199), 50, axis=0)
    prepared = assemble(traffic({"small": repeated, "large": numbered(0, 200)}, {}))
    assert [site.name for site in prepared.sites] == ["large"]
    assert flows_logged(LogEvent.SITE_DROPPED) == [199]


def test_a_dataset_without_usable_sites_is_rejected() -> None:
    source = traffic({"small": numbered(0, 10)}, {})
    with pytest.raises(DataIntegrityError, match="No site"):
        assemble(source)


def test_a_site_never_holds_more_than_the_configured_flows() -> None:
    most = study_config().datasets.most_benign_flows[Dataset.TON_IOT]
    site = assemble(traffic({"a": numbered(0, most + 500)}, {})).sites[0]
    parts = (site.bootstrap, site.threshold, site.stream, site.test)
    assert sum(len(part) for part in parts) == most
    assert np.array_equal(site.test[-1:], compress(numbered(most - 1, 1)))


def test_a_flow_of_a_known_family_never_appears_in_a_test_family() -> None:
    attacks = {NOVEL: pool(numbered(20, 60)), KNOWN: pool(numbered(0, 40))}
    prepared = assemble(traffic({"a": numbered(-500, 300)}, attacks))
    assert np.array_equal(prepared.attacks[KNOWN], compress(numbered(0, 40)))
    assert np.array_equal(prepared.attacks[NOVEL], compress(numbered(40, 40)))
    assert flows_logged(LogEvent.SHARED_FLOWS_DROPPED) == [20]


def test_rare_and_absent_families_leave_the_family_lists() -> None:
    attacks = {KNOWN: pool(numbered(0, 40)), NOVEL: pool(numbered(100, 19))}
    prepared = assemble(traffic({"a": numbered(-500, 300)}, attacks))
    assert prepared.known_families == (KNOWN,)
    assert not prepared.test_families
    assert not prepared.validation_families
    assert set(prepared.attacks) == {KNOWN}


def test_origins_follow_their_flows_through_deduplication() -> None:
    rows = np.concatenate([numbered(0, 30), numbered(10, 40)])
    origins = np.repeat(np.array(["a", "b"]), [30, 40])
    prepared = assemble(traffic({"a": numbered(-500, 300)}, {KNOWN: AttackPool(rows, origins)}))
    assert prepared.attack_origins[KNOWN].tolist() == ["a"] * 30 + ["b"] * 20
    assert len(prepared.attacks[KNOWN]) == 50


def test_test_flows_that_another_site_can_train_on_are_counted() -> None:
    rows = numbered(0, 200)
    prepared = assemble(traffic({"a": rows, "b": rows[::-1]}, {}))
    counts = flows_logged(LogEvent.TEST_FLOWS_SEEN_ELSEWHERE)
    assert counts == [len(site.test) for site in prepared.sites] == [40, 40]


def gotham(rows: Sequence[Row], device: str = "camera-1", most_benign: int = 1000) -> CaptureFlows:
    write_table(gotham_file(device), GOTHAM_COLUMNS, rows)
    return capture_flows(Capture(gotham_file(device), Dataset.GOTHAM, None, FlowCount(most_benign)))


def edge(rows: Sequence[Row], family: FamilyName | None = None) -> CaptureFlows:
    path: Path = edge_sensor_file("Distance")
    write_table(path, EDGE_COLUMNS, rows)
    return capture_flows(Capture(path, Dataset.EDGE_IIOT, family, FlowCount(1000)))


def value(found: CaptureFlows, dataset: Dataset, name: str) -> list[float]:
    column = flow_features(dataset).index(FeatureName(name))
    return [found.rows.item(row, column) for row in range(len(found.rows))]


def exchange() -> list[Row]:
    reply = {
        "ip.src": "10.0.0.2",
        "ip.dst": "10.0.0.1",
        "tcp.srcport": 80,
        "tcp.dstport": 5000,
    }
    return [
        gotham_packet(1, **{"frame.len": 100, "tcp.flags": "0x0002"}),
        gotham_packet(2, **{"frame.len": 60, "tcp.flags": "0x0012", "ip.ttl": 32, **reply}),
        gotham_packet(4, **{"frame.len": 200, "tcp.flags": "0x0018"}),
    ]


def test_both_directions_of_an_exchange_form_one_flow() -> None:
    found = gotham(exchange())
    expected = {
        "duration": 3,
        "packets": 3,
        "forward_packets": 2,
        "backward_packets": 1,
        "bytes": 360,
        "forward_bytes": 300,
        "backward_bytes": 60,
        "mean_size": 120,
        "size_deviation": np.std([100, 60, 200]),
        "smallest_packet": 60,
        "largest_packet": 200,
        "packet_ratio": 2 / 2,
        "byte_ratio": 300 / 61,
        "mean_gap": 1.5,
        "gap_deviation": 0.5,
        "longest_gap": 2,
        "syn_packets": 2,
        "ack_packets": 2,
        "fin_packets": 0,
        "rst_packets": 0,
        "psh_packets": 1,
        "urg_packets": 0,
        "mean_hop_limit": 160 / 3,
        "mean_receive_window": 100,
        "uses_tcp": 1,
        "uses_udp": 0,
    }
    for name, wanted in expected.items():
        assert value(found, Dataset.GOTHAM, name) == pytest.approx([wanted]), name


def test_packet_order_in_the_file_does_not_matter() -> None:
    forward = gotham(exchange(), "camera-1").rows
    assert np.array_equal(forward, gotham(exchange()[::-1], "camera-2").rows)


def test_addresses_are_paired_with_their_own_ports() -> None:
    crossed = {"tcp.srcport": 80, "tcp.dstport": 5000}
    found = gotham([gotham_packet(1), gotham_packet(2, **crossed)])
    assert found.observed.tolist() == [2]


def test_a_new_window_starts_a_new_flow() -> None:
    found = gotham([gotham_packet(9), gotham_packet(11), gotham_packet(12)])
    assert sorted(value(found, Dataset.GOTHAM, "packets")) == [1, 2]


def test_protocols_are_collected_over_the_whole_flow() -> None:
    stacks = ("eth:ethertype:ip:tcp", "eth:ethertype:ip:tcp:mqtt")
    found = gotham(
        [gotham_packet(place, **{"frame.protocols": text}) for place, text in enumerate(stacks)]
    )
    assert value(found, Dataset.GOTHAM, "uses_mqtt") == [1]
    assert value(found, Dataset.GOTHAM, "uses_dns") == [0]


def test_a_flow_takes_the_malicious_label_and_unlabelled_flows_disappear() -> None:
    other = {"ip.dst": "10.0.0.3"}
    found = gotham(
        [
            gotham_packet(1),
            gotham_packet(2, label="TCP Scan"),
            gotham_packet(3, **other),
            gotham_packet(4, label="Unknown", **other),
        ]
    )
    assert found.families.tolist() == ["TCP Scan"]


def test_the_label_and_the_identifiers_do_not_change_the_features() -> None:
    renamed = [
        {
            **row,
            "label": "TCP Scan",
            "eth.src": "02:42:52:d7:fa:00",
            "ip.checksum": "0xb19d",
            "ip.src": f"{row['ip.src']}".replace("10.0.0", "10.9.9"),
            "ip.dst": f"{row['ip.dst']}".replace("10.0.0", "10.9.9"),
        }
        for row in exchange()
    ]
    assert np.array_equal(gotham(exchange()).rows, gotham(renamed, "camera-2").rows)


def test_identical_flows_are_counted_but_kept_once() -> None:
    found = gotham([gotham_packet(10 * index) for index in range(7)])
    assert (found.observed.tolist(), found.unique.tolist()) == ([7], [1])
    counts = benign_counts([found, found])
    assert (counts.observed, counts.unique) == (14, 2)


def test_only_the_earliest_benign_flows_are_kept_and_all_are_counted() -> None:
    packets = [gotham_packet(10 * index, **{"frame.len": 60 + index}) for index in range(9)]
    found = gotham(packets, most_benign=4)
    assert value(found, Dataset.GOTHAM, "bytes") == [60, 61, 62, 63]
    assert found.unique.tolist() == [9]


def test_captures_of_one_site_are_merged_by_time() -> None:
    late = gotham([gotham_packet(50, **{"frame.len": 70})], "camera-1")
    early = gotham([gotham_packet(5, **{"frame.len": 90})], "camera-2")
    place = flow_features(Dataset.GOTHAM).index(FeatureName("bytes"))
    assert benign_flows([late, early])[:, place].tolist() == [90, 70]


def test_attack_flows_remember_their_site() -> None:
    first = gotham([gotham_packet(1, label="TCP Scan")], "camera-1")
    second = gotham([gotham_packet(1, label="TCP Scan"), gotham_packet(30)], "meter-1")
    sites = {SiteName("camera"): (first,), SiteName("meter"): (second,)}
    pool = family_flows(sites, FamilyName("TCP Scan"))
    assert pool.origins.tolist() == ["camera", "meter"]
    assert len(pool.rows) == 2


def test_a_capture_that_runs_past_midnight_stays_in_order() -> None:
    found = edge(
        [
            edge_packet(86398, **{"tcp.len": 1}),
            edge_packet(86405, **{"tcp.len": 2}),
            edge_packet(86425, **{"tcp.len": 3}),
        ]
    )
    assert value(found, Dataset.EDGE_IIOT, "bytes") == [1, 2, 3]
    assert (np.diff(found.started) > 0).all()


def test_small_disorder_in_an_edge_capture_is_not_a_new_day() -> None:
    found = edge([edge_packet(5.5), edge_packet(5.4), edge_packet(5.6)])
    assert value(found, Dataset.EDGE_IIOT, "duration") == pytest.approx([0.2])


def test_edge_datagrams_are_paired_by_conversation() -> None:
    ports = {"tcp.srcport": "0", "tcp.dstport": "0", "tcp.len": "0", "udp.stream": "7.0"}
    request = edge_packet(1, **ports, **{"udp.port": "5353.0"})
    addresses = {"ip.src_host": "192.168.0.128", "ip.dst_host": "192.168.0.101"}
    reply = edge_packet(2, **ports, **addresses, **{"udp.port": "53.0"})
    found = edge([request, reply])
    assert value(found, Dataset.EDGE_IIOT, "forward_packets") == [1]
    assert value(found, Dataset.EDGE_IIOT, "backward_packets") == [1]
    assert value(found, Dataset.EDGE_IIOT, "uses_udp") == [1]


def test_edge_address_resolution_uses_its_own_addresses() -> None:
    nothing = {"ip.src_host": "0", "ip.dst_host": "0", "tcp.srcport": "0", "tcp.dstport": "0"}
    addresses = {"arp.src.proto_ipv4": "192.168.0.1", "arp.dst.proto_ipv4": "192.168.0.2"}
    found = edge([edge_packet(1, **nothing, **addresses, **{"arp.opcode": "1.0"})])
    assert value(found, Dataset.EDGE_IIOT, "uses_arp") == [1]


def test_edge_packets_without_any_endpoint_or_time_are_ignored() -> None:
    nothing = {"ip.src_host": "0", "ip.dst_host": "0", "tcp.srcport": "0", "tcp.dstport": "0"}
    found = edge([edge_packet(1, **nothing), edge_packet(2, **{"frame.time": "192.168.0.128"})])
    assert not len(found.rows)
    assert not len(found.observed)


def test_every_flow_of_an_attack_capture_carries_its_family() -> None:
    assert edge([edge_packet(1)], FamilyName("XSS")).families.tolist() == ["XSS"]


def test_a_single_packet_flow_has_finite_measures() -> None:
    single = {measure: np.zeros(1) for measure in FlowMeasure}
    single[FlowMeasure.PACKETS] = single[FlowMeasure.FORWARD_PACKETS] = np.ones(1)
    assert np.isfinite(np.stack(list(describe_flows(single).values()))).all()


def test_no_identifier_is_a_feature() -> None:
    names = {*flow_features(Dataset.GOTHAM), *flow_features(Dataset.EDGE_IIOT)}
    banned = ("port", "address", "ip_", "eth", "checksum", "time", "stream", "label", "payload")
    assert not [name for name in names if any(word in name for word in banned)]
