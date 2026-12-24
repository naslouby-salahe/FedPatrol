from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fedpatrol.config import NetworkFlowSettings, runtime_settings, study_config
from fedpatrol.datasets.sites import AttackPool
from fedpatrol.paths import query_spill_directory
from fedpatrol.runtime.logs import step
from fedpatrol.runtime.reuse import reuse_arrays
from fedpatrol.runtime.storage import file_digest
from fedpatrol.types import (
    ArrayName,
    ByteCount,
    CachedStage,
    CaptureField,
    Dataset,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    FileDigest,
    FileMoment,
    FileName,
    FlowCount,
    FlowCounts,
    FlowMeasure,
    FrozenRecord,
    LabelTexts,
    MeasureVector,
    MomentVector,
    SiteName,
    StoredArray,
    TrafficLabel,
    Unit,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


@dataclass(frozen=True, slots=True)
class Capture:
    path: Path
    dataset: Dataset
    family: FamilyName | None
    most_benign: FlowCount


@dataclass(frozen=True, slots=True)
class CaptureFlows:
    rows: FeatureMatrix
    started: MomentVector
    families: LabelTexts
    counted_families: LabelTexts
    observed: FlowCounts
    unique: FlowCounts


@dataclass(frozen=True, slots=True)
class BenignCounts:
    observed: FlowCount
    unique: FlowCount


class SourceStamp(FrozenRecord):
    name: FileName
    size: ByteCount
    modified: FileMoment


class CaptureInputs(FrozenRecord):
    source: SourceStamp
    dataset: Dataset
    family: FamilyName | None
    most_benign: FlowCount
    settings: NetworkFlowSettings
    code: FileDigest


def source_stamp(path: Path) -> SourceStamp:
    status = path.stat()
    return SourceStamp(
        name=FileName(path.as_posix()),
        size=ByteCount(status.st_size),
        modified=FileMoment(status.st_mtime_ns),
    )


def flow_features(dataset: Dataset) -> tuple[FeatureName, ...]:
    settings = study_config().datasets.network_flows[dataset]
    protocols = tuple(FeatureName(f"uses_{protocol}") for protocol in settings.protocols)
    return (*(FeatureName(measure) for measure in settings.features), *protocols)


def _read_gotham_packets(db: DuckDBPyConnection) -> None:
    db.execute("""
        create temp view fields as
        select
            epoch_us(try_strptime("frame.time", '%b %d, %Y %H:%M:%S.%n GMT')) as moment,
            concat_ws(' ', "ip.src",
                try_cast(coalesce("tcp.srcport", "udp.srcport") as double)::integer) as sender,
            concat_ws(' ', "ip.dst",
                try_cast(coalesce("tcp.dstport", "udp.dstport") as double)::integer) as receiver,
            "ip.proto" as transport,
            coalesce(try_cast("frame.len" as double), 0)::bigint as size,
            coalesce(try_cast("ip.ttl" as double), 0)::bigint as hop_limit,
            coalesce(try_cast("tcp.window_size_value" as double), 0)::bigint as receive_window,
            coalesce(try_cast("tcp.flags" as integer), 0) as flags,
            string_split("frame.protocols", ':') as seen_protocols,
            nullif(label, 'Benign') as family,
            label = 'Unknown' as is_unlabelled
        from read_csv(getvariable('source'), all_varchar = true, header = true, quote = '"')
        where "ip.src" is not null
    """)
    db.execute("""
        create temp view packets as
        select *, concat_ws(' | ',
            least(sender, receiver), greatest(sender, receiver), transport) as conversation
        from fields
        where moment is not null
    """)


def _restore_edge_packet_times(db: DuckDBPyConnection) -> None:
    db.execute("""
        create temp view numbered as
        select
            row_number() over () as position,
            epoch_us(try_strptime(trim("frame.time"), '%Y %H:%M:%S.%n')) as clock,
            *
        from read_csv(getvariable('source'), all_varchar = true, header = true, quote = '"')
    """)
    db.execute("""
        create temp view stepped as
        select *, coalesce(
            clock < lag(clock) over (order by position) - getvariable('midnight_jump'), false
        ) as crosses_midnight
        from numbered
        where clock is not null
    """)
    db.execute("""
        create temp view timed as
        select *, (clock + epoch_us(interval 1 day) * sum(crosses_midnight::bigint) over (
            order by position rows between unbounded preceding and current row
        ))::bigint as moment
        from stepped
    """)


def _read_edge_packets(db: DuckDBPyConnection) -> None:
    _restore_edge_packet_times(db)
    db.execute("""
        create temp macro has_content(field) as
        coalesce(field, '0') not in ('', '0', '0.0', '0x00000000')
    """)
    db.execute("""
        create temp view fields as
        select
            moment,
            if(has_content("ip.src_host"), "ip.src_host", "arp.src.proto_ipv4") as source,
            if(has_content("ip.dst_host"), "ip.dst_host", "arp.dst.proto_ipv4") as target,
            has_content("tcp.srcport") as is_tcp,
            has_content("udp.port") as is_udp,
            concat_ws(' ', source, try_cast("tcp.srcport" as double)::integer) as tcp_sender,
            concat_ws(' ', target, try_cast("tcp.dstport" as double)::integer) as tcp_receiver,
            concat_ws(' ', source, try_cast("udp.port" as double)::integer) as udp_sender,
            "udp.stream" as udp_conversation,
            coalesce(try_cast("tcp.len" as double), 0)::bigint as size,
            coalesce(try_cast("tcp.flags" as integer), 0) as flags,
            list_filter([
                if(is_tcp, 'tcp', null),
                if(is_udp, 'udp', null),
                if(has_content("icmp.checksum"), 'icmp', null),
                if(has_content("arp.opcode"), 'arp', null),
                if(has_content("dns.qry.name.len"), 'dns', null),
                if(has_content("mqtt.hdrflags"), 'mqtt', null)
            ], lambda name: name is not null) as seen_protocols
        from timed
    """)
    db.execute("""
        create temp view packets as
        select
            moment, size, flags, seen_protocols,
            0::bigint as hop_limit,
            0::bigint as receive_window,
            getvariable('family')::varchar as family,
            false as is_unlabelled,
            case when is_tcp then tcp_sender when is_udp then udp_sender else source end as sender,
            case
                when is_tcp then concat_ws(' | ',
                    least(tcp_sender, tcp_receiver), greatest(tcp_sender, tcp_receiver), 'tcp')
                when is_udp then concat_ws(' | ',
                    least(source, target), greatest(source, target), udp_conversation, 'udp')
                else concat_ws(' | ',
                    least(source, target), greatest(source, target), seen_protocols[1])
            end as conversation
        from fields
        where has_content(source) or is_tcp or is_udp
    """)


def _order_packets(db: DuckDBPyConnection) -> None:
    db.execute("""
        create temp view ordered as
        select
            * exclude (seen_protocols),
            coalesce(list_sum(list_transform(
                getvariable('protocols'),
                lambda name, place: if(list_contains(seen_protocols, name), 1 << (place - 1), 0)
            )), 0)::bigint as protocol_bits,
            divide(moment, getvariable('window_length')) as time_window,
            moment - lag(moment) over exchange as gap,
            sender = first_value(sender) over exchange as is_forward
        from packets
        window exchange as (
            partition by conversation, divide(moment, getvariable('window_length'))
            order by moment, sender
            rows between unbounded preceding and current row
        )
    """)


def _total_packets(db: DuckDBPyConnection) -> None:
    db.execute("""
        create temp view totals as
        select
            conversation,
            coalesce(mode(family) filter (where family is not null), 'benign') as family,
            min(moment) as started,
            max(moment) - min(moment) as span,
            count(*) as packets,
            count(*) filter (where is_forward) as forward_packets,
            sum(size) as bytes,
            coalesce(sum(size) filter (where is_forward), 0) as forward_bytes,
            sum(size * size) as squared_bytes,
            min(size) as smallest_packet,
            max(size) as largest_packet,
            coalesce(sum(gap * gap::hugeint), 0) as squared_gaps,
            coalesce(max(gap), 0) as widest_gap,
            count(*) filter (where flags & 1 > 0) as fin_packets,
            count(*) filter (where flags & 2 > 0) as syn_packets,
            count(*) filter (where flags & 4 > 0) as rst_packets,
            count(*) filter (where flags & 8 > 0) as psh_packets,
            count(*) filter (where flags & 16 > 0) as ack_packets,
            count(*) filter (where flags & 32 > 0) as urg_packets,
            sum(hop_limit) as hop_limits,
            sum(receive_window) as receive_windows,
            bit_or(protocol_bits) as protocol_bits
        from ordered
        group by conversation, time_window
        having not bool_or(is_unlabelled)
    """)
    db.execute("""
        create temp table flows as
        select
            * exclude (squared_bytes, squared_gaps),
            packets * squared_bytes - bytes * bytes as size_dispersion,
            greatest((packets - 1) * squared_gaps - span::hugeint * span, 0) as gap_dispersion
        from totals
    """)


@step
def build_flows(db: DuckDBPyConnection, capture: Capture) -> None:
    settings = study_config().datasets.network_flows[capture.dataset]
    db.execute("set variable source = ?", [capture.path.as_posix()])
    db.execute("set variable family = ?", [capture.family])
    db.execute("set variable protocols = ?", [list(settings.protocols)])
    db.execute(
        "set variable window_length = epoch_us(to_seconds(?::double))", [settings.window_seconds]
    )
    db.execute(
        "set variable midnight_jump = epoch_us(to_seconds(?::double))",
        [settings.midnight_jump_seconds],
    )
    if capture.dataset is Dataset.GOTHAM:
        _read_gotham_packets(db)
    else:
        _read_edge_packets(db)
    _order_packets(db)
    _total_packets(db)


def describe_flows(
    totals: Mapping[FlowMeasure, MeasureVector],
) -> Mapping[FlowMeasure, MeasureVector]:
    packets = totals[FlowMeasure.PACKETS]
    forward_packets = totals[FlowMeasure.FORWARD_PACKETS]
    size = totals[FlowMeasure.BYTES]
    forward_size = totals[FlowMeasure.FORWARD_BYTES]
    gaps = np.maximum(packets - 1, 1)
    second = Unit.MICROSECONDS_PER_SECOND
    return {
        **totals,
        FlowMeasure.DURATION: totals[FlowMeasure.SPAN] / second,
        FlowMeasure.BACKWARD_PACKETS: packets - forward_packets,
        FlowMeasure.BACKWARD_BYTES: size - forward_size,
        FlowMeasure.MEAN_SIZE: size / packets,
        FlowMeasure.SIZE_DEVIATION: np.sqrt(totals[FlowMeasure.SIZE_DISPERSION]) / packets,
        FlowMeasure.PACKET_RATIO: forward_packets / (packets - forward_packets + 1),
        FlowMeasure.BYTE_RATIO: forward_size / (size - forward_size + 1),
        FlowMeasure.MEAN_GAP: totals[FlowMeasure.SPAN] / gaps / second,
        FlowMeasure.GAP_DEVIATION: np.sqrt(totals[FlowMeasure.GAP_DISPERSION]) / gaps / second,
        FlowMeasure.LONGEST_GAP: totals[FlowMeasure.WIDEST_GAP] / second,
        FlowMeasure.MEAN_HOP_LIMIT: totals[FlowMeasure.HOP_LIMITS] / packets,
        FlowMeasure.MEAN_RECEIVE_WINDOW: totals[FlowMeasure.RECEIVE_WINDOWS] / packets,
    }


def _keep_unique_flows(db: DuckDBPyConnection, capture: Capture) -> None:
    settings = study_config().datasets.network_flows[capture.dataset]
    db.execute("set variable most_benign = ?", [capture.most_benign])
    db.execute("set variable most_attacks = ?", [settings.most_attacks_per_capture])
    db.execute("""
        create temp table unique_flows as
        select
            * exclude (conversation, started),
            count(*) as copies,
            min(started) as first_started,
            arg_min(conversation, (started, conversation)) as first_conversation
        from flows
        group by all
    """)
    db.execute("""
        create temp table kept_flows as
        select * from unique_flows
        qualify row_number() over (
            partition by family order by first_started, first_conversation
        ) <= if(family = 'benign', getvariable('most_benign'), getvariable('most_attacks'))
        order by first_started, first_conversation
    """)


def _collect(db: DuckDBPyConnection, dataset: Dataset) -> CaptureFlows:
    settings = study_config().datasets.network_flows[dataset]
    kept = db.table("kept_flows").fetchnumpy()
    counts = db.sql("""
        select family, sum(copies)::bigint as observed, count(*) as distinct_flows
        from unique_flows group by family order by family
    """).fetchnumpy()
    totals = {
        measure: np.asarray(kept[measure], dtype=np.float64)
        for measure in FlowMeasure
        if measure in kept
    }
    described = describe_flows(totals)
    bits = np.asarray(kept[CaptureField.PROTOCOL_BITS], dtype=np.int64)
    used = (bits[:, None] >> np.arange(len(settings.protocols))) & 1
    measured = [described[measure] for measure in settings.features]
    return CaptureFlows(
        rows=np.column_stack([*measured, used]).astype(np.float64),
        started=np.asarray(kept[CaptureField.FIRST_STARTED], dtype=np.int64),
        families=np.asarray(kept[CaptureField.FAMILY], dtype=np.str_),
        counted_families=np.asarray(counts[CaptureField.FAMILY], dtype=np.str_),
        observed=np.asarray(counts[CaptureField.OBSERVED], dtype=np.int64),
        unique=np.asarray(counts[CaptureField.DISTINCT_FLOWS], dtype=np.int64),
    )


@step
def _measure_capture(capture: Capture) -> Mapping[ArrayName, StoredArray]:
    import duckdb

    settings = runtime_settings()
    spill = query_spill_directory()
    spill.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute("set threads = ?", [settings.query_threads])
        db.execute("set memory_limit = ?", [f"{settings.query_memory_gib}GiB"])
        db.execute("set temp_directory = ?", [spill.as_posix()])
        build_flows(db, capture)
        _keep_unique_flows(db, capture)
        found = _collect(db, capture.dataset)
    return {
        ArrayName(CaptureField.ROWS): found.rows,
        ArrayName(CaptureField.FIRST_STARTED): found.started,
        ArrayName(CaptureField.FAMILY): found.families,
        ArrayName(CaptureField.COUNTED_FAMILY): found.counted_families,
        ArrayName(CaptureField.OBSERVED): found.observed,
        ArrayName(CaptureField.DISTINCT_FLOWS): found.unique,
    }


@step
def capture_flows(capture: Capture) -> CaptureFlows:
    inputs = CaptureInputs(
        source=source_stamp(capture.path),
        dataset=capture.dataset,
        family=capture.family,
        most_benign=capture.most_benign,
        settings=study_config().datasets.network_flows[capture.dataset],
        code=file_digest(Path(__file__)),
    )
    stored = reuse_arrays(CachedStage.CAPTURES, inputs, lambda: _measure_capture(capture))
    return CaptureFlows(
        rows=np.asarray(stored[ArrayName(CaptureField.ROWS)], dtype=np.float64),
        started=np.asarray(stored[ArrayName(CaptureField.FIRST_STARTED)], dtype=np.int64),
        families=np.asarray(stored[ArrayName(CaptureField.FAMILY)], dtype=np.str_),
        counted_families=np.asarray(stored[ArrayName(CaptureField.COUNTED_FAMILY)], dtype=np.str_),
        observed=np.asarray(stored[ArrayName(CaptureField.OBSERVED)], dtype=np.int64),
        unique=np.asarray(stored[ArrayName(CaptureField.DISTINCT_FLOWS)], dtype=np.int64),
    )


def benign_flows(captures: Sequence[CaptureFlows]) -> FeatureMatrix:
    started = np.concatenate([found.started for found in captures])
    labels = np.concatenate([found.families for found in captures])
    rows = np.concatenate([found.rows for found in captures])
    order = np.argsort(started, kind="stable")
    return rows[order][np.char.equal(labels[order], TrafficLabel.BENIGN)]


def family_flows(
    sites: Mapping[SiteName, Sequence[CaptureFlows]], family: FamilyName
) -> AttackPool:
    rows = [
        found.rows[np.char.equal(found.families, family)]
        for captures in sites.values()
        for found in captures
    ]
    owners = [name for name, captures in sites.items() for _ in captures]
    return AttackPool(
        rows=np.concatenate(rows),
        origins=np.repeat(np.array(owners, dtype=np.str_), [len(part) for part in rows]),
    )


def benign_counts(captures: Sequence[CaptureFlows]) -> BenignCounts:
    labels = np.concatenate([found.counted_families for found in captures])
    is_benign = np.char.equal(labels, TrafficLabel.BENIGN)
    observed = np.concatenate([found.observed for found in captures])[is_benign]
    unique = np.concatenate([found.unique for found in captures])[is_benign]
    return BenignCounts(
        observed=FlowCount(observed.sum().item()), unique=FlowCount(unique.sum().item())
    )
