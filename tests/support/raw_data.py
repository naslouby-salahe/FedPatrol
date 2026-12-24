import csv
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from fedpatrol.paths import raw_source
from fedpatrol.types import Dataset


def header(*lines: str) -> tuple[str, ...]:
    return tuple(",".join(lines).split(","))


GOTHAM_COLUMNS = header(
    "frame.time,frame.len,frame.protocols,eth.src,eth.dst,ip.dst,ip.src,ip.flags,ip.ttl,ip.proto",
    "ip.checksum,ip.tos,tcp.srcport,tcp.dstport,tcp.flags,tcp.window_size_value",
    "tcp.window_size_scalefactor,tcp.checksum,tcp.options,tcp.pdu.size",
    "udp.srcport,udp.dstport,label",
)
EDGE_COLUMNS = header(
    "frame.time,ip.src_host,ip.dst_host,arp.dst.proto_ipv4,arp.opcode,arp.src.proto_ipv4",
    "icmp.checksum,tcp.srcport,tcp.dstport,tcp.flags,tcp.len,udp.port,udp.stream",
    "dns.qry.name.len,mqtt.hdrflags,Attack_label,Attack_type",
)
HOST_COLUMNS = header(
    "src_ip,src_port,dst_ip,dst_port,proto,service,duration,src_bytes,dst_bytes,conn_state",
    "missed_bytes,src_pkts,src_ip_bytes,dst_pkts,dst_ip_bytes,dns_qclass,dns_qtype,dns_rcode",
    "http_trans_depth,http_request_body_len,http_response_body_len,http_status_code,label,type",
)
HOSTS = tuple(f"192.168.1.{number}" for number in range(10, 20))
SENSORS = ("Distance", "Modbus", "phValue")
DEVICES = ("camera-1", "camera-2", "meter-1")

type Row = Mapping[str, str | float]


def write_table(
    path: Path, columns: Sequence[str], rows: Iterable[Row], *, encoding: str = "utf-8"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def clock(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours % 24:02d}:{minutes:02d}:{rest:09.6f}000"


def gotham_packet(seconds: float, **changes: str | float) -> Row:
    return {
        "frame.time": f"Jan 14, 2025 {clock(seconds)} GMT",
        "frame.len": 60,
        "frame.protocols": "eth:ethertype:ip:tcp",
        "ip.src": "10.0.0.1",
        "ip.dst": "10.0.0.2",
        "ip.ttl": 64,
        "ip.proto": 6,
        "tcp.srcport": 5000,
        "tcp.dstport": 80,
        "tcp.flags": "0x0010",
        "tcp.window_size_value": 100,
        "label": "Benign",
        **changes,
    }


def edge_packet(seconds: float, **changes: str | float) -> Row:
    return {
        **dict.fromkeys(EDGE_COLUMNS, "0.0"),
        "frame.time": f" 2021 {clock(seconds)} ",
        "ip.src_host": "192.168.0.101",
        "ip.dst_host": "192.168.0.128",
        "tcp.srcport": "5000.0",
        "tcp.dstport": "1883.0",
        "tcp.flags": "0x00000010",
        "tcp.len": "10.0",
        **changes,
    }


def gotham_file(device: str) -> Path:
    return raw_source(Dataset.GOTHAM) / f"{device}.csv"


def edge_sensor_file(sensor: str) -> Path:
    return raw_source(Dataset.EDGE_IIOT) / "Normal traffic" / sensor / f"{sensor}.csv"


def edge_attack_file(family: str) -> Path:
    return raw_source(Dataset.EDGE_IIOT) / "Attack traffic" / f"{family}_attack.csv"


def write_gotham(families: Sequence[str], flows: int = 210) -> None:
    for device in DEVICES:
        count = 30 if device == "camera-2" else flows
        write_table(
            gotham_file(device),
            GOTHAM_COLUMNS,
            [gotham_packet(10 * index, **{"frame.len": 100 + index}) for index in range(count)],
        )
    attacks = [
        gotham_packet(
            300 * place + 10 * index, **{"frame.len": 9000 + 100 * place + index, "label": family}
        )
        for place, family in enumerate(families)
        for index in range(25)
    ]
    benign = [gotham_packet(10 * index, **{"frame.len": 100 + index}) for index in range(flows)]
    moved = [{**row, "ip.src": "10.0.0.9"} for row in attacks]
    write_table(gotham_file("camera-1"), GOTHAM_COLUMNS, [*benign, *moved])


def write_edge(families: Sequence[str], flows: int = 210) -> None:
    for sensor in SENSORS:
        rows = [edge_packet(10 * index, **{"tcp.len": 1 + index}) for index in range(flows)]
        if sensor == "Modbus":
            rows = [{**row, "frame.time": "192.168.0.128"} for row in rows]
        write_table(edge_sensor_file(sensor), EDGE_COLUMNS, rows)
    for place, family in enumerate(families):
        rows = [
            edge_packet(10 * index, **{"tcp.len": 5000 + 100 * place + index})
            for index in range(25)
        ]
        write_table(edge_attack_file(family), EDGE_COLUMNS, rows)


def write_nbaiot(devices: Mapping[str, Sequence[str]], flows: int = 210) -> None:
    columns = ["MI_dir_L5_weight", "MI_dir_L5_mean"]
    folder = raw_source(Dataset.NBAIOT)
    for device, families in devices.items():
        rows = [{columns[0]: index, columns[1]: 60} for index in range(flows)]
        write_table(folder / device / "benign_traffic.csv", columns, rows)
        for place, family in enumerate(families):
            botnet, _, name = family.partition("_")
            rows = [{columns[0]: 1e6 * (place + 1) + index, columns[1]: 74} for index in range(30)]
            write_table(folder / device / f"{botnet}_attacks" / f"{name}.csv", columns, rows)
    write_table(folder / "demonstrate_structure.csv", columns, [])


def host_flow(host: str, size: float, **changes: str | float) -> Row:
    return {
        **dict.fromkeys(HOST_COLUMNS, 0),
        "src_ip": host,
        "proto": "tcp",
        "service": "-",
        "conn_state": "SF",
        "src_bytes": size,
        "type": "normal",
        **changes,
    }


def write_hosts(rows: Iterable[Row]) -> None:
    path = raw_source(Dataset.TON_IOT)
    if path.is_dir():
        shutil.rmtree(path)
    write_table(path, HOST_COLUMNS, rows, encoding="utf-8-sig")


def every_host_flow(families: Sequence[str]) -> list[Row]:
    attacks = [
        host_flow(HOSTS[0], 1e6 * (place + 1) + index, label=1, type=family)
        for place, family in enumerate(families)
        for index in range(30)
    ]
    benign = [
        host_flow(host, 1000 * place + index)
        for place, host in enumerate(HOSTS)
        for index in range(205 + place)
    ]
    return [*attacks, *benign]
