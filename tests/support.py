import csv
import json
import re
import shutil
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from functools import cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Protocol,
)

import numpy as np
import yaml

from fedpatrol.config import (
    runtime_config_path,
    runtime_settings,
    study_config,
    study_config_path,
)
from fedpatrol.datasets.flows import (
    PreparedDataset,
    SiteFlows,
)
from fedpatrol.datasets.prepare import PreparedManifest
from fedpatrol.evaluation import (
    DetectionQuality,
    InspectionQuality,
    RoundEvidence,
    RunCondition,
    RunOutcome,
    Scenario,
    StudyPlan,
    Treatment,
)
from fedpatrol.experiment.gates import FamilyCoherence, GateReport, SiteDifferences, bound_gates
from fedpatrol.experiment.studies import StudyChoice, StudyRecord, plan_study, study_manifests
from fedpatrol.federation.rounds import (
    FederatedRun,
    complete_rounds,
)
from fedpatrol.federation.setup import (
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    set_up_federation,
    standard_options,
)
from fedpatrol.learning import (
    FlowScores,
    TrainingJob,
    TrainingPlan,
    Verdicts,
    initial_weights,
    score_batch,
    train_batch,
)
from fedpatrol.paths import (
    experiment_source_files,
    gate_report_path,
    prepared_manifest_path,
    publication_file,
    raw_source,
    run_log_directory,
    study_report_path,
)
from fedpatrol.runtime.execution import (
    experiment_fingerprint,
    sources_fingerprint,
    write_record,
)
from fedpatrol.types import (
    Attack,
    ComparisonRule,
    Dataset,
    DividendRatio,
    EpochCount,
    FamilyName,
    FamilySplit,
    FeatureCount,
    FeatureName,
    FileDigest,
    FlowCount,
    FlowMatrix,
    ItemCount,
    Kibibytes,
    LearningRate,
    LogEvent,
    Method,
    MissedShareEstimate,
    ModelBatch,
    ModelWeights,
    PaperFile,
    Proximity,
    RoundDelay,
    RoundIndex,
    Seed,
    Setting,
    Share,
    SiteName,
    Study,
    StudyName,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Sequential


REPOSITORY_PUBLICATION = Path(__file__).parents[1] / "configs" / "publication"
REPOSITORY_STUDY = (Path(__file__).parents[1] / "configs" / "study.yaml").read_text("utf-8")


def runtime_text(changes: Mapping[str, float | str] | None = None) -> str:
    settings = {
        "report_every_seconds": 3600,
        "calls_logged_in_full": 20,
        "kept_run_logs": 100,
        "workers": 2,
        "worker_memory_gib": 1,
        "models_per_batch": 4,
        "query_threads": 1,
        "query_memory_gib": 1,
    }
    return yaml.safe_dump({**settings, **(changes or {})}, sort_keys=False)


RUNTIME = runtime_text()


def reload_configuration() -> None:
    runtime_settings.cache_clear()
    study_config.cache_clear()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    reload_configuration()


def write_runtime_config(text: str = RUNTIME) -> None:
    _write(runtime_config_path(), text)


def write_study_config(text: str = REPOSITORY_STUDY) -> None:
    _write(study_config_path(), text)


def write_publication_config() -> None:
    for item in PaperFile:
        target = publication_file(item)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY_PUBLICATION / item, target)


def write_study_record(study: Study, outcomes: tuple[RunOutcome, ...]) -> None:
    choice = StudyChoice(seed=None, dataset=None, attack=None, families=FamilySplit.VALIDATION)
    plan = plan_study(study, choice)
    record = StudyRecord(
        study=study,
        plan=plan,
        outcomes=outcomes,
        manifests=study_manifests(outcomes),
        study_config=experiment_fingerprint(),
        code=sources_fingerprint(experiment_source_files()),
    )
    write_record(study_report_path(FamilySplit.VALIDATION, study), record)


def write_prepared_and_gates() -> None:
    for dataset in Dataset:
        manifest = PreparedManifest(
            inputs=FileDigest("in"),
            arrays=FileDigest("arr"),
            features=(FeatureName("f1"), FeatureName("f2")),
            sites=(SiteName("s1"), SiteName("s2")),
            families=(FamilyName("k1"), FamilyName("v1"), FamilyName("t1")),
            traced_families=(),
            known_families=(FamilyName("k1"),),
            validation_families=(FamilyName("v1"),),
            test_families=(FamilyName("t1"),),
            duplicate_share=Share(0.1),
        )
        write_record(prepared_manifest_path(dataset), manifest)
    reports = bound_gates(
        reports=tuple(
            GateReport(
                dataset=dataset,
                leaks=(),
                differences=SiteDifferences(
                    mean_profile_distance=Share(0.5),
                    dividend=DividendRatio(1.2),
                    largest_possible_dividend=DividendRatio(1.5),
                    resampled_lower=DividendRatio(1.1),
                    resampled_upper=DividendRatio(1.3),
                ),
                coherence=(
                    FamilyCoherence(
                        family=FamilyName("k1"),
                        sites_compared=ItemCount(2),
                        core_share=Share(0.2),
                        likeness_across_sites=Share(0.8),
                    ),
                ),
            )
            for dataset in Dataset
        ),
    )
    write_record(gate_report_path(), reports)


def populate_all_studies(*, first_scenario_only: bool = False) -> None:
    text = REPOSITORY_STUDY.replace("resamples: 10000", "resamples: 2").replace(
        "development_seeds: [31, 32, 33, 34, 35, 36, 37, 38, 39, 40]",
        "development_seeds: [31, 32]",
    )
    write_study_config(text)
    write_prepared_and_gates()
    for study in Study:
        choice = StudyChoice(seed=None, dataset=None, attack=None, families=FamilySplit.VALIDATION)
        plan = plan_study(study, choice)
        scenarios = plan.scenarios[:1] if first_scenario_only else plan.scenarios
        base_outcomes = {
            (treatment, seed): run_outcome(treatment.method, seed)
            for treatment in plan.treatments
            for seed in plan.seeds
        }
        outcomes = tuple(
            RunOutcome(
                dataset=scenario.dataset,
                method=treatment.method,
                attack=scenario.attack,
                condition=treatment.condition,
                families=FamilySplit.VALIDATION,
                seed=seed,
                detection=base_outcomes[(treatment, seed)].detection.model_copy(
                    update={
                        "evader_detection": Share(0.75) if scenario.attack.is_evading else None,
                        "attacked_site_detection": Share(0.8),
                        "unexposed_peer_detection": Share(0.6),
                    }
                ),
                inspection=base_outcomes[(treatment, seed)].inspection,
            )
            for scenario in scenarios
            for treatment in plan.treatments
            for seed in plan.seeds
        )
        write_study_record(study, outcomes)


def create_raw_sources() -> None:
    for dataset in Dataset:
        raw_source(dataset).mkdir(parents=True)


def logged(event: LogEvent) -> list[dict[str, str]]:
    log = max(run_log_directory().glob("*.jsonl"))
    records: list[dict[str, str]] = [
        json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
    ]
    return [record for record in records if record["event"] == event]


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


FEATURES = FeatureCount(6)


WITHOUT_DROPOUT = REPOSITORY_STUDY.replace("dropout: 0.1", "dropout: 0")


class Optimizer(Protocol):
    def step(self) -> None: ...


def labelled_flows(count: int, seed: int) -> Verdicts:
    generator = np.random.default_rng(seed)
    flows = generator.normal(size=(count, FEATURES)).astype(np.float32)
    return Verdicts(flows, flows[:, 0] > 0.5, generator.uniform(0.05, 1, count))


def fresh_model(seed: int = 0) -> ModelWeights:
    return initial_weights(FEATURES, Seed(seed))


def fresh_models(count: int) -> ModelBatch:
    return np.stack([fresh_model(seed) for seed in range(count)])


def reference_network(weights: ModelWeights | None = None) -> "Sequential":
    import torch
    from torch import nn

    network = nn.Sequential(
        nn.Linear(FEATURES, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 32),
        nn.LayerNorm(32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    if weights is not None:
        nn.utils.vector_to_parameters(torch.tensor(weights), network.parameters())
    return network


def training_plan(
    epochs: int = 2, rate: float = 1e-3, proximity: float = 0, inclusion_power: float = 0
) -> TrainingPlan:
    return TrainingPlan(
        epochs=EpochCount(epochs),
        learning_rate=LearningRate(rate),
        proximity=Proximity(proximity),
        inclusion_power=Share(inclusion_power),
    )


def forward(network: "Callable[[Tensor], Tensor]", flows: "Tensor") -> "Tensor":
    return network(flows)


def advance(optimizer: Optimizer) -> None:
    optimizer.step()


def train_alone(
    weights: ModelWeights, verdicts: Verdicts, plan: TrainingPlan, seed: Seed
) -> ModelWeights:
    return train_batch(weights[np.newaxis], [TrainingJob(verdicts, seed)], plan).reshape(-1)


def score_flows(weights: ModelWeights, flows: FlowMatrix) -> FlowScores:
    return score_batch(weights[np.newaxis], [flows])[0]


LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, concentration=None, site_count=None)


SITES = 4


def shorten_study(rounds: int = 7, window_flows: int = 80) -> None:
    text = re.sub(r"(?m)^  rounds: \d+$", f"  rounds: {rounds}", REPOSITORY_STUDY)
    text = re.sub(r"(?m)^    window_flows: \d+$", f"    window_flows: {window_flows}", text)
    text = text.replace("    epochs: 4\n", "    epochs: 1\n")
    write_study_config(text.replace("    proximal_epochs: 3\n", "    proximal_epochs: 1\n"))


def small_dataset(seed: int = 0) -> PreparedDataset:
    generator = np.random.default_rng(seed)

    def flows(count: int, centre: float, spread: float = 1) -> FlowMatrix:
        place = centre * np.resize([1, -1, 0.5], FEATURES)
        return generator.normal(place, spread, (count, FEATURES)).astype(np.float32)

    sites = tuple(
        SiteFlows(
            name=SiteName(f"site-{index}"),
            bootstrap=flows(60, 0.3 * index),
            threshold=flows(50, 0.3 * index),
            stream=flows(120, 0.3 * index),
            test=flows(60, 0.3 * index),
        )
        for index in range(SITES)
    )
    roles = study_config().datasets.families[Dataset.TON_IOT]
    families = (*roles.known, *roles.validation, *roles.test)
    attacks = {family: flows(60, 1.5 + 0.4 * rank, 0.7) for rank, family in enumerate(families)}
    return PreparedDataset(
        dataset=Dataset.TON_IOT,
        features=tuple(FeatureName(f"feature-{index}") for index in range(FEATURES)),
        sites=sites,
        attacks=attacks,
        known_families=roles.known,
        validation_families=roles.validation,
        test_families=roles.test,
        attack_origins={
            FamilyName(family): np.resize(np.array(["a", "b"]), len(rows))
            for family, rows in attacks.items()
        },
        duplicate_share=Share(0),
    )


@cache
def small_setup(families: FamilySplit = FamilySplit.VALIDATION, seed: int = 1) -> FederationSetup:
    return set_up_federation(small_dataset(), LAYOUT, Seed(seed), families)


def rows_of(*parts: FlowMatrix) -> set[bytes]:
    return {part[[row]].tobytes() for part in parts for row in range(len(part))}


def run_options(**changes: object) -> RunOptions:
    return RunOptions.model_validate({**dict(standard_options()), **changes})


def run_request(
    method: Method = Method.FEDPATROL,
    attack: Attack = Attack.CAMOUFLAGE,
    options: RunOptions | None = None,
    seed: int = 1,
) -> RunRequest:
    return RunRequest(
        layout=LAYOUT,
        method=method,
        attack=attack,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        options=options or standard_options(),
    )


def finished_run(request: RunRequest, setup: FederationSetup) -> FederatedRun:
    run = FederatedRun(request, setup)
    complete_rounds([run])
    return run


UNCHANGED = RunCondition(setting=Setting.UNCHANGED, level=None)


COMPARED = (Method.FEDPATROL, Method.LOCAL_PATROL, Method.RANDOM_PATROL)


TON_CAMOUFLAGE = Scenario(dataset=Dataset.TON_IOT, attack=Attack.CAMOUFLAGE)


def unchanged(method: Method) -> Treatment:
    return Treatment(method=method, condition=UNCHANGED)


def run_outcome(
    method: Method, seed: int, missed: float = 0.1, detected: float = 0.8
) -> RunOutcome:
    detection = DetectionQuality(
        families=(),
        false_positive_rate=Share(0.05),
        fixed_false_positive_rate=Share(0.05),
        fixed_novel_detection=Share(detected),
        strict_false_positive_rate=Share(0.01),
        novel_detection=Share(detected),
        strict_novel_detection=Share(0.6),
        matched_detection=Share(0.81),
        strict_matched_detection=Share(0.61),
        weakest_family_detection=Share(0.4),
        ranking_quality=Share(0.95),
        precision_quality=Share(0.9),
        known_detection=Share(0.99),
        evader_detection=None,
        pooled_matched_detection=Share(0.82),
        attacked_site_detection=Share(0.83),
        unexposed_peer_detection=Share(0.79),
    )
    inspection = InspectionQuality(
        audits=(),
        rounds=(
            RoundEvidence(
                index=RoundIndex(0),
                novel=FlowCount(500),
                missed=FlowCount(12),
                inspected_novel=FlowCount(10),
                inspected=FlowCount(20),
                quota=FlowCount(20),
                eligible=FlowCount(400),
                unsupported=FlowCount(0),
                absent=FlowCount(0),
                extra_alerts=FlowCount(0),
                extra_false_positives=FlowCount(0),
                extra_novel_caught=FlowCount(0),
                swapped_alerts=FlowCount(0),
                promoted_false_positives=FlowCount(0),
                displaced_false_positives=FlowCount(0),
                promoted_novel_caught=FlowCount(0),
                displaced_novel_caught=FlowCount(0),
            ),
        ),
        novel_flows=FlowCount(500),
        missed_malware=Share(missed),
        horizon_missed_malware=Share(missed),
        stream_false_positive_rate=Share(0.05),
        inspected_malware=Share(0.3),
        discovery_delay=RoundDelay(1.5),
        undiscovered_families=Share(0),
        mean_inspected_share=Share(0.049),
        mean_budget_violation=Share(0),
        largest_budget_violation=Share(0),
        fpr_audit_error=Share(0.004),
        projected_fpr_audit_error=Share(0.004),
        assisted_fpr_audit_error=Share(0.004),
        quiet_audit_error=MissedShareEstimate(0.001),
        coordination_kibibytes=Kibibytes(10.25),
        model_kibibytes=Kibibytes(80),
    )
    return RunOutcome(
        dataset=Dataset.TON_IOT,
        method=method,
        attack=Attack.CAMOUFLAGE,
        condition=UNCHANGED,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        detection=detection,
        inspection=inspection,
    )


def uninspected(method: Method, seed: int) -> RunOutcome:
    return run_outcome(method, seed).model_copy(update={"inspection": None})


def small_plan(*methods: Method, seeds: tuple[int, ...] = (1, 2, 3)) -> StudyPlan:
    return StudyPlan(
        name=StudyName("detection"),
        datasets=(Dataset.TON_IOT,),
        attacks=(Attack.CAMOUFLAGE,),
        conditions=(UNCHANGED,),
        methods=methods or COMPARED,
        families=FamilySplit.VALIDATION,
        seeds=tuple(Seed(seed) for seed in seeds),
        reference=Method.FEDPATROL,
        comparison=ComparisonRule.METHODS,
    )


def planned_outcomes(plan: StudyPlan) -> Iterator[RunOutcome]:
    for scenario in plan.scenarios:
        for position, treatment in enumerate(plan.treatments):
            for seed in plan.seeds:
                missed = 0.1 + 0.02 * position + 0.003 * seed * (1 + position)
                detected = 0.8 + 0.01 * position - 0.002 * seed
                outcome = run_outcome(treatment.method, seed, missed, detected)
                yield outcome.model_copy(
                    update={
                        "dataset": scenario.dataset,
                        "attack": scenario.attack,
                        "condition": treatment.condition,
                    }
                )
