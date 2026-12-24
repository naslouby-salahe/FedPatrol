from fedpatrol.config import study_config
from fedpatrol.datasets.edge_iiot import load_edge_iiot
from fedpatrol.datasets.flows import flow_features
from fedpatrol.types import Dataset
from tests.support.raw_data import write_edge

FAMILIES = ("DDoS_HTTP_Flood", "Uploading", "XSS")


def test_each_sensor_with_readable_times_becomes_a_site() -> None:
    write_edge(FAMILIES)
    prepared = load_edge_iiot()
    assert [site.name for site in prepared.sites] == ["Distance", "phValue"]
    assert prepared.features == flow_features(Dataset.EDGE_IIOT)


def test_attack_files_name_their_family() -> None:
    write_edge((*FAMILIES, "OS_Fingerprinting"))
    prepared = load_edge_iiot()
    assert prepared.known_families == ("DDoS_HTTP_Flood",)
    assert prepared.validation_families == ("Uploading",)
    assert prepared.test_families == ("XSS",)
    assert set(prepared.attacks) == set(FAMILIES)
    assert not prepared.attack_origins


def test_features_missing_from_the_capture_are_not_offered() -> None:
    features = study_config().datasets.network_flows[Dataset.EDGE_IIOT].features
    assert not [name for name in features if name.endswith(("hop_limit", "receive_window"))]
