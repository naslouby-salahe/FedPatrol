import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.datasets.nbaiot import load_nbaiot
from fedpatrol.paths import raw_source
from fedpatrol.types import DataIntegrityError, Dataset, FamilyName
from tests.support.raw_data import write_nbaiot, write_table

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
