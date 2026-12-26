from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.core.cells import (
    Codebook,
    FlowScaler,
)
from fedpatrol.datasets.flows import PreparedDataset
from fedpatrol.experiment import gates
from fedpatrol.experiment.gates import (
    CellMap,
    DoctorReport,
    GateReports,
    check_gates,
    check_setup,
    current_gates,
    find_leaks,
    inspect_dataset,
    measure_coherence,
    measure_site_differences,
)
from fedpatrol.paths import (
    doctor_report_path,
    gate_report_path,
    prepared_manifest_path,
    raw_source,
)
from fedpatrol.types import (
    CellRadius,
    CellVector,
    DataIntegrityError,
    Dataset,
    LogEvent,
)
from tests.support import (
    FEATURES,
    every_host_flow,
    logged,
    runtime_text,
    small_dataset,
    write_hosts,
    write_prepared_and_gates,
    write_runtime_config,
)


def _report() -> DoctorReport:
    check_setup()
    return DoctorReport.model_validate_json(doctor_report_path().read_bytes())


def test_the_report_lists_the_datasets_and_both_configuration_digests() -> None:
    report = _report()
    assert report.datasets == tuple(Dataset)
    assert report.study_config != report.runtime_config


def test_a_runtime_change_leaves_the_study_digest_alone() -> None:
    before = _report()
    write_runtime_config(runtime_text({"kept_run_logs": 7}))
    after = _report()
    assert after.runtime_config != before.runtime_config
    assert after.study_config == before.study_config


def test_missing_raw_data_stops_the_check_without_a_report() -> None:
    raw_source(Dataset.TON_IOT).rmdir()
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        check_setup()
    assert not doctor_report_path().exists()


LEAKING = 2


def _harmless() -> PreparedDataset:
    generator = np.random.default_rng(3)
    prepared = small_dataset()
    return replace(
        prepared,
        attacks={
            family: generator.normal(0.4, 1, rows.shape).astype(np.float32)
            for family, rows in prepared.attacks.items()
        },
    )


def _codebook() -> Codebook:
    centroids = np.zeros((4, FEATURES), dtype=np.float32)
    centroids[:, 0] = [0, 10, 20, 30]
    return Codebook(centroids, CellRadius(1))


def _places() -> CellMap:
    one = np.ones(FEATURES, dtype=np.float32)
    return CellMap(FlowScaler(np.zeros_like(one), one), _codebook())


@pytest.mark.parametrize("shift", [50, -50])
def test_a_feature_that_separates_attacks_alone_is_a_leak(shift: float) -> None:
    prepared = _harmless()
    assert find_leaks(prepared) == ()
    for family in (*prepared.known_families, *prepared.validation_families):
        prepared.attacks[family][:, LEAKING] += shift
    (leak,) = find_leaks(prepared)
    assert leak.feature == prepared.features[LEAKING]
    assert leak.ranking_quality == 1


def test_the_leak_check_never_reads_the_test_families() -> None:
    prepared = _harmless()
    for family in prepared.test_families:
        prepared.attacks[family][:] = np.nan
    assert find_leaks(prepared) == ()


def test_identical_sites_gain_nothing_and_different_sites_do() -> None:
    prepared = small_dataset()
    generator = np.random.default_rng(0)
    alike: CellVector = generator.integers(8, size=4000)
    same = measure_site_differences(prepared, [alike] * 4, _codebook())
    apart = measure_site_differences(
        prepared, [2 * site + generator.integers(2, size=4000) for site in range(4)], _codebook()
    )
    assert same.mean_profile_distance == 0
    assert same.dividend == pytest.approx(1, abs=0.02)
    assert apart.mean_profile_distance > 0.9
    assert apart.dividend > 1.5
    for found in (same, apart):
        assert found.dividend <= found.largest_possible_dividend
        assert found.resampled_lower <= found.resampled_upper


def test_a_family_is_coherent_when_every_site_sees_it_in_the_same_cells() -> None:
    prepared = small_dataset()
    together, apart, alone, *_ = prepared.known_families
    rows = np.zeros((60, FEATURES), dtype=np.float32)
    split = rows.copy()
    split[1::2, 0] = 5
    origins = np.resize(np.array(["a", "b"]), 60)
    prepared = replace(
        prepared,
        attacks={**prepared.attacks, together: rows, apart: split, alone: rows},
        attack_origins={
            **prepared.attack_origins,
            together: origins,
            apart: origins,
            alone: np.full(60, "a"),
        },
    )
    found = {item.family: item for item in measure_coherence(prepared, _places())}
    assert set(found) == {*prepared.known_families, *prepared.validation_families}
    assert (found[together].likeness_across_sites, found[together].core_share) == (1, 1)
    assert (found[apart].likeness_across_sites, found[apart].core_share) == (0, 0.5)
    assert found[alone].likeness_across_sites is None
    assert (found[together].sites_compared, found[alone].sites_compared) == (2, 1)


def test_sites_with_few_flows_of_a_family_are_not_compared() -> None:
    prepared = small_dataset()
    family = prepared.known_families[0]
    fewest = study_config().datasets.fewest_attack_flows
    origins = np.where(np.arange(60) < fewest - 1, "a", "b")
    prepared = replace(prepared, attack_origins={family: origins})
    first, *others = measure_coherence(prepared, _places())
    assert (first.sites_compared, first.likeness_across_sites) == (1, None)
    assert {item.sites_compared for item in others} == {0}


def test_a_leak_is_reported_in_the_log(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = _harmless()
    for family in prepared.known_families:
        prepared.attacks[family][:, LEAKING] += 50
    for family in prepared.validation_families:
        prepared.attacks[family][:, LEAKING] += 50

    def prepare(_dataset: Dataset) -> PreparedDataset:
        return prepared

    monkeypatch.setattr(gates, "prepare_dataset", prepare)
    report = inspect_dataset(Dataset.TON_IOT)
    assert [leak.feature for leak in report.leaks] == [prepared.features[LEAKING]]
    (warning,) = logged(LogEvent.GATE_FAILED)
    assert prepared.features[LEAKING] in warning["detail"]


def test_the_gates_write_one_report_per_dataset() -> None:
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))
    check_gates([Dataset.TON_IOT])
    (report,) = GateReports.model_validate_json(gate_report_path().read_bytes()).reports
    assert report.dataset is Dataset.TON_IOT
    assert "src_bytes" in {leak.feature for leak in report.leaks}


def test_gate_provenance_tracks_each_prepared_manifest() -> None:
    write_prepared_and_gates()
    assert {report.dataset for report in current_gates()} == set(Dataset)
    path = prepared_manifest_path(Dataset.GOTHAM)
    path.write_bytes(path.read_bytes() + b" ")
    assert {report.dataset for report in current_gates()} == set(Dataset) - {Dataset.GOTHAM}
    path.unlink()
    assert len(current_gates()) == len(Dataset) - 1
    saved = GateReports.model_validate_json(gate_report_path().read_bytes())
    gate_report_path().write_bytes(saved.model_dump_json(exclude={"inputs"}).encode())
    assert current_gates() == ()
