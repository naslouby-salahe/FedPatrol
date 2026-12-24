from collections.abc import Mapping

import numpy as np
import pytest
from pydantic import BaseModel

from fedpatrol.config import study_config
from fedpatrol.datasets.sites import (
    AttackPool,
    MeasuredTraffic,
    assemble,
    compress,
    first_occurrences,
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
    LogEvent,
    Share,
    SiteName,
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
    with pytest.raises(DataIntegrityError, match="share flows"):
        split_site(SiteName("a"), np.repeat(numbered(0, 100), 2, axis=0))


def test_a_site_with_too_few_unique_flows_is_dropped_and_logged() -> None:
    repeated = np.repeat(numbered(0, 199), 50, axis=0)
    prepared = assemble(traffic({"small": repeated, "large": numbered(0, 200)}, {}))
    assert [site.name for site in prepared.sites] == ["large"]
    assert flows_logged(LogEvent.SITE_DROPPED) == [199]


def test_a_dataset_without_usable_sites_is_rejected() -> None:
    with pytest.raises(DataIntegrityError, match="No site"):
        assemble(traffic({"small": numbered(0, 10)}, {}))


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
