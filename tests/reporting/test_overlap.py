from itertools import combinations

import numpy as np
import pytest

from fedpatrol.datasets.flows import SiteFlows
from fedpatrol.datasets.prepare import PreparedManifest
from fedpatrol.paths import prepared_arrays_path, prepared_manifest_path
from fedpatrol.reporting.overlap import BenignOverlap, count_matches, detection_overlap
from fedpatrol.runtime.execution import file_digest, read_record, write_arrays, write_record
from fedpatrol.types import (
    ArrayName,
    DataIntegrityError,
    Dataset,
    FalsePositiveRate,
    FlowCount,
    FlowPart,
    SiteName,
    TableEntry,
)
from tests.support import write_prepared_and_gates


def test_overlap_counts_exact_scaled_matches_across_sites_and_partitions() -> None:
    boot = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    threshold = np.array([[2.0]], dtype=np.float32)
    stream = np.array([[1000.0]], dtype=np.float32)
    test = np.array([[-0.0], [2.0], [2000.0], [3.0], [0.25]], dtype=np.float32)
    first = SiteFlows(SiteName("a"), boot, threshold, stream, test)
    second = SiteFlows(SiteName("b"), boot, threshold, np.array([[3.0]], dtype=np.float32), test)
    left, right = count_matches((first, second))
    assert left.same_site == right.same_site == 3
    assert left.any_site == right.any_site == 4
    assert left.support == right.support == 5


def test_unmatched_fpr_bounds_are_sharp_for_all_small_subsets() -> None:

    for n in range(1, 8):
        for k in range(n + 1):
            counts = BenignOverlap(FlowCount(n), FlowCount(0), FlowCount(k), FlowCount(19))
            for positives in range(n + 1):
                row = counts.bounds(FlowCount(positives))
                assert int(row[2]) == n - k
                if k == n:
                    assert row[-2:] == (TableEntry.NOT_MEASURED, TableEntry.NOT_MEASURED)
                    continue
                possible = [
                    sum(i < positives for i in keep) / (n - k)
                    for keep in combinations(range(n), n - k)
                ]
                assert (float(row[-2]), float(row[-1])) == (min(possible), max(possible))


def test_overlap_checks_digest_and_reads_only_benign_partitions() -> None:
    dataset = Dataset.GOTHAM
    write_prepared_and_gates()
    path = prepared_arrays_path(dataset)
    metadata = prepared_manifest_path(dataset)
    manifest = read_record(metadata, PreparedManifest)
    assert detection_overlap(dataset) == ()
    arrays = {
        ArrayName(f"{part}:{site}"): np.array([[1, 2], [2, 3]], dtype=np.float32)
        for part in (FlowPart.BOOTSTRAP, FlowPart.STREAM, FlowPart.THRESHOLD, FlowPart.TEST)
        for site in manifest.sites
    }
    write_arrays(path, arrays)
    with pytest.raises(DataIntegrityError, match="manifest"):
        detection_overlap(dataset)
    write_record(metadata, manifest.model_copy(update={"arrays": file_digest(path)}))
    assert [match.any_site for match in detection_overlap(dataset)] == [2, 2]


def test_calibration_rank_step_distinguishes_equality_from_unattainable_targets() -> None:
    counts = BenignOverlap(FlowCount(100), FlowCount(0), FlowCount(0), FlowCount(19))
    count, step, below = counts.resolution(None)
    assert count == "19"
    assert float(step) == 0.05
    assert below == "0"
    assert counts.resolution(FalsePositiveRate(0.05))[-1] == "0"
    assert counts.resolution(FalsePositiveRate(0.01))[-1] == "1"
