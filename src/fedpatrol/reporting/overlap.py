from dataclasses import dataclass

import numpy as np
from numpy.lib.npyio import NpzFile

from fedpatrol.config import study_config
from fedpatrol.core.cells import fit_scaler
from fedpatrol.datasets.flows import SiteFlows
from fedpatrol.datasets.prepare import PreparedManifest
from fedpatrol.paths import prepared_arrays_path, prepared_manifest_path
from fedpatrol.runtime.execution import file_digest, read_record
from fedpatrol.types import (
    DataIntegrityError,
    Dataset,
    FalsePositiveRate,
    FlowCount,
    FlowMatrix,
    FlowPart,
    PaperLabel,
    PaperRow,
    SiteName,
    StoredArray,
    TableEntry,
)


@dataclass(frozen=True, slots=True)
class BenignOverlap:
    support: FlowCount
    same_site: FlowCount
    any_site: FlowCount
    calibration: FlowCount

    def resolution(self, target: FalsePositiveRate | None) -> PaperRow:
        rate = study_config().detection.false_positive_rate if target is None else target
        rank_step = 1 / (self.calibration + 1)
        return (
            PaperLabel(f"{self.calibration}"),
            PaperLabel(f"{rank_step:.17g}"),
            PaperLabel("1" if rate < rank_step else "0"),
        )

    def bounds(self, positives: FlowCount) -> PaperRow:
        retained = self.support - self.any_site
        low = max(0, positives - self.any_site)
        high = min(retained, positives)
        return (
            PaperLabel(f"{self.same_site}"),
            PaperLabel(f"{self.any_site}"),
            PaperLabel(f"{retained}"),
            PaperLabel(f"{low / retained:.17g}" if retained else TableEntry.NOT_MEASURED),
            PaperLabel(f"{high / retained:.17g}" if retained else TableEntry.NOT_MEASURED),
        )


def _keys(rows: FlowMatrix) -> StoredArray:
    if not np.isfinite(rows).all():
        raise DataIntegrityError("Nonfinite benign feature in overlap audit")
    data = np.ascontiguousarray(rows + np.float32(0))
    return data.view(np.dtype(f"V{data.shape[1] * data.itemsize}")).ravel()


def count_matches(sites: tuple[SiteFlows, ...]) -> tuple[BenignOverlap, ...]:
    scaler = fit_scaler([site.bootstrap for site in sites])
    pools = [_keys(scaler.apply(np.concatenate(site.trainable()))) for site in sites]
    combined = np.unique(np.concatenate(pools))
    counts: list[BenignOverlap] = []
    for site, local in zip(sites, pools, strict=True):
        test = _keys(scaler.apply(site.test))
        counts.append(
            BenignOverlap(
                FlowCount(len(test)),
                FlowCount(np.count_nonzero(np.isin(test, local)).item()),
                FlowCount(np.count_nonzero(np.isin(test, combined)).item()),
                FlowCount(len(site.threshold)),
            )
        )
    return tuple(counts)


def _site(archive: NpzFile, name: SiteName) -> SiteFlows:
    def part(role: FlowPart) -> FlowMatrix:
        return np.asarray(archive[f"{role}:{name}"], dtype=np.float32)

    return SiteFlows(
        name,
        part(FlowPart.BOOTSTRAP),
        part(FlowPart.THRESHOLD),
        part(FlowPart.STREAM),
        part(FlowPart.TEST),
    )


def detection_overlap(dataset: Dataset) -> tuple[BenignOverlap, ...]:
    path = prepared_arrays_path(dataset)
    if not path.is_file():
        return ()
    manifest = read_record(prepared_manifest_path(dataset), PreparedManifest)
    if file_digest(path) != manifest.arrays:
        raise DataIntegrityError(f"{path} does not match its prepared manifest")
    with path.open("rb") as handle, NpzFile(handle, allow_pickle=False) as archive:
        sites = tuple(_site(archive, name) for name in manifest.sites)
    return count_matches(sites)
