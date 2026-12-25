from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.attacks.dishonesty import add_false_counts
from fedpatrol.baselines.selection import Selection
from fedpatrol.core.cells import HotCells
from fedpatrol.federation.communication import has_shared_hot_cells
from fedpatrol.federation.setup import RunRequest
from fedpatrol.federation.stream import Window
from fedpatrol.learning.buffer import VerdictBuffer, Verdicts
from fedpatrol.learning.thresholds import DeploymentCalibration, RoundFeedback
from fedpatrol.types import (
    CalibrationRule,
    CellCount,
    CellCounts,
    CellMask,
    LabelVector,
    Method,
    RoundIndex,
    SelectionMask,
    Share,
    SiteCellMatrix,
    SiteCount,
    SiteIndex,
    SiteMask,
)


@dataclass(frozen=True, slots=True)
class SiteInspection:
    site: SiteIndex
    window: Window
    selection: Selection
    reported: LabelVector
    alerted: SelectionMask

    @property
    def verdicts(self) -> Verdicts:
        chosen = self.selection.mask
        return Verdicts(
            self.window.flows[chosen], self.reported[chosen], self.selection.inclusion[chosen]
        )


@dataclass(frozen=True, slots=True)
class _Delivery:
    due: RoundIndex
    inspection: SiteInspection


def reported_labels(
    window: Window, wrong_share: Share, generator: np.random.Generator
) -> LabelVector:
    return window.malicious ^ (generator.random(len(window.malicious)) < wrong_share)


class VerdictDesk:
    def __init__(self, request: RunRequest, dishonest: SiteMask, cells: CellCount) -> None:
        self._request: RunRequest = request
        self._dishonest: SiteMask = dishonest
        self._hot: HotCells = HotCells(cells)
        self._pending: list[_Delivery] = []
        self.visits: CellCounts = np.zeros(cells, dtype=np.float64)
        has_propensities = request.method in {Method.FEDPATROL, Method.PLANNED_PATROL}
        rule = request.options.calibration if has_propensities else CalibrationRule.FIXED
        self.calibration: DeploymentCalibration = DeploymentCalibration(
            rule, SiteCount(len(dishonest))
        )

    def hot_cells(self) -> CellMask:
        hot = self._hot.mask()
        return hot if has_shared_hot_cells(self._request) else np.zeros_like(hot)

    def submit(self, round_index: RoundIndex, inspections: Sequence[SiteInspection]) -> None:
        due = RoundIndex(round_index + self._request.options.verdict_delay)
        self._pending.extend(_Delivery(due, inspection) for inspection in inspections)
        for inspection in inspections:
            self.visits += self._count(inspection, inspection.selection.mask)

    def settle(
        self,
        round_index: RoundIndex,
        present: SiteMask,
        buffers: Sequence[VerdictBuffer],
        generator: np.random.Generator,
    ) -> None:
        arrived = [
            delivery.inspection
            for delivery in self._pending
            if delivery.due <= round_index and present[delivery.inspection.site]
        ]
        self._pending = [
            delivery
            for delivery in self._pending
            if delivery.due > round_index or not present[delivery.inspection.site]
        ]
        malicious = self._empty_reports(SiteCount(len(present)))
        benign = self._empty_reports(SiteCount(len(present)))
        for inspection in arrived:
            buffers[inspection.site].add(inspection.verdicts)
            chosen = inspection.selection.mask
            self.calibration.update(
                inspection.site,
                RoundFeedback(
                    alerted=inspection.alerted,
                    inspected=chosen,
                    inclusion=inspection.selection.inclusion,
                    reported=inspection.reported,
                ),
            )
            malicious[inspection.site] += self._count(inspection, chosen & inspection.reported)
            benign[inspection.site] += self._count(inspection, chosen & ~inspection.reported)
        malicious = add_false_counts(malicious, self._dishonest, generator)
        malicious[~present] = 0
        if arrived:
            self._hot.update(malicious, benign)

    def _empty_reports(self, sites: SiteCount) -> SiteCellMatrix:
        return np.zeros((sites, len(self.visits)), dtype=np.float64)

    def _count(self, inspection: SiteInspection, rows: LabelVector) -> CellCounts:
        counts = np.bincount(inspection.window.cells[rows], minlength=len(self.visits))
        return counts.astype(np.float64)
