from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from fedpatrol.types import (
    CampaignLabels,
    FlowCount,
    LabelVector,
    SelectionMask,
    SiteCount,
    SiteIndex,
)


@dataclass(frozen=True, slots=True)
class BurdenWindow:
    malicious: LabelVector
    campaigns: CampaignLabels
    alerted: SelectionMask
    additional: SelectionMask
    promoted: SelectionMask
    displaced: SelectionMask
    confirmed: SelectionMask | None


class BurdenCounts(TypedDict):
    active_benign: FlowCount
    active_alerts: FlowCount
    active_false_positives: FlowCount
    active_novel: FlowCount
    active_missed: FlowCount
    extra_alerts: FlowCount
    extra_false_positives: FlowCount
    extra_novel_caught: FlowCount
    swapped_alerts: FlowCount
    promoted_false_positives: FlowCount
    displaced_false_positives: FlowCount
    promoted_novel_caught: FlowCount
    displaced_novel_caught: FlowCount
    absent_flows: FlowCount
    absent_benign: FlowCount
    absent_alerts: FlowCount
    absent_false_positives: FlowCount
    absent_novel: FlowCount
    absent_missed: FlowCount


def _plus(count: FlowCount, mask: SelectionMask) -> FlowCount:
    return FlowCount(count + np.count_nonzero(mask).item())


class _Exposure:
    def __init__(self) -> None:
        self.flows: FlowCount = FlowCount(0)
        self.benign: FlowCount = FlowCount(0)
        self.alerts: FlowCount = FlowCount(0)
        self.false_positives: FlowCount = FlowCount(0)
        self.novel: FlowCount = FlowCount(0)
        self.missed: FlowCount = FlowCount(0)
        self.extra_alerts: FlowCount = FlowCount(0)
        self.extra_false_positives: FlowCount = FlowCount(0)
        self.extra_novel_caught: FlowCount = FlowCount(0)
        self.swapped_alerts: FlowCount = FlowCount(0)
        self.promoted_false_positives: FlowCount = FlowCount(0)
        self.displaced_false_positives: FlowCount = FlowCount(0)
        self.promoted_novel_caught: FlowCount = FlowCount(0)
        self.displaced_novel_caught: FlowCount = FlowCount(0)

    def record(self, window: BurdenWindow) -> None:
        novel = window.campaigns >= 0
        benign = ~window.malicious
        unresolved = novel if window.confirmed is None else novel & ~window.confirmed
        self.flows = FlowCount(self.flows + len(novel))
        self.benign = _plus(self.benign, benign)
        self.alerts = _plus(self.alerts, window.alerted)
        self.false_positives = _plus(self.false_positives, benign & window.alerted)
        self.novel = _plus(self.novel, novel)
        self.missed = _plus(self.missed, unresolved & ~window.alerted)
        if window.confirmed is not None:
            self.extra_alerts = _plus(self.extra_alerts, window.additional)
            self.extra_false_positives = _plus(
                self.extra_false_positives, benign & window.additional
            )
            self.extra_novel_caught = _plus(self.extra_novel_caught, unresolved & window.additional)
        self.swapped_alerts = _plus(self.swapped_alerts, window.promoted)
        self.promoted_false_positives = _plus(
            self.promoted_false_positives, benign & window.promoted
        )
        self.displaced_false_positives = _plus(
            self.displaced_false_positives, benign & window.displaced
        )
        self.promoted_novel_caught = _plus(self.promoted_novel_caught, unresolved & window.promoted)
        self.displaced_novel_caught = _plus(
            self.displaced_novel_caught, unresolved & window.displaced
        )


class BurdenTally:
    def __init__(self, sites: SiteCount) -> None:
        self._active: tuple[_Exposure, ...] = tuple(_Exposure() for _ in range(sites))
        self._absent: tuple[_Exposure, ...] = tuple(_Exposure() for _ in range(sites))

    def record(self, site: SiteIndex, window: BurdenWindow) -> None:
        group = self._absent if window.confirmed is None else self._active
        group[site].record(window)

    def evidence(self, site: SiteIndex) -> BurdenCounts:
        active, absent = self._active[site], self._absent[site]
        return BurdenCounts(
            active_benign=active.benign,
            active_alerts=active.alerts,
            active_false_positives=active.false_positives,
            active_novel=active.novel,
            active_missed=active.missed,
            extra_alerts=active.extra_alerts,
            extra_false_positives=active.extra_false_positives,
            extra_novel_caught=active.extra_novel_caught,
            swapped_alerts=FlowCount(active.swapped_alerts + absent.swapped_alerts),
            promoted_false_positives=FlowCount(
                active.promoted_false_positives + absent.promoted_false_positives
            ),
            displaced_false_positives=FlowCount(
                active.displaced_false_positives + absent.displaced_false_positives
            ),
            promoted_novel_caught=FlowCount(
                active.promoted_novel_caught + absent.promoted_novel_caught
            ),
            displaced_novel_caught=FlowCount(
                active.displaced_novel_caught + absent.displaced_novel_caught
            ),
            absent_flows=absent.flows,
            absent_benign=absent.benign,
            absent_alerts=absent.alerts,
            absent_false_positives=absent.false_positives,
            absent_novel=absent.novel,
            absent_missed=absent.missed,
        )
