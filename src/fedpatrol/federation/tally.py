from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fedpatrol.attacks.campaigns import Campaign
from fedpatrol.config import study_config
from fedpatrol.core.rounding import estimate_missed
from fedpatrol.evaluation.outcomes import InspectionQuality
from fedpatrol.federation.communication import RunTraffic
from fedpatrol.federation.verdicts import SiteInspection
from fedpatrol.runtime.logs import emit
from fedpatrol.types import (
    CampaignIndex,
    CampaignLabels,
    FlowCount,
    LogEvent,
    LogField,
    LogLevel,
    Method,
    MissedShareEstimate,
    Quota,
    RoundDelay,
    RoundIndex,
    SelectionMask,
    Share,
    VerdictDelay,
)


@dataclass(frozen=True, slots=True)
class WindowResult:
    campaigns: CampaignLabels
    alerted: SelectionMask
    inspected: SelectionMask
    confirmed: SelectionMask


class InspectionTally:
    def __init__(self, campaigns: Sequence[Campaign], delay: VerdictDelay) -> None:
        self._campaigns: tuple[Campaign, ...] = tuple(campaigns)
        self._delay: VerdictDelay = delay
        self._discovered: dict[CampaignIndex, RoundIndex] = {}
        self._novel: FlowCount = FlowCount(0)
        self._missed: FlowCount = FlowCount(0)
        self._inspected: FlowCount = FlowCount(0)
        self._shares: list[Share] = []
        self._violations: list[Share] = []
        self._estimated: list[MissedShareEstimate] = []
        self._quiet: list[Share] = []

    def add_window(self, result: WindowResult, round_index: RoundIndex) -> None:
        novel = result.campaigns >= 0
        confirmed = novel & result.confirmed
        missed = novel & ~result.alerted & ~confirmed
        self._novel = FlowCount(self._novel + len(np.flatnonzero(novel)))
        self._missed = FlowCount(self._missed + len(np.flatnonzero(missed)))
        inspected = novel & result.inspected
        self._inspected = FlowCount(self._inspected + len(np.flatnonzero(inspected)))
        known_from = RoundIndex(round_index + self._delay)
        if known_from >= study_config().federation.rounds:
            return
        for index in range(len(self._campaigns)):
            if np.any(np.isin(result.campaigns[confirmed], index)):
                _ = self._discovered.setdefault(CampaignIndex(index), known_from)

    def add_budget(self, inspected: SelectionMask, quota: Quota) -> None:
        flows, used = len(inspected), np.count_nonzero(inspected)
        self._shares.append(Share(used / flows))
        self._violations.append(Share(max(used - quota, 0) / flows))

    def add_estimate(self, inspection: SiteInspection, alerted: SelectionMask) -> None:
        selection = inspection.selection
        self._estimated.append(
            estimate_missed(selection.mask, selection.inclusion, inspection.reported, alerted)
        )
        self._quiet.append(Share(np.mean(inspection.reported & ~alerted)))

    def report_estimate(self, method: Method) -> None:
        if not self._estimated:
            return
        fields = {
            LogField.METHOD: method,
            LogField.ESTIMATED: MissedShareEstimate(np.mean(self._estimated)),
            LogField.ACTUAL: Share(np.mean(self._quiet)),
        }
        emit(LogLevel.DEBUG, LogEvent.QUIET_MALWARE_ESTIMATED, fields)

    def _delays(self) -> list[RoundDelay]:
        horizon = study_config().federation.rounds
        return [
            RoundDelay(self._discovered.get(CampaignIndex(index), horizon) - campaign.start)
            for index, campaign in enumerate(self._campaigns)
        ]

    def quality(self, traffic: RunTraffic) -> InspectionQuality:
        novel = max(self._novel, 1)
        return InspectionQuality(
            novel_flows=self._novel,
            missed_malware=Share(self._missed / novel),
            inspected_malware=Share(self._inspected / novel),
            discovery_delay=RoundDelay(np.mean(self._delays())),
            undiscovered_families=Share(1 - len(self._discovered) / len(self._campaigns)),
            mean_inspected_share=Share(np.mean(self._shares)),
            mean_budget_violation=Share(np.mean(self._violations)),
            largest_budget_violation=max(self._violations),
            coordination_kibibytes=traffic.coordination_kibibytes,
            model_kibibytes=traffic.model_kibibytes,
        )
