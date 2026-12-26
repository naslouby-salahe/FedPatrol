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
    FlowCounts,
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
    SiteCount,
    SiteVector,
    VerdictDelay,
)


@dataclass(frozen=True, slots=True)
class WindowResult:
    campaigns: CampaignLabels
    alerted: SelectionMask
    inspected: SelectionMask
    confirmed: SelectionMask


class InspectionTally:
    def __init__(
        self, campaigns: Sequence[Campaign], delay: VerdictDelay, sites: SiteCount
    ) -> None:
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
        self._ht_num: SiteVector = np.zeros(sites, dtype=np.float64)
        self._ht_den: SiteVector = np.zeros(sites, dtype=np.float64)
        self._false_alerts: FlowCounts = np.zeros(sites, dtype=np.int64)
        self._true_ben: FlowCounts = np.zeros(sites, dtype=np.int64)
        self._site_rounds: FlowCounts = np.zeros(sites, dtype=np.int64)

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
        truth = inspection.window.malicious
        self._estimated.append(
            estimate_missed(selection.mask, selection.inclusion, inspection.reported, alerted)
        )
        self._quiet.append(Share(np.mean(truth & ~alerted)))
        flows = len(alerted)
        if not flows:
            return
        site = inspection.site
        settings = study_config().detection
        positives = selection.mask & inspection.reported
        weights = 1 / np.maximum(selection.inclusion[positives], settings.propensity_floor)
        self._ht_num[site] += (
            np.count_nonzero(alerted) - np.sum(weights * alerted[positives])
        ) / flows
        self._ht_den[site] += 1 - np.sum(weights) / flows
        benign = ~truth
        self._false_alerts[site] += np.count_nonzero(alerted & benign)
        self._true_ben[site] += np.count_nonzero(benign)
        self._site_rounds[site] += 1

    def _audit_errors(self) -> tuple[Share, Share]:
        quiet_error = (
            Share(abs(np.mean(self._estimated) - np.mean(self._quiet)))
            if self._estimated
            else Share(0)
        )
        seen = self._site_rounds > 0
        if not np.any(seen):
            return Share(0), quiet_error
        floor = study_config().detection.denominator_floor
        rounds = self._site_rounds[seen]
        estimated = np.clip(
            (self._ht_num[seen] / rounds) / np.maximum(self._ht_den[seen] / rounds, floor), 0, 1
        )
        actual = self._false_alerts[seen] / np.maximum(self._true_ben[seen], 1)
        return Share(np.mean(np.abs(estimated - actual))), quiet_error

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
        fpr_error, quiet_error = self._audit_errors()
        return InspectionQuality(
            novel_flows=self._novel,
            missed_malware=Share(self._missed / novel),
            inspected_malware=Share(self._inspected / novel),
            discovery_delay=RoundDelay(np.mean(self._delays())),
            undiscovered_families=Share(1 - len(self._discovered) / len(self._campaigns)),
            mean_inspected_share=Share(np.mean(self._shares)),
            mean_budget_violation=Share(np.mean(self._violations)),
            largest_budget_violation=max(self._violations),
            fpr_audit_error=fpr_error,
            quiet_audit_error=quiet_error,
            coordination_kibibytes=traffic.coordination_kibibytes,
            model_kibibytes=traffic.model_kibibytes,
        )
