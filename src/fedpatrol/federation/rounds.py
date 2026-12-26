from collections.abc import Mapping, Sequence
from itertools import islice

import numpy as np

from fedpatrol.attacks.campaigns import observe_credit
from fedpatrol.baselines.selection import Selection, WindowView
from fedpatrol.config import study_config
from fedpatrol.core.game import detection_strength
from fedpatrol.evaluation.outcomes import InspectionQuality
from fedpatrol.federation.communication import RunSize, average_traffic
from fedpatrol.federation.inspection import (
    InspectionRound,
    SiteInput,
    SiteReading,
    inspect_windows,
    read_windows,
    site_quota,
)
from fedpatrol.federation.setup import FederationSetup, RunRequest, draw_seed
from fedpatrol.federation.stream import (
    Randomness,
    RunStream,
    StreamMoment,
    claims_in_attacked_cells,
    draw_windows,
    open_randomness,
    open_stream,
    present_sites,
)
from fedpatrol.federation.tally import InspectionTally, WindowResult
from fedpatrol.federation.updates import RunLessons, SiteLearners, SiteLesson, train_sites
from fedpatrol.federation.verdicts import SiteInspection, VerdictDesk, reported_labels
from fedpatrol.runtime.logs import stage, step, tracked
from fedpatrol.types import (
    BudgetShare,
    CellMask,
    CellRates,
    FlowCount,
    ItemCount,
    Method,
    OperationName,
    Quota,
    RoundIndex,
    SiteIndex,
    SiteMask,
)


def _window_result(reading: SiteReading, found: SiteInspection | None) -> WindowResult:
    nothing = np.zeros(len(reading.window.malicious), dtype=np.bool_)
    return WindowResult(
        campaigns=reading.window.campaigns,
        alerted=reading.alerted,
        confirmed=nothing if found is None else found.selection.mask & found.reported,
        inspected=nothing if found is None else found.selection.mask,
    )


def _window_view(reading: SiteReading, hot: CellMask, desk: VerdictDesk) -> WindowView:
    return WindowView(
        scores=reading.scores.logits,
        cells=reading.window.cells,
        hot=hot,
        threshold=reading.threshold,
        novelty=reading.novelty,
        visits=desk.visits,
        local=reading.local,
        shared_embeddings=reading.scores.embeddings,
        anomaly=reading.anomaly,
    )


class FederatedRun:
    def __init__(self, request: RunRequest, setup: FederationSetup) -> None:
        self.request: RunRequest = request
        self.setup: FederationSetup = setup
        self.randomness: Randomness = open_randomness(request.seed)
        self.stream: RunStream = open_stream(request, setup, self.randomness.schedule)
        self.learners: SiteLearners = SiteLearners(
            setup, request.local_model, self.randomness.training
        )
        if request.method is Method.CELEST:
            self.learners.fit_anomaly(setup, self.randomness.selection)
        self.desk: VerdictDesk = VerdictDesk(
            request, self.stream.dishonest, setup.codebook.cell_count
        )
        self.tally: InspectionTally = InspectionTally(
            self.stream.campaigns, request.options.verdict_delay, setup.site_count
        )
        self.credit: CellRates | None = None
        self.present: SiteMask = np.ones(setup.site_count, dtype=np.bool_)
        self.site_rounds: ItemCount = ItemCount(0)

    def open_round(self, round_index: RoundIndex) -> list[SiteInput]:
        self.present = present_sites(
            self.setup.site_count, self.request.options.dropout, self.randomness.dropout
        )
        self.site_rounds = ItemCount(self.site_rounds + len(self.present_indices()))
        if self.request.method is Method.LOCAL_ONLY:
            self.learners.distribute_local(self.present)
        else:
            self.learners.distribute(self.present)
        windows = draw_windows(self.stream, StreamMoment(round_index, self.credit), self.randomness)
        local, scorers = self.learners.local_models(), self.learners.anomaly_scorers
        return [
            SiteInput(
                held=self.learners.held[[site]].ravel(),
                local=None if local is None else local[[site]].ravel(),
                calibration=flows.threshold,
                observed=flows.stream,
                window=windows[site],
                codebook=self.setup.codebook,
                attack=self.request.attack,
                ood=self.request.options.ood,
                anomaly_scorer=scorers[site] if scorers else None,
                evasion=self.randomness.evasion,
            )
            for site, flows in enumerate(self.setup.sites)
        ]

    def present_indices(self) -> list[SiteIndex]:
        return [SiteIndex(site) for site in range(len(self.present)) if self.present[site]]

    def quotas(self, readings: Sequence[SiteReading]) -> tuple[Quota, ...]:
        is_unlimited = self.request.method is Method.FULL_INSPECTION
        return tuple(
            site_quota(
                BudgetShare(1 if is_unlimited else self.stream.budgets[site]),
                FlowCount(len(readings[site].window.malicious)),
            )
            for site in self.present_indices()
        )

    def ask_for_inspections(self, readings: Sequence[SiteReading]) -> InspectionRound:
        hot = self.desk.hot_cells()
        return InspectionRound(
            request=self.request,
            federation=self.setup.site_count,
            views=tuple(
                _window_view(readings[site], hot, self.desk) for site in self.present_indices()
            ),
            quotas=self.quotas(readings),
            overclaimed=claims_in_attacked_cells(
                self.stream, self.present, [reading.window for reading in readings]
            ),
            generator=self.randomness.selection,
        )

    def close_round(
        self,
        round_index: RoundIndex,
        readings: Sequence[SiteReading],
        selections: Sequence[Selection],
    ) -> RunLessons:
        wrong = self.request.options.wrong_verdicts
        reported = [
            reported_labels(reading.window, wrong, self.randomness.noise) for reading in readings
        ]
        inspections = {
            site: SiteInspection(
                site, readings[site].window, selection, reported[site], readings[site].alerted
            )
            for site, selection in zip(self.present_indices(), selections, strict=True)
        }
        self._record(round_index, readings, inspections)
        memories = [buffer.contents() for buffer in self.learners.buffers]
        self.desk.submit(round_index, tuple(inspections.values()))
        self.desk.settle(round_index, self.present, self.learners.buffers, self.randomness.reports)
        rates = np.stack([selection.cell_rates for selection in selections])
        self.credit = observe_credit(self.credit, rates, detection_strength(self.setup.site_count))
        seeds = [draw_seed(self.randomness.training) for _ in readings]
        return RunLessons(
            learners=self.learners,
            lessons=tuple(
                SiteLesson(
                    site=inspection.site,
                    window=inspection.window.flows,
                    inspected=inspection.selection.mask,
                    verdicts=inspection.verdicts,
                    memory=memories[inspection.site],
                    seed=seeds[inspection.site],
                )
                for inspection in inspections.values()
            ),
            method=self.request.method,
        )

    def _record(
        self,
        round_index: RoundIndex,
        readings: Sequence[SiteReading],
        inspections: Mapping[SiteIndex, SiteInspection],
    ) -> None:
        for quota, (site, inspection) in zip(
            self.quotas(readings), inspections.items(), strict=True
        ):
            self.tally.add_budget(inspection.selection.mask, quota)
            self.tally.add_estimate(inspection, readings[site].alerted)
        for index, reading in enumerate(readings):
            found = inspections.get(SiteIndex(index))
            self.tally.add_window(_window_result(reading, found), round_index)

    def finish(self) -> InspectionQuality:
        size = RunSize(
            cells=self.setup.codebook.cell_count,
            parameters=ItemCount(len(self.learners.weights)),
            sites=self.setup.site_count,
            site_rounds=self.site_rounds,
        )
        self.tally.report_estimate(self.request.method)
        return self.tally.quality(average_traffic(self.request, size))


@step
def advance(runs: Sequence[FederatedRun], round_index: RoundIndex) -> None:
    inputs = [run.open_round(round_index) for run in runs]
    read = iter(read_windows([site for sites in inputs for site in sites]))
    readings = [tuple(islice(read, len(sites))) for sites in inputs]
    lessons = [
        run.close_round(round_index, seen, inspect_windows(run.ask_for_inspections(seen)))
        for run, seen in zip(runs, readings, strict=True)
    ]
    train_sites(
        [
            taught
            for run, taught in zip(runs, lessons, strict=True)
            if run.request.method is not Method.STATIC_MODEL
        ],
        runs[0].request.options,
    )


@stage
def complete_rounds(runs: Sequence[FederatedRun]) -> None:
    rounds = study_config().federation.rounds
    label = OperationName(advance.__qualname__)
    for index in tracked(range(rounds), ItemCount(rounds), label):
        advance(runs, RoundIndex(index))
