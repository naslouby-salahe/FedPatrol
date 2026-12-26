from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.federation import updates
from fedpatrol.federation.rounds import FederatedRun, complete_rounds
from fedpatrol.federation.setup import FederationSetup
from fedpatrol.learning.proximal import ProximalJob, ProximalUpdate, train_proximal
from fedpatrol.learning.training import TrainingPlan
from fedpatrol.types import (
    ArrivalPattern,
    Attack,
    LearnerRule,
    Method,
    ModelBatch,
)
from tests.support.federation import (
    SITES,
    finished_run,
    rows_of,
    run_options,
    run_request,
    shorten_study,
    small_setup,
)

FEDERATED = [
    method
    for method in Method
    if method not in {Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES}
]
BUDGETED = [
    method
    for method in FEDERATED
    if method not in {Method.STATIC_MODEL, Method.FULL_INSPECTION, Method.CONFORMAL_DEFERRAL}
]


def _with_other_evaluation_rows(setup: FederationSetup) -> FederationSetup:
    return replace(
        setup,
        sites=tuple(replace(site, test=site.test + 7) for site in setup.sites),
        known=replace(
            setup.known,
            evaluation={name: rows + 7 for name, rows in setup.known.evaluation.items()},
        ),
        novel=replace(
            setup.novel,
            evaluation={name: rows + 7 for name, rows in setup.novel.evaluation.items()},
        ),
    )


@pytest.mark.parametrize("method", BUDGETED)
def test_every_method_spends_its_budget_exactly_and_never_more(method: Method) -> None:
    shorten_study(rounds=6)
    quality = finished_run(run_request(method), small_setup()).finish()
    assert quality.largest_budget_violation == 0
    assert 0.045 <= quality.mean_inspected_share <= 0.05
    assert quality.novel_flows > 0


def test_conformal_deferral_can_exceed_its_budget_in_a_window() -> None:
    shorten_study(rounds=6)
    quality = finished_run(run_request(Method.CONFORMAL_DEFERRAL), small_setup()).finish()
    assert quality.largest_budget_violation > 0
    assert 0 < quality.mean_budget_violation < quality.largest_budget_violation
    assert quality.mean_inspected_share < 0.1


def test_the_reference_methods_inspect_nothing_or_everything() -> None:
    shorten_study(rounds=6)
    setup = small_setup()
    static = finished_run(run_request(Method.STATIC_MODEL), setup)
    np.testing.assert_array_equal(static.learners.weights, setup.first_weights)
    assert static.finish().mean_inspected_share == 0
    assert static.finish().undiscovered_families == 1
    full = finished_run(run_request(Method.FULL_INSPECTION), setup).finish()
    assert (full.mean_inspected_share, full.missed_malware) == (1, 0)
    assert full.largest_budget_violation == 0


@pytest.mark.parametrize("learner", [LearnerRule.BUFFERED, LearnerRule.PROXIMAL_REPLAY])
def test_training_never_depends_on_test_or_evaluationrows_of(learner: LearnerRule) -> None:
    shorten_study()
    setup = small_setup()
    request = run_request(options=run_options(learner=learner))
    first = finished_run(request, setup)
    second = finished_run(request, _with_other_evaluation_rows(setup))
    np.testing.assert_array_equal(first.learners.weights, second.learners.weights)
    assert first.finish() == second.finish()
    assert not np.array_equal(first.learners.weights, setup.first_weights)


def test_buffers_hold_only_starting_labels_and_streamedrows_of() -> None:
    shorten_study()
    setup = small_setup()
    run = finished_run(run_request(), setup)
    attacks = [pool.flows for rows in (setup.known, setup.novel) for pool in rows.stream.values()]
    forbidden = rows_of(
        *(part for site in setup.sites for part in (site.threshold, site.test)),
        *setup.known.evaluation.values(),
        *setup.novel.evaluation.values(),
    )
    for site, buffer in zip(setup.sites, run.learners.buffers, strict=True):
        held = rows_of(buffer.contents().flows)
        assert held <= rows_of(site.bootstrap, site.stream, *attacks)
        assert not held & forbidden


def test_the_proximal_memory_never_holds_verdicts_of_the_current_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study(rounds=6)
    received = [len(start) for start in small_setup().buffer_starts]
    seen: list[list[int]] = []

    def watch(
        models: ModelBatch, jobs: list[ProximalJob], plan: TrainingPlan, rule: LearnerRule
    ) -> ProximalUpdate:
        seen.append([len(job.memory) for job in jobs])
        for site, job in enumerate(jobs):
            assert len(job.verdicts) == np.count_nonzero(job.inspected) > 0
            np.testing.assert_array_equal(job.verdicts.flows, job.window[job.inspected])
            assert len(job.memory) == received[site]
            received[site] += len(job.verdicts)
        return train_proximal(models, jobs, plan, rule)

    monkeypatch.setattr(updates, "train_proximal", watch)
    options = run_options(learner=LearnerRule.PROXIMAL_REPLAY)
    run = finished_run(run_request(options=options), small_setup())
    assert len(seen) == 6
    assert [len(buffer) for buffer in run.learners.buffers] == received


def test_methods_run_together_see_the_streams_they_would_see_alone() -> None:
    shorten_study()
    setup = small_setup()
    requests = [
        run_request(method, Attack.OPPORTUNISTIC)
        for method in (Method.FEDPATROL, Method.LOCAL_PATROL, Method.STATIC_MODEL)
    ]
    together = [FederatedRun(request, setup) for request in requests]
    complete_rounds(together)
    assert len({run.finish().novel_flows for run in together}) == 1
    assert len({run.stream.campaigns for run in together}) == 1
    assert len({run.randomness.arrivals.random() for run in together}) == 1
    alone = finished_run(requests[0], setup)
    np.testing.assert_allclose(together[0].learners.weights, alone.learners.weights, atol=1e-3)


def test_a_seed_repeats_a_run_exactly_and_another_seed_does_not() -> None:
    shorten_study(rounds=3)
    runs = [finished_run(run_request(seed=seed), small_setup()) for seed in (1, 1, 2)]
    weights = [run.learners.weights for run in runs]
    np.testing.assert_array_equal(weights[0], weights[1])
    assert not np.array_equal(weights[0], weights[2])


def test_absent_sites_spend_nothing_and_keep_their_model() -> None:
    shorten_study(rounds=6)
    run = finished_run(run_request(options=run_options(dropout=0.3)), small_setup())
    present = SITES - round(0.3 * SITES)
    assert run.site_rounds == 6 * present
    assert run.finish().largest_budget_violation == 0


def test_a_run_with_every_disturbance_finishes_within_budget() -> None:
    shorten_study()
    options = run_options(
        arrivals=ArrivalPattern.BURSTS,
        verdict_delay=1,
        wrong_verdicts=0.1,
        dropout=0.3,
        dishonest_sites=1,
        budget_spread=0.3,
    )
    run = finished_run(run_request(options=options), small_setup())
    assert run.finish().largest_budget_violation == 0
    assert np.all(np.isfinite(run.learners.weights))


def test_verdicts_that_arrive_after_the_last_round_teach_nothing() -> None:
    shorten_study(rounds=2)
    setup = small_setup()
    run = finished_run(run_request(options=run_options(verdict_delay=3)), setup)
    starts = [len(start) for start in setup.buffer_starts]
    assert [len(buffer) for buffer in run.learners.buffers] == starts
    assert study_config().federation.rounds == 2


def test_local_only_sends_zero_traffic_and_keeps_models_separate() -> None:
    shorten_study(rounds=6)
    setup = small_setup()
    run = finished_run(run_request(Method.LOCAL_ONLY), setup)
    quality = run.finish()
    assert quality.coordination_kibibytes == 0
    assert quality.model_kibibytes == 0
    assert quality.largest_budget_violation == 0
    np.testing.assert_array_equal(run.learners.weights, setup.first_weights)
    assert not np.array_equal(run.learners.separate[[0]].ravel(), setup.first_weights)
