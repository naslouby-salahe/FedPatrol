from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.evaluation import DetectionQuality
from fedpatrol.federation import rounds
from fedpatrol.federation.alerts import reassign
from fedpatrol.federation.rounds import (
    FederatedRun,
    RunLessons,
    SiteLearners,
    SiteLesson,
    TrainedModel,
    assess_centralized,
    assess_models,
    complete_rounds,
    evaluation_queries,
    train_sites,
    training_plan,
)
from fedpatrol.federation.setup import FederationSetup
from fedpatrol.learning import (
    ProximalJob,
    ProximalUpdate,
    TrainingPlan,
    Verdicts,
    train_proximal,
)
from fedpatrol.types import (
    AlertRule,
    ArrivalPattern,
    Attack,
    CalibrationRule,
    LearnerRule,
    Method,
    ModelBatch,
    PursuitRule,
    Seed,
    SiteIndex,
    UpdateRule,
)
from tests.support import (
    SITES,
    finished_run,
    rows_of,
    run_options,
    run_request,
    shorten_study,
    small_setup,
)


def _learners(method: Method = Method.FEDPATROL) -> SiteLearners:
    return SiteLearners(small_setup(), run_request(method).local_model, np.random.default_rng(0))


def _lesson(learners: SiteLearners, site: int, *, is_wrong: bool = False) -> SiteLesson:
    flows = small_setup().benign[site].flows[:40]
    inspected = np.arange(40) < 10
    labels = np.full(10, is_wrong)
    return SiteLesson(
        site=SiteIndex(site),
        window=flows,
        inspected=inspected,
        verdicts=Verdicts(flows[inspected], labels, np.full(10, 0.5)),
        memory=learners.buffers[site].contents(),
        seed=Seed(site),
    )


def test_buffers_start_with_the_known_labels_of_each_site() -> None:
    learners = _learners()
    for buffer, start in zip(learners.buffers, small_setup().buffer_starts, strict=True):
        assert len(buffer) == len(start)


def test_only_present_sites_receive_the_shared_model() -> None:
    learners = _learners()
    first = learners.weights
    learners.weights = first + 1
    learners.distribute(np.arange(SITES) < 2)
    np.testing.assert_array_equal(learners.held[:2], np.stack([first + 1] * 2))
    np.testing.assert_array_equal(learners.held[2:], np.stack([first] * 2))


@pytest.mark.parametrize("learner", list(LearnerRule))
def test_present_sites_train_and_the_shared_model_moves(learner: LearnerRule) -> None:
    learners = _learners()
    first = learners.weights.copy()
    lessons = tuple(_lesson(learners, site) for site in (0, 2))
    train_sites([RunLessons(learners, lessons, Method.FEDPATROL)], run_options(learner=learner))
    for site in range(SITES):
        is_same = np.array_equal(learners.latest[[site]].ravel(), first)
        assert is_same == (site not in {0, 2})
    assert not np.array_equal(learners.weights, first)
    assert np.all(np.isfinite(learners.weights))


def test_runs_trained_together_equal_runs_trained_alone() -> None:
    together = [_learners(), _learners()]
    train_sites(
        [
            RunLessons(run, tuple(_lesson(run, site) for site in range(2)), Method.FEDPATROL)
            for run in together
        ],
        run_options(),
    )
    np.testing.assert_allclose(together[0].weights, together[1].weights, atol=1e-6)
    alone = _learners()
    train_sites(
        [RunLessons(alone, tuple(_lesson(alone, site) for site in range(2)), Method.FEDPATROL)],
        run_options(),
    )
    np.testing.assert_allclose(together[0].weights, alone.weights, atol=5e-5)


def test_separate_models_learn_only_from_their_own_site() -> None:
    first, second = _learners(Method.LOGO), _learners(Method.LOGO)
    start = first.weights.copy()
    train_sites(
        [RunLessons(first, tuple(_lesson(first, site) for site in (0, 2)), Method.LOGO)],
        run_options(),
    )
    train_sites([RunLessons(second, (_lesson(second, 0),), Method.LOGO)], run_options())
    second.weights = second.weights + 1
    for learners in (first, second):
        train_sites([RunLessons(learners, (_lesson(learners, 0),), Method.LOGO)], run_options())
    np.testing.assert_allclose(first.separate[[0]], second.separate[[0]], atol=5e-5)
    np.testing.assert_array_equal(first.separate[[1]], start[np.newaxis])
    assert not np.array_equal(first.separate[[2]], start[np.newaxis])


@pytest.mark.parametrize("method", list(Method))
def test_only_these_methods_look_at_models_trained_at_the_site(method: Method) -> None:
    learners = _learners(method)
    assert (learners.local_models() is not None) == (
        method
        in {
            Method.KAFAL,
            Method.LOGO,
            Method.FEDMADS,
            Method.IFAL,
            Method.LOCAL_ONLY,
            Method.FEDPATROL,
            Method.PLANNED_PATROL,
        }
    )


@pytest.mark.parametrize("method", [Method.FEDPATROL, Method.PLANNED_PATROL])
def test_without_a_second_opinion_the_site_trains_no_model_of_its_own(method: Method) -> None:
    alone = run_request(method, options=run_options(pursuit=PursuitRule.SHARED_MODEL))
    assert alone.local_model is None


def test_nothing_to_train_changes_nothing() -> None:
    train_sites([], run_options())


def test_proximal_training_uses_the_verdicts_of_the_window() -> None:
    options = run_options(learner=LearnerRule.PROXIMAL)
    honest, misled = _learners(), _learners()
    train_sites([RunLessons(honest, (_lesson(honest, 0),), Method.FEDPATROL)], options)
    train_sites(
        [RunLessons(misled, (_lesson(misled, 0, is_wrong=True),), Method.FEDPATROL)], options
    )
    assert not np.array_equal(honest.weights, misled.weights)


def test_local_only_never_merges_shared_weights() -> None:
    learners = _learners(Method.LOCAL_ONLY)
    shared = learners.weights.copy()
    train_sites([RunLessons(learners, (_lesson(learners, 0),), Method.LOCAL_ONLY)], run_options())
    np.testing.assert_array_equal(learners.weights, shared)
    assert not np.array_equal(learners.separate[[0]].ravel(), shared)
    np.testing.assert_array_equal(learners.separate[[1]].ravel(), shared)
    learners.distribute_local(np.array([True, False, False, False]))
    np.testing.assert_array_equal(learners.held[[0]], learners.separate[[0]])
    np.testing.assert_array_equal(learners.held[[1]].ravel(), shared)


def test_the_plan_follows_the_learner() -> None:
    buffered = training_plan(run_options())
    assert (buffered.epochs, buffered.proximity, buffered.inclusion_power) == (4, 0, 0)
    weighted = training_plan(run_options(learner=LearnerRule.WEIGHTED_BUFFER))
    assert (weighted.epochs, weighted.inclusion_power) == (4, 0.5)
    proximal = training_plan(run_options(learner=LearnerRule.PROXIMAL))
    assert (proximal.epochs, proximal.proximity) == (3, 0.01)
    assert training_plan(run_options(proximity=0.02)).proximity == 0.02


def _model(setup: FederationSetup, attack: Attack, scale: float = 1) -> TrainedModel:
    request = run_request(attack=attack)
    weights = setup.first_weights * np.float32(scale)
    return TrainedModel(request, setup, weights, np.random.default_rng(0), None, None, None)


def _assess(model: TrainedModel) -> DetectionQuality:
    (quality,) = assess_models([model])
    return quality


def test_queries_are_the_calibration_test_and_held_back_attack_rows() -> None:
    setup = small_setup()
    queries = evaluation_queries(setup)
    assert len(queries) == 2 * SITES + 1 + len(setup.novel.evaluation)
    streamed = rows_of(*(pool.flows for pool in setup.novel.stream.values()))
    assert not streamed & rows_of(*queries)


def test_scores_do_not_depend_on_streamed_rows() -> None:
    setup = small_setup()
    pools = {
        family: replace(pool, flows=pool.flows + 9) for family, pool in setup.novel.stream.items()
    }
    changed = replace(setup, novel=replace(setup.novel, stream=pools))
    first = _assess(_model(setup, Attack.OPPORTUNISTIC))
    assert first == _assess(_model(changed, Attack.OPPORTUNISTIC))


def test_models_assessed_together_equal_models_assessed_alone() -> None:
    setup = small_setup()
    chosen = [(Attack.BOUNDARY, 1.0), (Attack.CAMOUFLAGE, 0.5), (Attack.BOUNDARY, 0.5)]
    together = assess_models([_model(setup, attack, scale) for attack, scale in chosen])
    for quality, (attack, scale) in zip(together, chosen, strict=True):
        alone = _assess(_model(setup, attack, scale))
        assert (quality.evader_detection is not None) == (attack is Attack.BOUNDARY)
        assert quality.families == alone.families
        assert quality.model_dump(exclude={"evader_detection", "families"}) == pytest.approx(
            alone.model_dump(exclude={"evader_detection", "families"}), abs=0.02
        )


def test_evaders_are_harder_to_find_than_the_flows_they_started_from() -> None:
    quality = _assess(_model(small_setup(), Attack.BOUNDARY))
    assert quality.evader_detection is not None
    assert quality.evader_detection < quality.matched_detection


@pytest.mark.parametrize("method", [Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES])
def test_centralized_training_ignores_the_evaluation_rows(method: Method) -> None:
    setup, request = small_setup(), run_request(method)
    first = assess_centralized(request, setup)
    assert first.evader_detection is None
    assert first.known_detection > 0.9
    shifted = {family: -flows for family, flows in setup.novel.evaluation.items()}
    changed = replace(setup, novel=replace(setup.novel, evaluation=shifted))
    second = assess_centralized(request, changed)
    assert second.known_detection == first.known_detection
    assert second.false_positive_rate == first.false_positive_rate


def test_per_site_assessment_scores_each_site_with_its_own_model() -> None:
    setup = small_setup()
    site_weights = np.stack([setup.first_weights * np.float32(1 + 0.1 * i) for i in range(SITES)])
    exposed = tuple(
        frozenset(setup.novel.evaluation) if i == 0 else frozenset() for i in range(SITES)
    )
    model = TrainedModel(
        run_request(Method.LOCAL_ONLY, Attack.BOUNDARY),
        setup,
        setup.first_weights,
        np.random.default_rng(0),
        None,
        site_weights=site_weights,
        exposed_by_site=exposed,
    )
    quality = _assess(model)
    assert quality.attacked_site_detection is not None
    assert quality.unexposed_peer_detection is not None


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

    monkeypatch.setattr(rounds, "train_proximal", watch)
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
    shorten_study(rounds=6)
    runs = [finished_run(run_request(seed=seed), small_setup()) for seed in (1, 1, 2)]
    weights = [run.learners.weights for run in runs]
    np.testing.assert_array_equal(weights[0], weights[1])
    assert not np.array_equal(weights[0], weights[2])


def test_absent_sites_spend_nothing_and_keep_their_model() -> None:
    shorten_study(rounds=6)
    with patch.object(rounds, "reassign", wraps=reassign) as swaps:
        run = finished_run(run_request(options=run_options(dropout=0.3)), small_setup())
        assert swaps.call_count == 6 * SITES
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
    assert all(row.inspected == row.quota for row in run.finish().rounds)
    assert all(row.unsupported <= row.eligible for row in run.finish().rounds)
    assert any(row.absent for row in run.finish().rounds)
    assert run.finish().largest_budget_violation == 0
    assert np.all(np.isfinite(run.learners.weights))


def test_verdicts_that_arrive_after_the_last_round_teach_nothing() -> None:
    shorten_study(rounds=6)
    setup = small_setup()
    run = finished_run(run_request(options=run_options(verdict_delay=7)), setup)
    starts = [len(start) for start in setup.buffer_starts]
    assert [len(buffer) for buffer in run.learners.buffers] == starts
    assert study_config().federation.rounds == 6


def test_local_updates_keep_cell_traffic_without_model_exchange() -> None:
    shorten_study(rounds=6)
    setup = small_setup()
    request = run_request(options=run_options(updates=UpdateRule.LOCAL))
    run = finished_run(request, setup)
    quality = run.finish()
    assert quality.coordination_kibibytes > 0
    assert quality.model_kibibytes == quality.largest_budget_violation == 0
    np.testing.assert_array_equal(run.learners.weights, setup.first_weights)
    assert not np.array_equal(run.learners.separate[[0]].ravel(), setup.first_weights)


def test_site_and_shared_deployment_agree_for_identical_weights() -> None:
    model = _model(small_setup(), Attack.OPPORTUNISTIC, scale=0.5)
    weights = np.repeat(model.weights[np.newaxis], model.setup.site_count, axis=0)
    request = run_request(
        attack=Attack.OPPORTUNISTIC, options=run_options(updates=UpdateRule.LOCAL)
    )
    local = replace(model, request=request, site_weights=weights)
    assert _assess(model) == _assess(local)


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


def test_checkpoint_adjustment_is_bounded_and_specific_to_patrol() -> None:
    model = _model(small_setup(), Attack.CAMOUFLAGE, scale=0.5)
    queries = evaluation_queries(model.setup)
    final = [np.full(len(query), 3.0) for query in queries]
    corrected = rounds.deployment_scores(model, queries, final)
    settings = study_config().detection
    assert any(
        not np.array_equal(before, after) for before, after in zip(final, corrected, strict=True)
    )
    for before, after in zip(final, corrected, strict=True):
        assert np.max(np.abs(before - after)) <= settings.anchor_share * settings.anchor_limit
    for request in (run_request(Method.LOGO), run_request(options=run_options(anchor_share=0))):
        other = replace(model, request=request)
        assert rounds.deployment_scores(other, queries, final) is final


@pytest.mark.parametrize("reference", [0.0, 1.0])
def test_extra_alerts_are_strict_and_do_not_reallocate_slots(
    monkeypatch: pytest.MonkeyPatch, reference: float
) -> None:
    shorten_study(rounds=6, window_flows=80)
    setup = small_setup()

    def affinity(flows: np.ndarray, _history: Verdicts) -> np.ndarray:
        return np.full(
            len(flows), reference if len(flows) == len(setup.sites[0].threshold) else 1.0
        )

    monkeypatch.setattr(rounds, "verdict_affinity", affinity)
    treatment = finished_run(run_request(), setup)
    control = finished_run(run_request(options=run_options(alert=AlertRule.MODEL_ONLY)), setup)
    first, second = treatment.finish(), control.finish()
    unshifted = finished_run(
        run_request(options=run_options(alert=AlertRule.WITHOUT_REASSIGNMENT)), setup
    ).finish()
    assert all(row.extra_alerts == row.swapped_alerts == 0 for row in second.rounds)
    assert all(row.swapped_alerts == 0 for row in unshifted.rounds)
    assert [row.extra_alerts for row in first.rounds] == [
        row.extra_alerts for row in unshifted.rounds
    ]
    assert sum(site.active_alerts for site in first.audits) == sum(
        site.active_alerts for site in unshifted.audits
    )
    assert unshifted.rounds[-1].missed - first.rounds[-1].missed == sum(
        row.promoted_novel_caught - row.displaced_novel_caught for row in first.rounds
    )
    assert (sum(row.extra_alerts for row in first.rounds) > 0) == (reference == 0)
    assert (
        first.rounds[-1].missed
        + sum(
            row.extra_novel_caught + row.promoted_novel_caught - row.displaced_novel_caught
            for row in first.rounds
        )
        == second.rounds[-1].missed
    )
    assert first.inspected_malware == second.inspected_malware
    assert all(row.inspected == row.quota for row in first.rounds)
    np.testing.assert_array_equal(treatment.learners.weights, control.learners.weights)


def test_local_updates_require_a_separate_buffered_patrol_model() -> None:
    with pytest.raises(ValueError, match="separate buffered learner"):
        run_request(Method.LOGO, options=run_options(updates=UpdateRule.LOCAL))
    with pytest.raises(ValueError, match="separate buffered learner"):
        run_request(options=run_options(updates=UpdateRule.LOCAL, pursuit=PursuitRule.SHARED_MODEL))


def test_online_feedback_keeps_selection_and_learning_fixed() -> None:
    shorten_study()
    setup = small_setup()
    fixed = finished_run(run_request(attack=Attack.OPPORTUNISTIC), setup)
    options = run_options(calibration=CalibrationRule.ONLINE_CURVED)
    online = finished_run(run_request(attack=Attack.OPPORTUNISTIC, options=options), setup)
    np.testing.assert_array_equal(fixed.learners.weights, online.learners.weights)
    np.testing.assert_array_equal(fixed.learners.separate, online.learners.separate)
    before, after = fixed.finish(), online.finish()
    for first, second in zip(before.rounds, after.rounds, strict=True):
        assert first.inspected_novel == second.inspected_novel
        assert first.inspected == second.inspected
    assert before.stream_false_positive_rate != after.stream_false_positive_rate


def test_online_feedback_cannot_use_verdicts_due_after_the_horizon() -> None:
    shorten_study(rounds=6)
    setup = small_setup()
    delayed = run_options(verdict_delay=7)
    online = run_options(verdict_delay=7, calibration=CalibrationRule.ONLINE_CURVED)
    fixed = finished_run(run_request(options=delayed), setup)
    adjusted = finished_run(run_request(options=online), setup)
    assert adjusted.finish() == fixed.finish()
