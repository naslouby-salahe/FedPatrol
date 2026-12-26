from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.evaluation.outcomes import DetectionQuality
from fedpatrol.federation.assessment import (
    TrainedModel,
    assess_centralized,
    assess_models,
    evaluation_queries,
)
from fedpatrol.federation.setup import FederationSetup
from fedpatrol.types import Attack, Method
from tests.support.federation import SITES, rows_of, run_request, small_setup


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
        assert quality.model_dump(exclude={"evader_detection"}) == pytest.approx(
            alone.model_dump(exclude={"evader_detection"}), abs=0.02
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
