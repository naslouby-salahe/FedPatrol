import numpy as np
import pytest

from fedpatrol.learning.network import initial_weights, score_batch
from fedpatrol.types import FeatureCount, FlowMatrix, InvalidValueError, Seed
from tests.support.models import (
    FEATURES,
    forward,
    fresh_model,
    fresh_models,
    labelled_flows,
    reference_network,
    score_flows,
)


def flows_of(count: int) -> FlowMatrix:
    return labelled_flows(count, seed=count).flows


def test_a_model_has_the_specified_number_of_parameters() -> None:
    assert len(initial_weights(FeatureCount(43), Seed(0))) == 128 * 43 + 4609


def test_initial_weights_follow_the_library_defaults() -> None:
    import torch
    from torch.nn.utils import parameters_to_vector

    torch.default_generator.manual_seed(7)
    expected = parameters_to_vector(reference_network().parameters())
    np.testing.assert_allclose(
        initial_weights(FEATURES, Seed(7)), expected.detach().numpy(), atol=1e-7
    )


def test_initial_weights_ignore_and_preserve_global_random_state() -> None:
    import torch

    state = torch.random.get_rng_state()
    first = initial_weights(FEATURES, Seed(1))
    assert torch.equal(state, torch.random.get_rng_state())
    torch.default_generator.manual_seed(99)
    np.testing.assert_array_equal(first, initial_weights(FEATURES, Seed(1)))
    assert not np.array_equal(first, initial_weights(FEATURES, Seed(2)))


def test_scores_match_an_ordinary_network() -> None:
    import torch

    weights, flows = fresh_model(3), flows_of(700)
    network = reference_network(weights)
    embeddings = forward(network[:-1], torch.tensor(flows))
    logits = forward(network[-1:], embeddings)
    scores = score_flows(weights, flows)
    np.testing.assert_allclose(scores.logits, logits.detach().numpy()[:, 0], atol=5e-6)
    np.testing.assert_allclose(scores.embeddings, embeddings.detach().numpy(), atol=5e-6)


def test_batched_scores_match_scoring_alone() -> None:
    flows = [flows_of(count) for count in (20, 173, 0, 50, 101)]
    together = score_batch(fresh_models(5), flows)
    for seed, (rows, scores) in enumerate(zip(flows, together, strict=True)):
        alone = score_flows(fresh_model(seed), rows)
        assert scores.logits.shape == (len(rows),)
        assert scores.embeddings.shape == (len(rows), 32)
        np.testing.assert_allclose(scores.logits, alone.logits, atol=2e-6)
        np.testing.assert_allclose(scores.embeddings, alone.embeddings, atol=5e-6)


def test_every_model_needs_its_own_flows() -> None:
    with pytest.raises(InvalidValueError, match="2 models cannot score 1"):
        score_batch(fresh_models(2), [flows_of(4)])


def test_equal_length_batching_is_exact_and_handles_empty_input() -> None:
    assert score_batch(np.empty((0, len(fresh_model())), dtype=np.float32), []) == ()
    flows = [flows_of(32), flows_of(32), flows_of(0), flows_of(32)]
    models = fresh_models(4)
    batched = score_batch(models, flows)
    for index, (rows, entry) in enumerate(zip(flows, batched, strict=True)):
        alone = score_flows(fresh_model(index), rows)
        np.testing.assert_array_equal(entry.logits, alone.logits)
        np.testing.assert_array_equal(entry.embeddings, alone.embeddings)


def test_logits_are_finite_for_extreme_inputs() -> None:
    flows = np.full((3, FEATURES), 10, dtype=np.float32)
    scores = score_flows(fresh_model(), flows)
    assert np.isfinite(scores.logits).all()
