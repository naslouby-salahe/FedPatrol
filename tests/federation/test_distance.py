from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from fedpatrol.attacks import BlendedFlows, BlendingJob
from fedpatrol.federation import rounds
from fedpatrol.federation.distance import distance_bonus
from fedpatrol.types import Attack, ModelBatch
from tests.support import run_options, run_request, small_setup


def test_distance_uses_the_fifth_nearest_benign_example_and_caps_the_gain() -> None:
    reference = np.array([[0], [0], [0], [0], [2], [20]], dtype=np.float32)
    rows = np.array([[0], [1], [0], [0], [100]], dtype=np.float32)
    scores = np.array([0, 0, -1.5, -2, 2], dtype=np.float64)
    bonus = distance_bonus(reference, rows, scores)
    np.testing.assert_allclose(bonus, [np.log(2), 0, np.log(2) / 2, 0, 2])
    assert not distance_bonus(reference[:4], rows, scores).any()
    assert not distance_bonus(reference, rows, np.full(len(rows), -3.0)).any()


def test_distance_keeps_the_local_pool_and_diagnostic_rows_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = small_setup()
    sites = tuple(
        replace(
            site,
            bootstrap=np.full_like(site.bootstrap, center),
            threshold=np.full_like(site.threshold, center),
            test=np.full_like(site.test, center),
        )
        for site, center in zip(setup.sites[:2], (0, 10), strict=True)
    )
    novel = {
        name: np.full_like(rows, center)
        for (name, rows), center in zip(setup.novel.evaluation.items(), (0, 10), strict=True)
    }
    setup = replace(setup, sites=sites, novel=replace(setup.novel, evaluation=novel))

    def diagnostic_rows(
        _models: Sequence[ModelBatch], jobs: Sequence[BlendingJob]
    ) -> tuple[BlendedFlows, ...]:
        return tuple(
            BlendedFlows(np.full_like(job.flows, center), np.zeros(len(job.flows), dtype=bool))
            for job, center in zip(jobs, (20, 0, 10, -10), strict=True)
        )

    monkeypatch.setattr(rounds, "hug_boundary", diagnostic_rows)
    models = [
        rounds.TrainedModel(
            run_request(
                attack=Attack.BOUNDARY, options=run_options(anchor_share=0.0, distance_share=share)
            ),
            setup,
            np.zeros_like(setup.first_weights),
            np.random.default_rng(0),
            None,
            None,
            None,
        )
        for share in (1.0, 0.0)
    ]
    active, disabled = rounds.assess_models(models)
    first, second = novel
    found = {(row.site, row.family): (row.matched, row.evader_matched) for row in active.families}
    assert found == {
        (0, first): (0, len(novel[first])),
        (0, second): (len(novel[second]), 0),
        (1, first): (len(novel[first]), 0),
        (1, second): (0, len(novel[second])),
    }
    assert all(row.matched == row.evader_matched == 0 for row in disabled.families)
