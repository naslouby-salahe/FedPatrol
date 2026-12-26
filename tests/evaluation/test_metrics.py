import dataclasses

import numpy as np
import pytest

from fedpatrol.evaluation.metrics import SiteScores, measure_detection
from fedpatrol.types import FamilyName, InvalidValueError

WORM = FamilyName("worm")
SCAN = FamilyName("scan")
RAMP = np.arange(1, 201, dtype=np.float64)


def site(offset: float = 0) -> SiteScores:
    return SiteScores(
        threshold_scores=RAMP + offset,
        test_scores=RAMP + offset,
        family_scores={
            WORM: np.array([500.0, 195.0, 0.0, 0.0]) + offset,
            SCAN: np.array([500.0, 500.0, 195.0, 0.0]) + offset,
        },
        known_scores=np.array([500.0, 500.0, 500.0, 0.0]) + offset,
        evader_scores={},
        target_rate=None,
        exposed_families=None,
    )


def test_a_single_site_matches_hand_computed_values() -> None:
    quality = measure_detection([site()])
    assert quality.false_positive_rate == pytest.approx(9 / 200)
    assert quality.strict_false_positive_rate == pytest.approx(1 / 200)
    assert quality.novel_detection == pytest.approx((2 / 4 + 3 / 4) / 2)
    assert quality.strict_novel_detection == pytest.approx((1 / 4 + 2 / 4) / 2)
    assert quality.matched_detection == pytest.approx((2 / 4 + 3 / 4) / 2)
    assert quality.strict_matched_detection == pytest.approx((1 / 4 + 2 / 4) / 2)
    assert quality.weakest_family_detection == pytest.approx(2 / 4)
    assert quality.known_detection == pytest.approx(3 / 4)
    assert quality.pooled_matched_detection == quality.matched_detection
    assert quality.evader_detection is None


def test_ranking_measures_match_hand_computed_values() -> None:
    scores = dataclasses.replace(
        site(),
        test_scores=np.array([1.0, 2.0, 3.0, 4.0]),
        family_scores={WORM: np.array([5.0, 2.5])},
    )
    quality = measure_detection([scores])
    assert quality.ranking_quality == pytest.approx((4 + 2) / 8)
    assert quality.precision_quality == pytest.approx((1 + 2 / 4) / 2)


def test_each_site_is_judged_by_its_own_threshold() -> None:
    alone = measure_detection([site()])
    shifted = measure_detection([site(), site(1000)])
    assert shifted.novel_detection == alone.novel_detection
    assert shifted.matched_detection == alone.matched_detection
    assert shifted.false_positive_rate == alone.false_positive_rate
    assert shifted.pooled_matched_detection != alone.pooled_matched_detection


def test_sites_count_equally_whatever_their_size() -> None:
    blind = dataclasses.replace(site(), family_scores={WORM: np.zeros(4000), SCAN: np.zeros(4000)})
    quality = measure_detection([site(), blind])
    assert quality.novel_detection == pytest.approx(measure_detection([site()]).novel_detection / 2)


def test_evaders_are_averaged_over_families_and_sites() -> None:
    first = dataclasses.replace(
        site(), evader_scores={WORM: np.array([500.0, 0.0]), SCAN: np.array([0.0])}
    )
    second = dataclasses.replace(site(), evader_scores={WORM: np.array([500.0])})
    assert measure_detection([first, second]).evader_detection == pytest.approx((0.25 + 1) / 2)
    assert measure_detection([first, site()]).evader_detection == pytest.approx(0.25)


def test_operating_thresholds_ignore_test_and_malicious_scores() -> None:
    changed = dataclasses.replace(
        site(),
        test_scores=np.full(50, 1e6),
        known_scores=np.full(5, -1e6),
        family_scores={**site().family_scores, SCAN: np.full(9, 1e6)},
    )
    kept = {WORM: site().family_scores[WORM]}
    before = measure_detection([dataclasses.replace(site(), family_scores=kept)])
    after = measure_detection([dataclasses.replace(changed, family_scores=kept)])
    assert after.novel_detection == before.novel_detection
    assert after.strict_novel_detection == before.strict_novel_detection
    assert after.false_positive_rate == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"test_scores": np.empty(0)},
        {"known_scores": np.empty(0)},
        {"family_scores": {}},
        {"family_scores": {WORM: np.empty(0)}},
        {"threshold_scores": np.empty(0)},
    ],
)
def test_missing_scores_are_rejected(changes: dict[str, np.ndarray]) -> None:
    with pytest.raises(InvalidValueError):
        measure_detection([dataclasses.replace(site(), **changes)])


def test_detection_needs_a_site() -> None:
    with pytest.raises(InvalidValueError, match="without sites"):
        measure_detection([])


def test_rounding_never_lifts_a_perfect_ranking_above_one() -> None:
    for count in range(1, 60):
        family = {WORM: RAMP[:count] + 1000}
        quality = measure_detection([dataclasses.replace(site(), family_scores=family)])
        for ranking in (quality.ranking_quality, quality.precision_quality):
            assert ranking <= 1
            assert ranking == pytest.approx(1)


def test_exposure_split_separates_attacked_sites_from_unexposed_peers() -> None:
    exposed = dataclasses.replace(site(), exposed_families=frozenset({WORM}))
    quality = measure_detection([exposed])
    assert quality.attacked_site_detection == pytest.approx(2 / 4)
    assert quality.unexposed_peer_detection == pytest.approx(3 / 4)
