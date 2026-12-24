import numpy as np
import pytest

from fedpatrol.attacks.campaigns import (
    burst_arrivals,
    camouflaged_rows,
    observe_credit,
    schedule_campaigns,
    steady_arrivals,
)
from fedpatrol.config import study_config
from fedpatrol.core.game import coverage_credit
from fedpatrol.types import DetectionStrength, FamilyName, RoundIndex, SiteCount

FAMILIES = tuple(FamilyName(name) for name in ("scanning", "backdoor", "ransomware"))
KNOWN = (FamilyName("ddos"), FamilyName("injection"))


@pytest.mark.parametrize(
    ("sites", "victims"), [(1, 1), (2, 1), (3, 1), (5, 2), (7, 2), (8, 4), (78, 4)]
)
def test_campaigns_start_early_at_a_limited_number_of_distinct_sites(
    sites: int, victims: int
) -> None:
    starts: set[int] = set()
    for seed in range(60):
        campaigns = schedule_campaigns(FAMILIES, SiteCount(sites), np.random.default_rng(seed))
        assert tuple(campaign.family for campaign in campaigns) == FAMILIES
        for campaign in campaigns:
            starts.add(campaign.start)
            assert len(set(campaign.victims)) == len(campaign.victims) == victims
            assert list(campaign.victims) == sorted(campaign.victims)
            assert max(campaign.victims) < sites
    assert starts == {2, 3, 4, 5}


def test_the_schedule_depends_only_on_its_generator() -> None:
    first, again, other = (
        schedule_campaigns(FAMILIES, SiteCount(12), np.random.default_rng(seed))
        for seed in (3, 3, 4)
    )
    assert first == again
    assert first != other


def test_a_burst_floods_known_attacks_and_multiplies_novel_flows() -> None:
    steady = steady_arrivals()
    assert (steady.benign, steady.per_campaign, steady.known) == (300, 3, 0)
    assert steady.known_family is None
    for index in (0, 3, 8, 19):
        assert burst_arrivals(RoundIndex(index), KNOWN) == steady
    for index in (4, 5, 6, 7):
        burst = burst_arrivals(RoundIndex(index), KNOWN)
        assert (burst.benign, burst.known) == (210, 90)
        assert burst.per_campaign == 5 * steady.per_campaign
        assert burst.known_family == KNOWN[index % 2]


def test_camouflage_keeps_the_least_covered_rows() -> None:
    generator = np.random.default_rng(0)
    cells = generator.integers(0, 10, size=1000)
    credit = generator.random(10)
    kept = camouflaged_rows(cells, credit, generator)
    dropped = np.setdiff1d(np.arange(1000), kept)
    assert len(kept) == len(np.unique(kept)) == 150
    assert credit[cells[kept]].max() <= credit[cells[dropped]].min()


@pytest.mark.parametrize(("rows", "kept"), [(0, 0), (1, 1), (25, 25), (26, 25), (167, 26)])
def test_camouflage_keeps_enough_rows_of_small_families(rows: int, kept: int) -> None:
    chosen = camouflaged_rows(np.zeros(rows, dtype=np.int64), np.zeros(4), np.random.default_rng(0))
    assert len(chosen) == len(np.unique(chosen)) == kept


def test_camouflage_breaks_ties_between_equally_covered_rows_at_random() -> None:
    cells = np.repeat(np.arange(4), 250)
    credit = np.array([0.0, 0.0, 1.0, 1.0])
    generator = np.random.default_rng(1)
    counts = np.zeros(1000)
    for _ in range(400):
        counts[camouflaged_rows(cells, credit, generator)] += 1
    assert not np.any(counts[500:])
    assert np.all(np.abs(counts[:500] / 400 - 0.3) < 0.12)


def test_the_attacker_averages_the_credit_seen_so_far() -> None:
    strength = DetectionStrength(0.25)
    rates = np.array([[0.0, 0.1, 1.0], [0.0, 0.4, 1.0]])
    current = coverage_credit(rates, strength).sum(axis=0)
    first = observe_credit(None, rates, strength)
    np.testing.assert_allclose(first, current)
    later = observe_credit(first, np.zeros_like(rates), strength)
    memory = study_config().attacks.camouflage.credit_memory
    np.testing.assert_allclose(later, memory * current)
    assert first[0] < first[1] < first[2]
