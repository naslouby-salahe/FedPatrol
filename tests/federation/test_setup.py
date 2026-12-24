from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from fedpatrol.config import study_config
from fedpatrol.datasets.sites import PreparedDataset
from fedpatrol.federation.setup import (
    FederationSetup,
    data_digest,
    load_sites,
    set_up_federation,
)
from fedpatrol.paths import cached_arrays_path
from fedpatrol.types import (
    CachedStage,
    Concentration,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FamilyName,
    FamilySplit,
    FileDigest,
    InvalidValueError,
    LearnerRule,
    Seed,
    SiteCount,
)
from tests.support.federation import LAYOUT, rows_of, run_options, small_dataset, small_setup


def _with_changed_flow(prepared: PreparedDataset) -> PreparedDataset:
    first, *others = prepared.sites
    stream = first.stream.copy()
    stream[3, 0] += 1
    return replace(prepared, sites=(replace(first, stream=stream), *others))


def _set_up(
    prepared: PreparedDataset, families: FamilySplit = FamilySplit.VALIDATION
) -> FederationSetup:
    return set_up_federation(prepared, LAYOUT, Seed(1), families)


def _starting_points() -> int:
    folder = cached_arrays_path(CachedStage.STARTING_POINTS, FileDigest("any")).parent
    return len(list(folder.glob("*.npz")))


def test_no_flow_is_used_for_two_purposes() -> None:
    setup = small_setup()
    groups = [
        rows_of(*(site.bootstrap for site in setup.sites)),
        rows_of(*(site.threshold for site in setup.sites)),
        rows_of(*(site.stream for site in setup.sites)),
        rows_of(*(site.test for site in setup.sites)),
        rows_of(*(pool.flows for pool in setup.known.stream.values())),
        rows_of(*setup.known.evaluation.values()),
        rows_of(*(pool.flows for pool in setup.novel.stream.values())),
        rows_of(*setup.novel.evaluation.values()),
    ]
    everything: set[bytes] = set()
    for group in groups:
        assert not everything & group
        everything |= group
    assert all(groups)


def test_attack_rows_are_divided_by_the_configured_shares() -> None:
    setup = small_setup()
    for family, pool in setup.known.stream.items():
        assert (len(pool.flows), len(setup.known.evaluation[family])) == (24, 36)
    for family, pool in setup.novel.stream.items():
        assert (len(pool.flows), len(setup.novel.evaluation[family])) == (30, 30)


@pytest.mark.parametrize("families", list(FamilySplit))
def test_novel_families_follow_the_split_and_are_never_in_the_starting_labels(
    families: FamilySplit,
) -> None:
    prepared = small_dataset()
    setup = small_setup(families)
    is_final = families is FamilySplit.CONFIRMATION
    expected = prepared.test_families if is_final else prepared.validation_families
    assert tuple(setup.novel.stream) == expected
    allowed = rows_of(
        *(site.bootstrap for site in setup.sites),
        *(pool.flows for pool in setup.known.stream.values()),
    )
    for labelled in (*setup.first_labels, *setup.buffer_starts):
        assert rows_of(labelled.flows) <= allowed
        benign = rows_of(*(site.bootstrap for site in setup.sites))
        assert rows_of(labelled.flows[~labelled.labels]) <= benign
        assert not rows_of(labelled.flows[labelled.labels]) & benign


def test_the_first_model_never_depends_on_evaluation_calibration_or_novel_rows() -> None:
    prepared = small_dataset()
    novel = (*prepared.validation_families, *prepared.test_families)
    changed = replace(
        prepared,
        sites=tuple(
            replace(site, threshold=site.threshold + 1, stream=site.stream + 2, test=site.test + 3)
            for site in prepared.sites
        ),
        attacks={
            family: flows + 4 if family in novel else flows
            for family, flows in prepared.attacks.items()
        },
    )
    first, second = _set_up(prepared), _set_up(changed)
    np.testing.assert_array_equal(first.first_weights, second.first_weights)
    np.testing.assert_array_equal(first.codebook.centroids, second.codebook.centroids)
    assert _starting_points() == 2


def test_the_buffer_starts_with_a_few_benign_and_known_flows() -> None:
    start = study_config().federation.buffer_start
    for site, labelled in zip(small_setup().sites, small_setup().buffer_starts, strict=True):
        assert np.count_nonzero(~labelled.labels) == min(start.benign_flows, len(site.bootstrap))
        assert np.count_nonzero(labelled.labels) == start.known_flows


def test_the_starting_point_is_reused_for_the_same_data_and_rebuilt_for_one_changed_flow() -> None:
    prepared = small_dataset()
    first = _set_up(prepared)
    again = _set_up(prepared)
    np.testing.assert_array_equal(first.first_weights, again.first_weights)
    assert _starting_points() == 1
    changed = _with_changed_flow(prepared)
    assert data_digest(changed) != data_digest(prepared)
    _set_up(changed)
    assert _starting_points() == 2


def test_the_digest_covers_attacks_family_roles_and_nothing_random() -> None:
    prepared = small_dataset()
    digest = data_digest(prepared)
    assert digest == data_digest(small_dataset())
    family = prepared.test_families[0]
    attacks = {**prepared.attacks, family: prepared.attacks[family][:-1]}
    assert data_digest(replace(prepared, attacks=attacks)) != digest
    assert data_digest(replace(prepared, test_families=prepared.test_families[1:])) != digest


def test_layouts_and_datasets_that_do_not_fit_are_refused() -> None:
    strange = LAYOUT.model_copy(
        update={
            "dataset": Dataset.NBAIOT,
            "concentration": Concentration(1),
            "site_count": SiteCount(8),
        }
    )
    with pytest.raises(ConfigurationError, match="no sites laid out"):
        load_sites(strange, Seed(1))
    with pytest.raises(InvalidValueError, match="was given for"):
        set_up_federation(small_dataset(), strange, Seed(1), FamilySplit.VALIDATION)
    without = replace(small_dataset(), validation_families=())
    with pytest.raises(DataIntegrityError, match="lacks known"):
        _set_up(without)
    assert FamilyName("ddos") in small_dataset().attacks


@pytest.mark.parametrize("learner", list(LearnerRule))
def test_proximal_training_cannot_be_combined_with_late_verdicts(learner: LearnerRule) -> None:
    assert run_options(learner=learner).learner is learner
    if learner in {LearnerRule.PROXIMAL, LearnerRule.PROXIMAL_REPLAY}:
        with pytest.raises(ValidationError, match="current window"):
            run_options(learner=learner, verdict_delay=1)
    else:
        assert run_options(learner=learner, verdict_delay=1).verdict_delay == 1
