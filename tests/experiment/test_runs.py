from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest

from fedpatrol.config import study_config
from fedpatrol.datasets.sites import PreparedDataset
from fedpatrol.evaluation.outcomes import RunCondition
from fedpatrol.experiment import runs
from fedpatrol.experiment.runs import (
    WorkUnit,
    complete_units,
    completed_units,
    compute_unit,
    identify_units,
    unit_inputs,
)
from fedpatrol.federation.setup import RunOptions, SiteLayout, data_digest, standard_options
from fedpatrol.runtime.storage import fingerprint
from fedpatrol.types import (
    Attack,
    Concentration,
    DataIntegrityError,
    Dataset,
    FamilySplit,
    FileDigest,
    InvalidValueError,
    LogEvent,
    Method,
    OperationName,
    Seed,
    Setting,
    SiteCount,
)
from tests.support.federation import LAYOUT, run_options, shorten_study, small_dataset
from tests.support.raw_data import every_host_flow, write_hosts
from tests.support.run_log import logged
from tests.support.workspace import (
    REPOSITORY_STUDY,
    runtime_text,
    write_runtime_config,
    write_study_config,
)

COMPARED = (Method.LOCAL_PATROL, Method.FEDPATROL)


def _unit(
    seed: int = 1,
    methods: tuple[Method, ...] = COMPARED,
    options: RunOptions | None = None,
    layout: SiteLayout = LAYOUT,
) -> WorkUnit:
    return WorkUnit(
        layout=layout,
        attack=Attack.CAMOUFLAGE,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        condition=RunCondition(setting=Setting.UNCHANGED, level=None),
        options=options or standard_options(),
        methods=methods,
    )


def _write_hosts() -> None:
    roles = study_config().datasets.families[Dataset.TON_IOT]
    write_hosts(every_host_flow((*roles.known, *roles.validation, *roles.test)))


def _units_computed() -> int:
    name = "fedpatrol.experiment.runs.compute_unit"
    return sum(item["operation"] == name for item in logged(LogEvent.OPERATION_FINISHED))


def _use(monkeypatch: pytest.MonkeyPatch, prepared: PreparedDataset) -> FileDigest:
    def load(_layout: SiteLayout, _seed: Seed) -> PreparedDataset:
        return prepared

    monkeypatch.setattr(runs, "load_sites", load)
    return data_digest(prepared)


def test_every_method_of_a_unit_gets_its_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    shorten_study()
    digest = _use(monkeypatch, small_dataset())
    methods = (Method.CENTRALIZED_TREES, *COMPARED, Method.STATIC_MODEL)
    unit = _unit(methods=methods)
    result = compute_unit(unit_inputs(unit, digest))
    assert result.unit == unit
    assert tuple(outcome.method for outcome in result.outcomes) == methods
    centralized, *federated = result.outcomes
    assert centralized.inspection is None
    for outcome in federated:
        assert outcome.inspection is not None
        assert outcome.inspection.largest_budget_violation == 0
        assert (outcome.seed, outcome.attack) == (unit.seed, unit.attack)


def test_a_method_does_not_depend_on_the_others_in_its_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study()
    write_runtime_config(runtime_text({"models_per_batch": 1}))
    digest = _use(monkeypatch, small_dataset())
    together = compute_unit(unit_inputs(_unit(), digest)).outcomes
    alone = compute_unit(unit_inputs(_unit(methods=(Method.FEDPATROL,)), digest)).outcomes
    assert together[1:] == alone


def test_data_that_changed_during_the_study_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = small_dataset()
    digest = _use(monkeypatch, prepared)
    prepared.sites[0].stream[0, 0] += 1
    with pytest.raises(DataIntegrityError, match="changed while"):
        compute_unit(unit_inputs(_unit(), digest))


def test_one_changed_flow_or_setting_changes_the_cache_key() -> None:
    prepared, unit = small_dataset(), _unit()
    key = fingerprint(unit_inputs(unit, data_digest(prepared)))
    assert fingerprint(unit_inputs(unit, data_digest(small_dataset()))) == key
    site = prepared.sites[-1]
    test = site.test.copy()
    test[-1, -1] += 1e-3
    changed = replace(prepared, sites=(*prepared.sites[:-1], replace(site, test=test)))
    assert fingerprint(unit_inputs(unit, data_digest(changed))) != key
    assert fingerprint(unit_inputs(_unit(seed=2), data_digest(prepared))) != key


def _key_after_changing(line: str) -> FileDigest:
    assert REPOSITORY_STUDY.count(f" {line}\n") == 1
    name, _, value = line.partition(": ")
    changed = f"{name}: {float(value) / 2 if '.' in value else int(value) + 1}"
    write_study_config(REPOSITORY_STUDY.replace(f" {line}\n", f" {changed}\n"))
    return fingerprint(unit_inputs(_unit(), FileDigest("data")))


@pytest.mark.parametrize(
    "line",
    [
        "partition_seed: 41",
        "window_flows: 300",
        "top_score_share: 0.70",
        "smallest_spread: 1.0e-6",
        "core_share: 0.95",
        "fewest_malicious: 1",
        "hot_share: 0.5",
        "floor_share: 0.3",
        "hidden_width: 128",
        "strict_false_positive_rate: 0.01",
        "rounds: 20",
    ],
)
def test_a_changed_scientific_setting_changes_the_cache_key(line: str) -> None:
    key = fingerprint(unit_inputs(_unit(), FileDigest("data")))
    assert _key_after_changing(line) != key


@pytest.mark.parametrize("line", ["resampling_seed: 0", "marker_size: 5"])
def test_a_reporting_setting_keeps_the_cache_key(line: str) -> None:
    key = fingerprint(unit_inputs(_unit(), FileDigest("data")))
    assert _key_after_changing(line) == key


def test_only_mixed_sites_are_drawn_again_for_every_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared, seeds = small_dataset(), list[Seed]()

    def load(_layout: SiteLayout, seed: Seed) -> PreparedDataset:
        seeds.append(seed)
        return prepared

    monkeypatch.setattr(runs, "load_sites", load)
    mixed = SiteLayout(
        dataset=Dataset.TON_IOT, concentration=Concentration(0.5), site_count=SiteCount(8)
    )
    for layout in (LAYOUT, mixed):
        with pytest.raises(DataIntegrityError):
            compute_unit(unit_inputs(_unit(seed=3, layout=layout), FileDigest("other")))
    assert seeds == [study_config().experiments.development_seeds[0], 3]


def test_parallel_workers_give_the_results_of_one_process() -> None:
    shorten_study()
    _write_hosts()
    units = [_unit(seed) for seed in (1, 2, 3)]
    parallel = complete_units(units)
    assert _units_computed() == 3
    assert parallel == tuple(compute_unit(inputs) for inputs in identify_units(units))


def _one_by_one[Item, Result](
    operation: Callable[[Item], Result], items: Sequence[Item], _label: OperationName
) -> tuple[Result, ...]:
    return tuple(operation(item) for item in items)


def test_an_interrupted_study_computes_only_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shorten_study()
    _ = _use(monkeypatch, small_dataset())
    monkeypatch.setattr(runs, "run_in_processes", _one_by_one)
    wanted = [_unit(1), _unit(2)]
    with pytest.raises(InvalidValueError, match="99 dishonest"):
        complete_units([_unit(1), _unit(options=run_options(dishonest_sites=99)), _unit(2)])
    assert [result.unit for result in completed_units(wanted)] == [_unit(1)]
    assert _units_computed() == 1
    assert [result.unit for result in complete_units(wanted)] == wanted
    assert _units_computed() == 2


def test_a_unit_may_hold_only_centralized_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    shorten_study()
    digest = _use(monkeypatch, small_dataset())
    (outcome,) = compute_unit(
        unit_inputs(_unit(methods=(Method.CENTRALIZED_TREES,)), digest)
    ).outcomes
    assert (outcome.method, outcome.inspection) == (Method.CENTRALIZED_TREES, None)
