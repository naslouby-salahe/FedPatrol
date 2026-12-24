from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from fedpatrol.paths import cached_arrays_path, cached_record_path
from fedpatrol.runtime.reuse import (
    cached_records,
    results_bound_to_code,
    reuse,
    reuse_arrays,
    reuse_many,
)
from fedpatrol.runtime.storage import fingerprint
from fedpatrol.types import (
    ArrayName,
    CachedStage,
    FedPatrolError,
    FileDigest,
    FrozenRecord,
    LogEvent,
    Seed,
    Share,
    StoredArray,
)
from tests.support.run_log import logged

STAGE = CachedStage.OUTCOMES


class _Inputs(FrozenRecord):
    seed: Seed
    share: Share


class _Result(FrozenRecord):
    score: Share


def _inputs(seed: int = 1, share: float = 0.5) -> _Inputs:
    return _Inputs(seed=Seed(seed), share=Share(share))


class _Counter:
    def __init__(self) -> None:
        self.computed: list[int] = []

    def one(self) -> _Result:
        self.computed.append(1)
        return _Result(score=Share(0.25))

    def many(self, inputs: Sequence[_Inputs]) -> Iterator[_Result]:
        for item in inputs:
            self.computed.append(item.seed)
            yield _Result(score=Share(item.seed / 10))

    def arrays(self) -> dict[ArrayName, StoredArray]:
        self.computed.append(1)
        return {
            ArrayName("weights"): np.arange(6, dtype=np.float32).reshape(2, 3),
            ArrayName("mask"): np.array([True, False]),
        }


def test_a_second_call_reads_the_stored_record() -> None:
    counter = _Counter()
    first = reuse(STAGE, _inputs(), _Result, counter.one)
    assert reuse(STAGE, _inputs(), _Result, counter.one) == first
    assert len(counter.computed) == 1
    assert len(logged(LogEvent.RESULT_REUSED)) == 1


@pytest.mark.parametrize("changed", [_inputs(seed=2), _inputs(share=0.51)])
def test_changing_an_input_or_a_setting_computes_again(changed: _Inputs) -> None:
    counter = _Counter()
    reuse(STAGE, _inputs(), _Result, counter.one)
    reuse(STAGE, changed, _Result, counter.one)
    assert len(counter.computed) == 2


@pytest.mark.parametrize("content", [b"", b'{"score": 0.2', b'{"score": 7}', b"\xff\x00"])
def test_a_damaged_record_is_logged_and_rebuilt(content: bytes) -> None:
    counter = _Counter()
    first = reuse(STAGE, _inputs(), _Result, counter.one)
    cached_record_path(STAGE, fingerprint(_inputs())).write_bytes(content)
    assert reuse(STAGE, _inputs(), _Result, counter.one) == first
    assert len(counter.computed) == 2
    (warning,) = logged(LogEvent.RESULT_UNREADABLE)
    assert warning["level"] == "warning"
    assert reuse(STAGE, _inputs(), _Result, counter.one) == first
    assert len(counter.computed) == 2


def test_published_results_depend_on_the_code_and_drafts_do_not() -> None:
    counter = _Counter()
    for digest in ("a", "b", "a"):
        with results_bound_to_code(FileDigest(digest)):
            reuse(STAGE, _inputs(), _Result, counter.one)
    assert len(counter.computed) == 2
    reuse(STAGE, _inputs(), _Result, counter.one)
    reuse(STAGE, _inputs(), _Result, counter.one)
    assert len(counter.computed) == 3


def test_only_the_absent_records_of_a_batch_are_computed() -> None:
    counter = _Counter()
    reuse_many(STAGE, [_inputs(2)], _Result, counter.many)
    results = reuse_many(STAGE, [_inputs(3), _inputs(2), _inputs(1)], _Result, counter.many)
    assert counter.computed == [2, 3, 1]
    assert [result.score for result in results] == [0.3, 0.2, 0.1]
    reuse_many(STAGE, [_inputs(1), _inputs(3)], _Result, counter.many)
    assert counter.computed == [2, 3, 1]


def test_a_stopped_batch_continues_where_it_stopped() -> None:
    counter = _Counter()

    def interrupted(inputs: Sequence[_Inputs]) -> Iterator[_Result]:
        yield from counter.many(inputs[:2])
        raise FedPatrolError("stopped")

    wanted = [_inputs(seed) for seed in range(1, 5)]
    with pytest.raises(FedPatrolError, match="stopped"):
        reuse_many(STAGE, wanted, _Result, interrupted)
    assert [item.score for item in cached_records(STAGE, wanted, _Result)] == [0.1, 0.2]
    reuse_many(STAGE, wanted, _Result, counter.many)
    assert counter.computed == [1, 2, 3, 4]


def test_a_batch_that_returns_too_few_records_is_an_error() -> None:
    counter = _Counter()
    with pytest.raises(ValueError, match="shorter"):
        reuse_many(STAGE, [_inputs(1), _inputs(2)], _Result, lambda items: counter.many(items[:1]))


def test_arrays_keep_their_names_types_and_values() -> None:
    counter = _Counter()
    first = reuse_arrays(STAGE, _inputs(), counter.arrays)
    second = reuse_arrays(STAGE, _inputs(), counter.arrays)
    assert len(counter.computed) == 1
    assert list(second) == ["weights", "mask"]
    for name, array in first.items():
        assert second[name].dtype == array.dtype
        assert np.array_equal(second[name], array)


def _truncated(content: bytes) -> bytes:
    return content[: len(content) // 2]


def _flipped(content: bytes) -> bytes:
    middle = content.index(b"weights") + 180
    return content[:middle] + bytes([content[middle] ^ 255]) + content[middle + 1 :]


def _emptied(content: bytes) -> bytes:
    return content[:0]


@pytest.mark.parametrize("damage", [_truncated, _flipped, _emptied])
def test_damaged_arrays_are_logged_and_rebuilt(damage: Callable[[bytes], bytes]) -> None:
    counter = _Counter()
    reuse_arrays(STAGE, _inputs(), counter.arrays)
    path = cached_arrays_path(STAGE, fingerprint(_inputs()))
    intact = path.read_bytes()
    path.write_bytes(damage(intact))
    reuse_arrays(STAGE, _inputs(), counter.arrays)
    assert len(counter.computed) == 2
    assert len(logged(LogEvent.RESULT_UNREADABLE)) == 1
    assert path.read_bytes() == intact


def test_an_interrupted_write_is_never_taken_for_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _Counter()

    def stop(_source: Path, _target: Path) -> Path:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            reuse_arrays(STAGE, _inputs(), counter.arrays)
    path = cached_arrays_path(STAGE, fingerprint(_inputs()))
    assert not list(path.parent.iterdir())
    path.with_name(f"{path.name}.123.partial").write_bytes(b"half")
    reuse_arrays(STAGE, _inputs(), counter.arrays)
    assert len(counter.computed) == 2
    assert not logged(LogEvent.RESULT_UNREADABLE)
