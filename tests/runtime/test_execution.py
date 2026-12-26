import hashlib
import json
import multiprocessing
import os
import signal
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Timer

import numpy as np
import psutil
import pytest
from pydantic import field_serializer
from pydantic_core import PydanticSerializationError
from typer.testing import CliRunner

from fedpatrol.cli import app
from fedpatrol.config import study_config
from fedpatrol.paths import (
    cached_arrays_path,
    cached_record_path,
)
from fedpatrol.runtime.execution import (
    code_binding,
    file_digest,
    fingerprint,
    monitored_resources,
    read_record,
    results_bound_to_code,
    reuse,
    reuse_arrays,
    run_in_processes,
    write_record,
)
from fedpatrol.runtime.logs import (
    emit,
    stage,
    step,
    timed_run,
)
from fedpatrol.types import (
    ArrayName,
    CachedStage,
    ConfigurationError,
    DataIntegrityError,
    FailureDetail,
    FedPatrolError,
    FileDigest,
    FileName,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
    OperationName,
    Seed,
    Share,
    StoredArray,
    ThreadLimit,
    WorkerLostError,
)
from tests.support import (
    REPOSITORY_STUDY,
    logged,
    runtime_text,
    write_runtime_config,
    write_study_config,
)


class _Note(FrozenRecord):
    dataset: FileName


class _Unserializable(FrozenRecord):
    dataset: FileName

    @field_serializer("dataset")
    def refuse(self, _value: FileName) -> FileName:
        raise ValueError("cannot serialize")


def test_file_digest_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    target = tmp_path / "payload"
    target.write_bytes(b"abc")
    assert file_digest(target) == hashlib.sha256(b"abc").hexdigest()


def test_record_is_written_into_a_new_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))
    assert read_record(target, _Note).dataset == "first"
    assert list(target.parent.iterdir()) == [target]
    absent = target.with_name("absent.json")
    with pytest.raises(DataIntegrityError, match="Cannot read"):
        _ = read_record(absent, _Note)


def test_failed_write_keeps_the_first_record_and_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "records" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))

    def refuse(_source: Path, _target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    second = _Note(dataset=FileName("second"))
    with pytest.raises(OSError, match="disk full"):
        write_record(target, second)
    assert _Note.model_validate_json(target.read_bytes()).dataset == "first"
    assert list(target.parent.iterdir()) == [target]


def test_record_that_cannot_be_serialized_leaves_nothing_behind(tmp_path: Path) -> None:
    target = tmp_path / "records" / "note.json"
    record = _Unserializable(dataset=FileName("first"))
    with pytest.raises(PydanticSerializationError):
        write_record(target, record)
    assert not (tmp_path / "records").exists()


def test_written_records_follow_the_usual_file_permissions() -> None:
    mask = os.umask(0o022)
    try:
        target = Path("records") / "record.json"
        write_record(target, _Note(dataset=FileName("sample")))
    finally:
        _ = os.umask(mask)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert list(target.parent.iterdir()) == [target]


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


def test_measured_captures_survive_a_change_elsewhere_in_the_code() -> None:
    counter = _Counter()
    reuse_arrays(CachedStage.CAPTURES, _inputs(), counter.arrays)
    for digest in ("a", "b"):
        with results_bound_to_code(FileDigest(digest)):
            reuse_arrays(CachedStage.CAPTURES, _inputs(), counter.arrays)
    assert len(counter.computed) == 1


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
        inputs = _inputs()
        with pytest.raises(KeyboardInterrupt):
            reuse_arrays(STAGE, inputs, counter.arrays)
    path = cached_arrays_path(STAGE, fingerprint(_inputs()))
    assert not list(path.parent.iterdir())
    path.with_name(f"{path.name}.123.partial").write_bytes(b"half")
    reuse_arrays(STAGE, _inputs(), counter.arrays)
    assert len(counter.computed) == 2
    assert not logged(LogEvent.RESULT_UNREADABLE)


COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _started() -> dict[str, str]:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    records: list[dict[str, str]] = [
        json.loads(line) for line in result.output.splitlines() if line.startswith("{")
    ]
    (started,) = [item for item in records if item["event"] == LogEvent.RUN_STARTED]
    return started


def _git(files: dict[str, str]) -> None:
    for name, text in files.items():
        target = Path(".git") / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = target.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "files",
    [
        {"HEAD": "ref: refs/heads/main\n", "refs/heads/main": f"{COMMIT}\n"},
        {"HEAD": "ref: refs/heads/main\n", "packed-refs": f"# x\n{COMMIT} refs/heads/main\n"},
        {"HEAD": f"{COMMIT}\n"},
    ],
)
def test_every_run_names_the_commit_it_ran_from(files: dict[str, str]) -> None:
    _git(files)
    assert _started()["commit"] == COMMIT


@pytest.mark.parametrize(
    "files",
    [{}, {"HEAD": "ref: refs/heads/gone\n"}, {"HEAD": "ref: refs/heads/gone\n", "packed-refs": ""}],
)
def test_a_run_outside_a_known_commit_still_identifies_code_and_settings(
    files: dict[str, str],
) -> None:
    _git(files)
    started = _started()
    assert "commit" not in started
    assert len({started["code"], started["study_config"], started["runtime_config"]}) == 3


def test_changing_a_setting_changes_the_digest_of_that_file_only() -> None:
    before = _started()
    write_runtime_config(runtime_text({"calls_logged_in_full": 2}))
    after = _started()
    assert after["runtime_config"] != before["runtime_config"]
    assert (after["study_config"], after["code"]) == (before["study_config"], before["code"])


def test_a_run_ends_with_its_highest_resource_readings() -> None:
    write_runtime_config(runtime_text({"report_every_seconds": 0.01}))
    with monitored_resources():
        while len(logged(LogEvent.RESOURCE_SAMPLE)) < 2:
            pass
    (summary,) = logged(LogEvent.RESOURCE_SUMMARY)
    samples = [item["memory_gib"] for item in logged(LogEvent.RESOURCE_SAMPLE)]
    assert summary["memory_gib"] == max(samples)
    assert float(summary["memory_gib"]) > 0


def test_unreadable_counters_are_logged_and_do_not_stop_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_process() -> psutil.Process:
        raise psutil.AccessDenied(1)

    monkeypatch.setattr(psutil, "Process", no_process)
    with monitored_resources():
        pass
    details = [item["detail"] for item in logged(LogEvent.RESOURCE_UNREADABLE)]
    assert [detail.partition(":")[0] for detail in details] == ["psutil"]


LABEL = OperationName("squares")


@step
def _square(number: int) -> int:
    time.sleep(0.05 if number == 0 else 0)
    return number * number


@stage
def _refuse_three(number: int) -> int:
    if number == 3:
        raise FedPatrolError("three is refused")
    return number


def _surroundings(_item: int) -> dict[str, str]:
    return {
        **{limit: os.environ[limit] for limit in ThreadLimit},
        "process": f"{os.getpid()}",
        "torch": f"{'torch' in sys.modules}",
        "code": f"{code_binding()}",
    }


def _die_working(number: int) -> int:
    if number == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.1)
    return number


def _die_logging(number: int) -> int:
    if number == 0:
        detail = FailureDetail("x" * 10_000_000)
        Timer(0.3, os.kill, (os.getpid(), signal.SIGKILL)).start()
        while True:
            emit(LogLevel.DEBUG, LogEvent.PROGRESS, {LogField.DETAIL: detail})
    return _die_working(number)


def _allocate(gibibytes: int) -> int:
    return np.ones(gibibytes * 2**27).size


def test_results_follow_the_items_and_child_logs_and_timings_reach_the_parent() -> None:
    with timed_run():
        assert run_in_processes(_square, range(6), LABEL) == (0, 1, 4, 9, 16, 25)
    name = f"{__name__}._square"
    finished = [item for item in logged(LogEvent.OPERATION_FINISHED) if item["operation"] == name]
    assert len(finished) == 6
    (timing,) = [item for item in logged(LogEvent.TIMING) if item["operation"] == name]
    assert timing["calls"] == 6
    assert float(timing["seconds"]) >= 0.05
    assert logged(LogEvent.PROGRESS)[-1]["done"] == 6


def test_a_failure_in_a_child_reaches_the_parent_with_its_traceback() -> None:
    with pytest.raises(FedPatrolError, match="three is refused") as caught, timed_run():
        run_in_processes(_refuse_three, range(5), LABEL)
    assert "in _refuse_three" in f"{caught.value.__cause__}"
    name = f"{__name__}._refuse_three"
    (failed,) = [item for item in logged(LogEvent.OPERATION_FAILED) if item["operation"] == name]
    assert "in _refuse_three" in failed["exception"]
    assert [item for item in logged(LogEvent.TIMING) if item["operation"] == name]


@pytest.mark.parametrize("operation", [_die_working, _die_logging])
def test_a_killed_child_ends_the_run_at_once_and_leaves_nothing_behind(
    operation: Callable[[int], int],
) -> None:
    with pytest.raises(WorkerLostError, match="squares"):
        run_in_processes(operation, range(6), LABEL)
    assert not multiprocessing.active_children()
    assert run_in_processes(_square, range(3), LABEL) == (0, 1, 4)


def test_children_use_one_thread_and_the_parent_environment_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ThreadLimit.OPENMP, "7")
    monkeypatch.delenv(ThreadLimit.MKL, raising=False)
    with results_bound_to_code(FileDigest("release")):
        seen = run_in_processes(_surroundings, [0], LABEL)[0]
    assert {seen[limit] for limit in ThreadLimit} == {"1"}
    assert seen["process"] != f"{os.getpid()}"
    assert seen["torch"] == "False"
    assert seen["code"] == "release"
    assert os.environ[ThreadLimit.OPENMP] == "7"
    assert ThreadLimit.MKL not in os.environ


def test_a_child_cannot_take_more_memory_than_its_limit() -> None:
    write_runtime_config(runtime_text({"worker_memory_gib": 0.5}))
    with pytest.raises(MemoryError):
        run_in_processes(_allocate, [1], LABEL)


def test_a_configuration_edited_during_a_run_is_refused() -> None:
    write_study_config(REPOSITORY_STUDY.replace("resamples: 10000", "resamples: 500"))
    in_use = Path("configs/study.yaml")
    assert study_config().statistics.resamples == 500
    in_use.write_text(REPOSITORY_STUDY, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="changed while"):
        run_in_processes(_square, [1], LABEL)


def test_no_items_need_no_processes() -> None:
    assert run_in_processes(_square, [], LABEL) == ()
