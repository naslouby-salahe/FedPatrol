import multiprocessing
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Timer

import numpy as np
import pytest

from fedpatrol.config import study_config
from fedpatrol.runtime.logs import emit, stage, step, timed_run
from fedpatrol.runtime.parallel import run_in_processes
from fedpatrol.runtime.reuse import (
    code_binding,
    results_bound_to_code,
)
from fedpatrol.types import (
    ConfigurationError,
    FailureDetail,
    FedPatrolError,
    FileDigest,
    LogEvent,
    LogField,
    LogLevel,
    OperationName,
    ThreadLimit,
    WorkerLostError,
)
from tests.support.run_log import logged
from tests.support.workspace import (
    REPOSITORY_STUDY,
    runtime_text,
    write_runtime_config,
    write_study_config,
)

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
