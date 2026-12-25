import os
import resource
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context

from fedpatrol.config import runtime_settings, study_config
from fedpatrol.runtime.logs import (
    collected_worker_logs,
    send_logs_to_parent,
    stage,
    timings_sent_to_parent,
    tracked,
)
from fedpatrol.runtime.reuse import code_binding, results_bound_to_code
from fedpatrol.runtime.storage import fingerprint
from fedpatrol.types import (
    ByteCount,
    ConfigurationError,
    FileDigest,
    ItemCount,
    OperationName,
    ThreadLimit,
    Unit,
    WorkerLostError,
)


@dataclass(frozen=True, slots=True)
class _Task[Item, Result]:
    operation: Callable[[Item], Result]
    item: Item
    study: FileDigest
    code: FileDigest | None


@contextmanager
def _single_threaded_children() -> Generator[None]:
    inherited = {name: text for name, text in os.environ.items() if name in set(ThreadLimit)}
    os.environ.update(dict.fromkeys(ThreadLimit, f"{1}"))
    try:
        yield
    finally:
        for limit in ThreadLimit:
            _ = os.environ.pop(limit, None)
        os.environ.update(inherited)


def _limit_memory() -> None:
    limit = runtime_settings().worker_memory_gib
    allowance = ByteCount(round(limit * Unit.BYTES_PER_GIBIBYTE))
    _, ceiling = resource.getrlimit(resource.RLIMIT_DATA)
    if ceiling != resource.RLIM_INFINITY:
        allowance = ByteCount(min(allowance, ceiling))
    resource.setrlimit(resource.RLIMIT_DATA, (allowance, ceiling))


def _run_task[Item, Result](task: _Task[Item, Result]) -> Result:
    if fingerprint(study_config()) != task.study:
        raise ConfigurationError("The study configuration changed while the run was in progress")
    _limit_memory()
    with timings_sent_to_parent(), results_bound_to_code(task.code):
        return task.operation(task.item)


@stage
def run_in_processes[Item, Result](
    operation: Callable[[Item], Result], items: Sequence[Item], label: OperationName
) -> tuple[Result, ...]:
    if not items:
        return ()
    planned = ItemCount(len(items))
    study = fingerprint(study_config())
    tasks = [_Task(operation, item, study, code_binding()) for item in items]
    context = get_context("spawn")
    with _single_threaded_children(), collected_worker_logs(context) as outbox:
        pool = ProcessPoolExecutor(
            max_workers=min(runtime_settings().workers, planned),
            mp_context=context,
            initializer=send_logs_to_parent,
            initargs=(outbox,),
        )
        try:
            running = [pool.submit(_run_task, task) for task in tasks]
            for finished in tracked(as_completed(running), planned, label):
                _ = finished.result()
            return tuple(future.result() for future in running)
        except BrokenProcessPool as error:
            raise WorkerLostError(f"A worker process of {label} ended without a result") from error
        finally:
            pool.shutdown(cancel_futures=True)
