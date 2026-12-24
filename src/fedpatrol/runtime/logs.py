from __future__ import annotations

import itertools
import logging
import sys
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache, wraps
from logging.handlers import QueueHandler
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnContext
from multiprocessing.synchronize import Lock as ProcessLock
from queue import SimpleQueue
from threading import Lock, Thread
from typing import override

import structlog
from structlog.stdlib import BoundLogger

from fedpatrol.config import runtime_settings
from fedpatrol.paths import run_log_directory, run_log_path
from fedpatrol.types import (
    CallCount,
    DurationSeconds,
    FailureDetail,
    FailureType,
    ItemCount,
    LogEvent,
    LogField,
    LogFields,
    LoggerName,
    LogLevel,
    LogTimestampFormat,
    LogVerbosity,
    OperationName,
    SourcePattern,
    TextEncoding,
    Unit,
)


@dataclass(frozen=True, slots=True)
class _Timing:
    calls: CallCount
    seconds: DurationSeconds


@dataclass(frozen=True, slots=True)
class _OperationTime:
    name: OperationName
    spent: _Timing


@dataclass(frozen=True, slots=True)
class WorkerOutbox:
    pipe: Connection[logging.LogRecord | _OperationTime, logging.LogRecord | _OperationTime]
    turn: ProcessLock

    def send(self, message: logging.LogRecord | _OperationTime) -> None:
        with self.turn:
            self.pipe.send(message)


_worker_outbox: ContextVar[WorkerOutbox] = ContextVar("worker_outbox")


@cache
def _timings() -> dict[OperationName, _Timing]:
    return {}


@cache
def _timing_lock() -> Lock:
    return Lock()


def _add_time(name: OperationName, added: _Timing) -> None:
    with _timing_lock():
        spent = _timings().get(name, _Timing(CallCount(0), DurationSeconds(0)))
        _timings()[name] = _Timing(
            CallCount(spent.calls + added.calls), DurationSeconds(spent.seconds + added.seconds)
        )


def _seconds_spent(name: OperationName) -> DurationSeconds:
    return _timings()[name].seconds


@contextmanager
def timed_run() -> Generator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        for name in sorted(_timings(), key=_seconds_spent, reverse=True):
            spent = _timings()[name]
            fields: LogFields = {
                LogField.OPERATION: name,
                LogField.CALLS: spent.calls,
                LogField.SECONDS: spent.seconds,
            }
            emit(LogLevel.INFO, LogEvent.TIMING, fields)
        total = DurationSeconds(time.perf_counter() - started)
        emit(LogLevel.INFO, LogEvent.RUN_FINISHED, {LogField.SECONDS: total})


def configure_logging(verbosity: LogVerbosity = LogVerbosity.INFO) -> None:
    target = run_log_path(datetime.now(UTC))
    target.parent.mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(LogLevel.DEBUG if verbosity is LogVerbosity.DEBUG else LogLevel.INFO)
    close_logging()
    _timings().clear()
    _render_through(console, logging.FileHandler(target, encoding=TextEncoding.UTF8))


def _render_through(*handlers: logging.Handler) -> None:
    logger = logging.getLogger(LoggerName.APPLICATION)
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(LogLevel.DEBUG)
    logger.propagate = False
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt=LogTimestampFormat.ISO),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )


def close_logging() -> None:
    logger = logging.getLogger(LoggerName.APPLICATION)
    for handler in tuple(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


class _OutboxHandler(QueueHandler):
    def __init__(self, outbox: WorkerOutbox) -> None:
        super().__init__(SimpleQueue())
        self._outbox: WorkerOutbox = outbox

    @override
    def enqueue(self, record: logging.LogRecord) -> None:
        self._outbox.send(record)


def _receive_worker_messages(
    inbox: Connection[logging.LogRecord | _OperationTime, logging.LogRecord | _OperationTime],
) -> None:
    logger = logging.getLogger(LoggerName.APPLICATION)
    with inbox:
        while True:
            try:
                message = inbox.recv()
            except (EOFError, OSError) as end:
                detail = FailureDetail(f"{type(end).__name__}: {end}")
                emit(LogLevel.DEBUG, LogEvent.WORKER_LOGS_ENDED, {LogField.DETAIL: detail})
                return
            if isinstance(message, _OperationTime):
                _add_time(message.name, message.spent)
            else:
                logger.handle(message)


@contextmanager
def collected_worker_logs(context: SpawnContext) -> Generator[WorkerOutbox]:
    inbox, pipe = context.Pipe(duplex=False)
    receiver = Thread(target=_receive_worker_messages, args=(inbox,), daemon=True)
    receiver.start()
    try:
        yield WorkerOutbox(pipe, context.Lock())
    finally:
        pipe.close()
        receiver.join()


def send_logs_to_parent(outbox: WorkerOutbox) -> None:
    _ = _worker_outbox.set(outbox)
    _render_through(_OutboxHandler(outbox))


@contextmanager
def timings_sent_to_parent() -> Generator[None]:
    _timings().clear()
    try:
        yield
    finally:
        for name, spent in _timings().items():
            _worker_outbox.get().send(_OperationTime(name, spent))


def tracked[Item](
    items: Iterable[Item], planned: ItemCount, label: OperationName
) -> Iterator[Item]:
    started = reported = time.perf_counter()
    for done, item in enumerate(items, start=1):
        yield item
        now = time.perf_counter()
        if done == planned or now - reported >= runtime_settings().report_every_seconds:
            reported = now
            fields: LogFields = {
                LogField.OPERATION: label,
                LogField.DONE: ItemCount(done),
                LogField.PLANNED: planned,
                LogField.SECONDS: DurationSeconds(now - started),
            }
            emit(LogLevel.INFO, LogEvent.PROGRESS, fields)


def emit(level: LogLevel, event: LogEvent, fields: LogFields) -> None:
    logger: BoundLogger = structlog.stdlib.get_logger(LoggerName.APPLICATION)
    logger.log(level, event, **fields)


def _emit_failure(fields: LogFields) -> None:
    failure = sys.exception()
    logger: BoundLogger = structlog.stdlib.get_logger(LoggerName.APPLICATION)
    logger.log(
        LogLevel.ERROR,
        LogEvent.OPERATION_FAILED,
        exc_info=True,
        **fields,
        **{
            LogField.FAILURE_TYPE: FailureType(type(failure).__name__),
            LogField.DETAIL: FailureDetail(f"{failure}"),
        },
    )


def _is_sampled(call: CallCount) -> bool:
    spacing = Unit.DECADE
    while spacing * Unit.DECADE <= call:
        spacing *= Unit.DECADE
    return call <= runtime_settings().calls_logged_in_full or call % spacing == 0


def _observed[**Parameters, Result](
    operation: Callable[Parameters, Result], finish_level: LogLevel
) -> Callable[Parameters, Result]:
    name = OperationName(f"{operation.__module__}.{operation.__qualname__}")
    counter = itertools.count(1)

    @wraps(operation)
    def run(*args: Parameters.args, **kwargs: Parameters.kwargs) -> Result:
        call = CallCount(next(counter))
        if _is_sampled(call):
            emit(LogLevel.DEBUG, LogEvent.OPERATION_STARTED, {LogField.OPERATION: name})
        started = time.perf_counter()
        succeeded = False
        try:
            result = operation(*args, **kwargs)
            succeeded = True
        finally:
            elapsed = DurationSeconds(time.perf_counter() - started)
            _add_time(name, _Timing(CallCount(1), elapsed))
            fields: LogFields = {
                LogField.OPERATION: name,
                LogField.CALLS: call,
                LogField.SECONDS: elapsed,
            }
            if not succeeded:
                _emit_failure(fields)
            elif _is_sampled(call):
                emit(finish_level, LogEvent.OPERATION_FINISHED, fields)
        return result

    return run


def stage[**Parameters, Result](
    operation: Callable[Parameters, Result],
) -> Callable[Parameters, Result]:
    return _observed(operation, LogLevel.INFO)


def step[**Parameters, Result](
    operation: Callable[Parameters, Result],
) -> Callable[Parameters, Result]:
    return _observed(operation, LogLevel.DEBUG)


@step
def prune_run_logs() -> None:
    logs = sorted(run_log_directory().glob(SourcePattern.RUN_LOG))
    for stale in logs[: -runtime_settings().kept_run_logs]:
        stale.unlink(missing_ok=True)
