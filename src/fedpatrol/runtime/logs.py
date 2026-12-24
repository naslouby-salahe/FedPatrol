import itertools
import logging
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache, wraps
from threading import Lock

import structlog
from structlog.stdlib import BoundLogger

from fedpatrol.config import runtime_settings
from fedpatrol.paths import run_log_directory, run_log_path
from fedpatrol.types import (
    CallCount,
    DurationSeconds,
    FailureDetail,
    FailureType,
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


@cache
def _timings() -> dict[OperationName, _Timing]:
    return {}


@cache
def _timing_lock() -> Lock:
    return Lock()


def _add_time(name: OperationName, seconds: DurationSeconds) -> None:
    with _timing_lock():
        spent = _timings().get(name, _Timing(CallCount(0), DurationSeconds(0)))
        total = DurationSeconds(spent.seconds + seconds)
        _timings()[name] = _Timing(CallCount(spent.calls + 1), total)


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
    logger = logging.getLogger(LoggerName.APPLICATION)
    logger.addHandler(console)
    logger.addHandler(logging.FileHandler(target, encoding=TextEncoding.UTF8))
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
            _add_time(name, elapsed)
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
