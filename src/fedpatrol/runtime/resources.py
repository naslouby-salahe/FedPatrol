from collections.abc import Generator
from contextlib import contextmanager
from threading import Event, Thread

import psutil
import pynvml

from fedpatrol.config import runtime_settings
from fedpatrol.runtime.logs import emit
from fedpatrol.types import (
    ByteCount,
    DeviceIndex,
    FailureDetail,
    Gibibytes,
    LogEvent,
    LogField,
    LogLevel,
    Percent,
    ResourceReading,
    Unit,
)


def _gibibytes(amount: ByteCount) -> Gibibytes:
    return Gibibytes(amount / Unit.BYTES_PER_GIBIBYTE)


def _host_reading() -> ResourceReading:
    try:
        process = psutil.Process()
        tree = (process, *process.children(recursive=True))
        resident = ByteCount(sum(member.memory_info().rss for member in tree))
    except psutil.Error as error:
        detail = {LogField.DETAIL: FailureDetail(f"psutil: {error}")}
        emit(LogLevel.DEBUG, LogEvent.RESOURCE_UNREADABLE, detail)
        return {}
    return {
        LogField.CPU_PERCENT: Percent(psutil.cpu_percent()),
        LogField.MEMORY_GIB: _gibibytes(resident),
        LogField.SYSTEM_MEMORY_PERCENT: Percent(psutil.virtual_memory().percent),
    }


def _gpu_reading() -> ResourceReading:
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(DeviceIndex.PRIMARY)
            usage = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as error:
        detail = {LogField.DETAIL: FailureDetail(f"nvml: {error}")}
        emit(LogLevel.DEBUG, LogEvent.RESOURCE_UNREADABLE, detail)
        return {}
    return {
        LogField.GPU_PERCENT: Percent(usage.gpu),
        LogField.GPU_MEMORY_GIB: _gibibytes(ByteCount(memory.used)),
    }


def _sample(peaks: ResourceReading) -> None:
    reading = _host_reading() | _gpu_reading()
    emit(LogLevel.DEBUG, LogEvent.RESOURCE_SAMPLE, reading)
    for field, value in reading.items():
        peaks[field] = max(peaks.get(field, value), value)


@contextmanager
def monitored_resources() -> Generator[None]:
    interval = runtime_settings().report_every_seconds
    peaks: ResourceReading = {}
    stopped = Event()

    def watch() -> None:
        while not stopped.wait(interval):
            _sample(peaks)

    _ = psutil.cpu_percent()
    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stopped.set()
        watcher.join()
        _sample(peaks)
        emit(LogLevel.INFO, LogEvent.RESOURCE_SUMMARY, peaks)
