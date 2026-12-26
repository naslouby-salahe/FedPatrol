import hashlib
import os
import resource
from collections.abc import (
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from threading import (
    Event,
    Thread,
)
from zipfile import BadZipFile

import numpy as np
import psutil
from numpy.lib.npyio import NpzFile
from pydantic import ValidationError

from fedpatrol.config import (
    runtime_settings,
    study_config,
)
from fedpatrol.paths import (
    cached_arrays_path,
    cached_record_path,
    every_source_file,
    git_file,
    partial_path,
)
from fedpatrol.runtime.logs import (
    collected_worker_logs,
    emit,
    send_logs_to_parent,
    stage,
    step,
    timings_sent_to_parent,
    tracked,
)
from fedpatrol.types import (
    ArrayName,
    ByteCount,
    CachedStage,
    CommitId,
    ConfigurationError,
    DataIntegrityError,
    DigestAlgorithm,
    FailureDetail,
    FileDigest,
    FileName,
    FrozenRecord,
    Gibibytes,
    GitRecord,
    ItemCount,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    OperationName,
    Percent,
    ResourceReading,
    StoredArray,
    TableText,
    TextEncoding,
    ThreadLimit,
    Unit,
    WorkerLostError,
)


def experiment_fingerprint() -> FileDigest:
    settings = study_config()
    experiments = settings.experiments
    parts = [
        settings.model_dump_json(exclude={"reporting", "experiments"}),
        experiments.model_dump_json(exclude={"matrices"}),
        *(
            f"{study} {matrix.model_dump_json(exclude={'confirmation_seeds'})}"
            for study, matrix in sorted(experiments.matrices.items())
        ),
    ]
    return FileDigest(hashlib.sha256("\n".join(parts).encode(TextEncoding.UTF8)).hexdigest())


def fingerprint(record: FrozenRecord) -> FileDigest:
    text = record.model_dump_json().encode(TextEncoding.UTF8)
    return FileDigest(hashlib.sha256(text).hexdigest())


@step
def file_digest(path: Path) -> FileDigest:
    with path.open("rb") as handle:
        return FileDigest(hashlib.file_digest(handle, DigestAlgorithm.SHA256).hexdigest())


@step
def sources_fingerprint(files: Mapping[FileName, Path]) -> FileDigest:
    combined = hashlib.sha256()
    for name, path in sorted(files.items()):
        combined.update(f"{name} {file_digest(path)}\n".encode(TextEncoding.UTF8))
    return FileDigest(combined.hexdigest())


@contextmanager
def _atomic(path: Path) -> Generator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(path)
    try:
        yield partial
        _ = partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


@step
def write_record(path: Path, record: FrozenRecord) -> None:
    payload = record.model_dump_json()
    with _atomic(path) as partial:
        _ = partial.write_text(payload, encoding=TextEncoding.UTF8)


@step
def write_text(path: Path, text: TableText) -> None:
    with _atomic(path) as partial:
        _ = partial.write_text(text, encoding=TextEncoding.UTF8)


@step
def read_record[Record: FrozenRecord](path: Path, model: type[Record]) -> Record:
    try:
        return model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise DataIntegrityError(f"Cannot read {path}: {error}") from error


@step
def write_arrays(path: Path, arrays: Mapping[ArrayName, StoredArray]) -> None:
    with _atomic(path) as partial, partial.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)


_published_code: ContextVar[FileDigest | None] = ContextVar("published_code", default=None)


@contextmanager
def results_bound_to_code(digest: FileDigest | None) -> Generator[None]:
    token = _published_code.set(digest)
    try:
        yield
    finally:
        _published_code.reset(token)


def code_binding() -> FileDigest | None:
    return _published_code.get()


def _cache_key(kind: CachedStage, inputs: FrozenRecord) -> FileDigest:
    key = fingerprint(inputs)
    code = code_binding()
    if code is None or kind is CachedStage.CAPTURES:
        return key
    return FileDigest(hashlib.sha256(f"{key} {code}".encode(TextEncoding.UTF8)).hexdigest())


def _report_reuse(path: Path) -> None:
    fields = {
        LogField.OPERATION: OperationName(path.parent.name),
        LogField.KEY: FileDigest(path.stem),
    }
    emit(LogLevel.DEBUG, LogEvent.RESULT_REUSED, fields)


def _damage(path: Path, error: Exception) -> LogFields:
    return {
        LogField.OPERATION: OperationName(path.parent.name),
        LogField.KEY: FileDigest(path.stem),
        LogField.DETAIL: FailureDetail(f"{path}: {type(error).__name__}: {error}"),
    }


def _stored_record[Record: FrozenRecord](path: Path, model: type[Record]) -> Record | None:
    if not path.is_file():
        return None
    try:
        record = model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, _damage(path, error))
        return None
    _report_reuse(path)
    return record


@step
def reuse[Record: FrozenRecord](
    kind: CachedStage, inputs: FrozenRecord, model: type[Record], compute: Callable[[], Record]
) -> Record:
    path = cached_record_path(kind, _cache_key(kind, inputs))
    record = _stored_record(path, model)
    if record is None:
        record = compute()
        write_record(path, record)
    return record


def _stored_arrays(path: Path) -> dict[ArrayName, StoredArray] | None:
    try:
        with path.open("rb") as handle, NpzFile(handle, allow_pickle=False) as archive:
            return {ArrayName(name): archive[name] for name in archive.files}
    except (OSError, ValueError, EOFError, BadZipFile) as error:
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, _damage(path, error))
        return None


@step
def reuse_arrays(
    kind: CachedStage,
    inputs: FrozenRecord,
    compute: Callable[[], Mapping[ArrayName, StoredArray]],
) -> Mapping[ArrayName, StoredArray]:
    path = cached_arrays_path(kind, _cache_key(kind, inputs))
    found = _stored_arrays(path) if path.is_file() else None
    if found is not None:
        _report_reuse(path)
        return found
    arrays = compute()
    write_arrays(path, arrays)
    return arrays


def _checked_out_commit() -> CommitId | None:
    head = git_file(FileName(GitRecord.HEAD))
    if not head.is_file():
        return None
    text = head.read_text(encoding=TextEncoding.UTF8).strip()
    if not text.startswith(GitRecord.SYMBOLIC):
        return CommitId(text)
    reference = FileName(text.removeprefix(GitRecord.SYMBOLIC))
    loose = git_file(reference)
    if loose.is_file():
        return CommitId(loose.read_text(encoding=TextEncoding.UTF8).strip())
    packed = git_file(FileName(GitRecord.PACKED_REFS))
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding=TextEncoding.UTF8).splitlines():
        commit, _, name = line.partition(" ")
        if name == reference:
            return CommitId(commit)
    return None


@step
def record_run() -> FileDigest:
    digest = sources_fingerprint(every_source_file())
    commit = _checked_out_commit()
    identity: LogFields = {
        LogField.CODE: digest,
        LogField.STUDY_CONFIG: fingerprint(study_config()),
        LogField.RUNTIME_CONFIG: fingerprint(runtime_settings()),
    }
    known: LogFields = {} if commit is None else {LogField.COMMIT: commit}
    emit(LogLevel.INFO, LogEvent.RUN_STARTED, {**identity, **known})
    return digest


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


def _sample(peaks: ResourceReading) -> None:
    reading = _host_reading()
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


@dataclass(frozen=True, slots=True)
class _Task[Item, Result]:
    operation: Callable[[Item], Result]
    argument: Item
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
        return task.operation(task.argument)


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
