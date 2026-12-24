import hashlib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from zipfile import BadZipFile

from numpy.lib.npyio import NpzFile
from pydantic import ValidationError

from fedpatrol.paths import cached_arrays_path, cached_record_path
from fedpatrol.runtime.logs import emit, step
from fedpatrol.runtime.storage import fingerprint, write_arrays, write_record
from fedpatrol.types import (
    ArrayName,
    CachedStage,
    FailureDetail,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    OperationName,
    StoredArray,
    TextEncoding,
)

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


def _cache_key(inputs: FrozenRecord) -> FileDigest:
    key = fingerprint(inputs)
    code = code_binding()
    if code is None:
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
def cached_records[Record: FrozenRecord](
    kind: CachedStage, inputs: Sequence[FrozenRecord], model: type[Record]
) -> tuple[Record, ...]:
    paths = [cached_record_path(kind, _cache_key(item)) for item in inputs]
    found = [_stored_record(path, model) for path in paths]
    return tuple(record for record in found if record is not None)


@step
def reuse[Record: FrozenRecord](
    kind: CachedStage, inputs: FrozenRecord, model: type[Record], compute: Callable[[], Record]
) -> Record:
    path = cached_record_path(kind, _cache_key(inputs))
    record = _stored_record(path, model)
    if record is None:
        record = compute()
        write_record(path, record)
    return record


@step
def reuse_many[Inputs: FrozenRecord, Record: FrozenRecord](
    kind: CachedStage,
    inputs: Sequence[Inputs],
    model: type[Record],
    compute: Callable[[Sequence[Inputs]], Iterable[Record]],
) -> tuple[Record, ...]:
    paths = [cached_record_path(kind, _cache_key(item)) for item in inputs]
    wanted = dict(zip(paths, inputs, strict=True))
    stored = {path: _stored_record(path, model) for path in wanted}
    records = {path: record for path, record in stored.items() if record is not None}
    absent = {path: item for path, item in wanted.items() if path not in records}
    if absent:
        for path, record in zip(absent, compute(tuple(absent.values())), strict=True):
            write_record(path, record)
            records[path] = record
    return tuple(records[path] for path in paths)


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
    path = cached_arrays_path(kind, _cache_key(inputs))
    found = _stored_arrays(path) if path.is_file() else None
    if found is not None:
        _report_reuse(path)
        return found
    arrays = compute()
    write_arrays(path, arrays)
    return arrays
